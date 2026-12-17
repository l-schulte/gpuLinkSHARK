"""Manual Slurm GPU job submission for gpuLinkSHARK."""

from __future__ import annotations

import io
import logging
import os
import re
import shlex
import shutil
import subprocess
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path

from gpulinkshark.config import Config

_SBATCH_JOB_ID_RE = re.compile(r"Submitted batch job (\d+)")
_REMOTE_DIR = "/shared/$USER/gpulinkshark_slurm"


class SlurmSubmissionError(RuntimeError):
    """Raised when Slurm sbatch submission fails."""


@dataclass(frozen=True, slots=True)
class SlurmConfig:
    """Validated Slurm resource and submission parameters."""

    partition: str
    gres: str = "gpu:1"
    constraint: str = "nvidiagpu&gpumem.24gib"
    time_limit: str = "04:00:00"
    mem: str = "32G"
    cpus_per_task: int = 2
    sbatch_bin: str = "sbatch"
    ssh_host: str | None = None
    log_dir: str = "/shared/%u/slurm_logs"
    rebuild_sif: bool = False
    follow: bool = True
    poll_interval_s: float = 5.0

    def __post_init__(self) -> None:
        if not self.partition.strip():
            raise ValueError("slurm partition must not be empty")
        if not self.gres.strip():
            raise ValueError("slurm gres must not be empty")
        if not self.time_limit.strip():
            raise ValueError("slurm time_limit must not be empty")
        if not self.mem.strip():
            raise ValueError("slurm mem must not be empty")
        if self.cpus_per_task <= 0:
            raise ValueError(f"cpus_per_task must be > 0, got: {self.cpus_per_task}")
        if self.poll_interval_s <= 0.0:
            raise ValueError(f"poll_interval_s must be > 0, got: {self.poll_interval_s}")


def build_sbatch_command(cfg: Config, slurm: SlurmConfig) -> str:
    """Build the shell command that submits execute.sh; $USER is expanded on the host that runs sbatch."""
    if cfg.db_host in ("localhost", "127.0.0.1", "::1", ""):
        raise ValueError(
            f"db_hostname must be reachable from the Slurm node (not loopback), "
            f"got {cfg.db_host!r}"
        )
    if not cfg.model_revision:
        raise ValueError(f"model must be given as <name>@<Hugging Face commit>, got {cfg.model!r}")

    sbatch = [
        slurm.sbatch_bin,
        f"--job-name=gpulinkshark-{cfg.project_name}",
        "--chdir=/tmp",
        f"--partition={slurm.partition}",
        f"--gres={slurm.gres}",
        f"--time={slurm.time_limit}",
        f"--mem={slurm.mem}",
        f"--cpus-per-task={slurm.cpus_per_task}",
        f"--output={slurm.log_dir}/%x_%j.out",
        f"--error={slurm.log_dir}/%x_%j.err",
    ]
    if slurm.constraint.strip():
        sbatch.append(f"--constraint={slurm.constraint}")

    # Same order as the arguments in plugin_packaging/info.json, after plugin_path.
    arguments = [
        cfg.db_user,
        cfg.db_password,
        cfg.db_database,
        cfg.db_host,
        str(cfg.db_port),
        cfg.db_authentication,
        "true" if cfg.ssl_enabled else "",
        cfg.log_level,
        cfg.project_name,
        cfg.model,
        str(cfg.threshold),
        # execute.sh passes everything from here on to gpulinkshark.main.
        "--request-timeout-s",
        str(cfg.request_timeout_s),
    ]
    if cfg.limit is not None:
        arguments += ["--limit", str(cfg.limit)]
    if cfg.dry_run:
        arguments.append("--dry-run")
    command = f'{shlex.join(sbatch)} "{_REMOTE_DIR}/execute.sh" "{_REMOTE_DIR}" {shlex.join(arguments)}'

    jsonl = cfg.dry_run_jsonl
    if cfg.dry_run and not jsonl:
        jsonl = f"/shared/$USER/slurm_logs/gpulinkshark-{cfg.project_name}_dry_run.jsonl"
    return f'{command} --dry-run-jsonl "{jsonl}"' if jsonl else command


def _run_slurm_cmd(slurm: SlurmConfig, remote_cmd: list[str]) -> subprocess.CompletedProcess[str]:
    cmd = ["ssh", slurm.ssh_host, shlex.join(remote_cmd)] if slurm.ssh_host else remote_cmd
    try:
        return subprocess.run(cmd, text=True, capture_output=True, check=False)
    except FileNotFoundError as exc:
        raise SlurmSubmissionError(f"Submission binary not found: {cmd[0]!r}") from exc


def parse_sbatch_job_id(sbatch_output: str) -> str:
    """Extract the numeric Slurm job ID from sbatch output."""
    match = _SBATCH_JOB_ID_RE.search(sbatch_output)
    if not match:
        raise SlurmSubmissionError(f"Could not parse Slurm job ID from sbatch output: {sbatch_output!r}")
    return match.group(1)


def _fetch_remote_err_tail(slurm: SlurmConfig, project_name: str, job_id: str, start_line: int) -> tuple[str, int]:
    log_dir = slurm.log_dir.replace("%u", "$USER")
    err_path = f"{log_dir}/gpulinkshark-{project_name}_{job_id}.err"
    proc = _run_slurm_cmd(
        slurm,
        ["sh", "-c", f'[ -f "{err_path}" ] && tail -n +{start_line} "{err_path}" || true'],
    )
    if proc.returncode != 0 or not proc.stdout:
        return "", start_line
    lines = proc.stdout.splitlines()
    return proc.stdout, start_line + len(lines)


def monitor_slurm_job(job_id: str, project_name: str, slurm: SlurmConfig) -> str:
    """Poll squeue/sacct and stream the job's stderr log until completion or failure."""
    log = logging.getLogger("gpulinkshark")
    last_state: str | None = None
    next_line = 1

    while True:
        proc = _run_slurm_cmd(slurm, ["squeue", "-h", "-j", job_id, "-o", "%T"])
        if proc.returncode != 0:
            raise SlurmSubmissionError(f"squeue failed for job {job_id}: {proc.stderr.strip()}")

        state = proc.stdout.strip()
        if not state:
            break

        if state != last_state:
            log.info("Slurm job %s state: %s", job_id, state)
            last_state = state

        chunk, next_line = _fetch_remote_err_tail(slurm, project_name, job_id, next_line)
        if chunk:
            print(chunk, end="" if chunk.endswith("\n") else "\n", flush=True)

        time.sleep(slurm.poll_interval_s)

    # Flush any remaining log lines after the job leaves squeue.
    chunk, _ = _fetch_remote_err_tail(slurm, project_name, job_id, next_line)
    if chunk:
        print(chunk, end="" if chunk.endswith("\n") else "\n", flush=True)

    # Query sacct for final state and exit code, waiting briefly if sacct lags behind squeue.
    sacct_state = ""
    exit_code = ""
    for _ in range(15):
        proc = _run_slurm_cmd(slurm, ["sacct", "-n", "-P", "-j", job_id, "--format=JobIDRaw,State,ExitCode"])
        if proc.returncode != 0:
            raise SlurmSubmissionError(f"sacct failed for job {job_id}: {proc.stderr.strip()}")
        for line in proc.stdout.splitlines():
            parts = line.split("|")
            if len(parts) >= 3 and parts[0] == job_id:
                sacct_state, exit_code = parts[1], parts[2]
                break
        if sacct_state and sacct_state not in ("PENDING", "RUNNING", "COMPLETING"):
            break
        time.sleep(1.0)

    if sacct_state != "COMPLETED" or exit_code != "0:0":
        raise SlurmSubmissionError(
            f"Slurm job {job_id} did not complete cleanly: state={sacct_state or 'UNKNOWN'}, exit_code={exit_code or 'UNKNOWN'}"
        )

    log.info("Slurm job %s completed cleanly (%s)", job_id, exit_code)
    return sacct_state


def _find_repo_root() -> Path:
    """Locate the gpuLinkSHARK source root with the files that _stage_gpulink_source copies."""
    candidates = [
        Path(__file__).resolve().parent.parent,
        Path("/gpuLinkSHARK"),
        Path.cwd(),
    ]
    for candidate in candidates:
        if (
            (candidate / "gpulinkshark").is_dir()
            and (candidate / "pyproject.toml").is_file()
            and (candidate / "gpuLinkSHARK.def").is_file()
            and (candidate / "plugin_packaging" / "execute.sh").is_file()
        ):
            return candidate
    raise SlurmSubmissionError(
        "Could not locate gpuLinkSHARK source root (checked: %s)" % ", ".join(str(c) for c in candidates)
    )


def _stage_gpulink_source(slurm: SlurmConfig) -> None:
    """Copy the local sources and execute.sh to /shared/$USER/gpulinkshark_slurm; a rebuild deletes the old image there."""
    repo_root = _find_repo_root()
    files = [
        repo_root / "pyproject.toml",
        repo_root / "gpuLinkSHARK.def",
        repo_root / "plugin_packaging" / "execute.sh",
    ]

    if slurm.ssh_host:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            for path in [repo_root / "gpulinkshark", *files]:
                tar.add(
                    path,
                    arcname=path.name,
                    filter=lambda ti: None if "__pycache__" in ti.name.split("/") else ti,
                )
        command = f'mkdir -p "{_REMOTE_DIR}" && tar -xf - -C "{_REMOTE_DIR}"'
        if slurm.rebuild_sif:
            command += f' && rm -f "{_REMOTE_DIR}/gpulinkshark.sif"'
        proc = subprocess.run(
            ["ssh", slurm.ssh_host, command],
            input=buf.getvalue(),
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            raw_err = proc.stderr.decode("utf-8", errors="replace") if isinstance(proc.stderr, bytes) else (proc.stderr or "")
            raise SlurmSubmissionError(f"Failed to stage gpuLinkSHARK sources via ssh (exit {proc.returncode}): {raw_err.strip()}")
    else:
        target_dir = Path(os.path.expandvars(_REMOTE_DIR))
        target_dir.mkdir(parents=True, exist_ok=True)
        if slurm.rebuild_sif:
            (target_dir / "gpulinkshark.sif").unlink(missing_ok=True)
        for path in files:
            shutil.copy2(path, target_dir / path.name)
        shutil.copytree(
            repo_root / "gpulinkshark",
            target_dir / "gpulinkshark",
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )


def submit_to_slurm(cfg: Config, slurm: SlurmConfig) -> str:
    """Copy the local sources to the cluster and submit execute.sh, the same script that serverSHARK runs."""
    command = build_sbatch_command(cfg, slurm)
    _stage_gpulink_source(slurm)
    proc = _run_slurm_cmd(slurm, ["sh", "-c", command])

    if proc.returncode != 0:
        raise SlurmSubmissionError(
            f"Slurm submission failed (exit {proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
        )

    output = proc.stdout.strip()
    if not output:
        raise SlurmSubmissionError("sbatch succeeded but produced empty output")
    return output
