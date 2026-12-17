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


def render_sbatch_script(cfg: Config, slurm: SlurmConfig) -> str:
    """Render an sbatch script that starts the model server on the GPU node and runs gpuLinkSHARK."""
    if cfg.db_host in ("localhost", "127.0.0.1", "::1", ""):
        raise ValueError(
            f"db_hostname must be reachable from the Slurm node (not loopback), "
            f"got {cfg.db_host!r}"
        )
    if not cfg.model_revision:
        raise ValueError(f"model must be given as <name>@<Hugging Face commit>, got {cfg.model!r}")

    ssl_flag = " --ssl" if cfg.ssl_enabled else ""
    limit_flag = f" --limit {cfg.limit}" if cfg.limit is not None else ""
    dry_run_flag = " --dry-run" if cfg.dry_run else ""
    remote_jsonl = cfg.dry_run_jsonl or (
        f"/shared/$USER/slurm_logs/gpulinkshark-{cfg.project_name}_dry_run.jsonl"
        if cfg.dry_run
        else None
    )
    jsonl_flag = f' --dry-run-jsonl "{remote_jsonl}"' if remote_jsonl else ""
    job_name = f"gpulinkshark-{cfg.project_name}"
    constraint_line = f"\n#SBATCH --constraint={slurm.constraint}" if slurm.constraint.strip() else ""
    build_cmd = (
        '(cd "$GPULINK_DIR" && apptainer build --force "$GPULINK_SIF" "$GPULINK_DIR/gpuLinkSHARK.def")'
        if slurm.rebuild_sif
        else '[ -f "$GPULINK_SIF" ] || (cd "$GPULINK_DIR" && apptainer build "$GPULINK_SIF" "$GPULINK_DIR/gpuLinkSHARK.def")'
    )

    return f"""#!/usr/bin/env bash
#SBATCH --job-name={job_name}
#SBATCH --chdir=/tmp
#SBATCH --partition={slurm.partition}
#SBATCH --gres={slurm.gres}{constraint_line}
#SBATCH --time={slurm.time_limit}
#SBATCH --mem={slurm.mem}
#SBATCH --cpus-per-task={slurm.cpus_per_task}
#SBATCH --output={slurm.log_dir}/%x_%j.out
#SBATCH --error={slurm.log_dir}/%x_%j.err

set -euo pipefail
export HF_HOME="/shared/$USER/hf_cache"
[ -f "/shared/$USER/.hf_token" ] && export HF_TOKEN="$(cat "/shared/$USER/.hf_token")"
export APPTAINER_CONFIGDIR="/shared/$USER/.apptainer"
export APPTAINER_TMPDIR="/local/$USER/apptainer_tmp_$SLURM_JOB_ID"
export APPTAINER_CACHEDIR="/local/$USER/apptainer_cache_$SLURM_JOB_ID"
SGLANG_SIF="/shared/$USER/containers/sglang-clef.sif"
GPULINK_DIR="/shared/$USER/gpulinkshark_slurm"
GPULINK_SIF="$GPULINK_DIR/gpulinkshark.sif"
mkdir -p "$HF_HOME" "$APPTAINER_CONFIGDIR" "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR" "/shared/$USER/containers" "$GPULINK_DIR"

[ -f "$SGLANG_SIF" ] || apptainer pull "$SGLANG_SIF" docker://lmsysorg/sglang:dev-clef
{build_cmd}

# One port per job, so that jobs on the same node do not use each other's model server.
SERVER_PORT=$((20000 + SLURM_JOB_ID % 10000))
if (exec 3<>"/dev/tcp/127.0.0.1/$SERVER_PORT") 2>/dev/null; then
    echo "ERROR: port $SERVER_PORT is already in use on $(hostname)" >&2
    exit 1
fi

apptainer exec --nv --bind "/shared/$USER:/shared/$USER" "$SGLANG_SIF" sglang serve \\
    --model-path {shlex.quote(cfg.model_name)} \\
    --revision {shlex.quote(cfg.model_revision)} \\
    --host 127.0.0.1 \\
    --port "$SERVER_PORT" \\
    --mem-fraction-static 0.88 \\
    --max-running-requests 8 &
SGLANG_PID=$!

cleanup() {{
    kill "$SGLANG_PID" 2>/dev/null || true
    rm -rf "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
}}
trap cleanup EXIT

apptainer exec --bind "/shared/$USER:/shared/$USER" "$GPULINK_SIF" python3 -m gpulinkshark.main \\
    --db-user {shlex.quote(cfg.db_user)} \\
    --db-password {shlex.quote(cfg.db_password)} \\
    --db-database {shlex.quote(cfg.db_database)} \\
    --db-hostname {shlex.quote(cfg.db_host)} \\
    --db-port {cfg.db_port} \\
    --db-authentication {shlex.quote(cfg.db_authentication)}{ssl_flag} \\
    --log-level {shlex.quote(cfg.log_level)} \\
    --project-name {shlex.quote(cfg.project_name)} \\
    --endpoint-url "http://127.0.0.1:$SERVER_PORT/v1/systemone" \\
    --model {shlex.quote(cfg.model)} \\
    --threshold {cfg.threshold} \\
    --request-timeout-s {cfg.request_timeout_s} \\
    --wait-for-server-s 1200{limit_flag}{dry_run_flag}{jsonl_flag}
"""


def _run_slurm_cmd(slurm: SlurmConfig, remote_cmd: list[str], stdin_text: str | None = None) -> subprocess.CompletedProcess[str]:
    cmd = ["ssh", slurm.ssh_host, shlex.join(remote_cmd)] if slurm.ssh_host else remote_cmd
    try:
        return subprocess.run(cmd, input=stdin_text, text=True, capture_output=True, check=False)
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
    """Locate the gpuLinkSHARK source root containing gpulinkshark/, pyproject.toml, and gpuLinkSHARK.def."""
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
        ):
            return candidate
    raise SlurmSubmissionError(
        "Could not locate gpuLinkSHARK source root (checked: %s)" % ", ".join(str(c) for c in candidates)
    )


def _stage_gpulink_source(slurm: SlurmConfig) -> None:
    """Stage local gpulinkshark sources, pyproject.toml, and gpuLinkSHARK.def to /shared/$USER/gpulinkshark_slurm."""
    repo_root = _find_repo_root()
    required = [repo_root / "gpulinkshark", repo_root / "pyproject.toml", repo_root / "gpuLinkSHARK.def"]

    if slurm.ssh_host:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            for path in required:
                tar.add(
                    path,
                    arcname=path.name,
                    filter=lambda ti: None if "__pycache__" in ti.name.split("/") else ti,
                )
        proc = subprocess.run(
            [
                "ssh",
                slurm.ssh_host,
                'mkdir -p "/shared/$USER/gpulinkshark_slurm" && tar -xf - -C "/shared/$USER/gpulinkshark_slurm"',
            ],
            input=buf.getvalue(),
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            raw_err = proc.stderr.decode("utf-8", errors="replace") if isinstance(proc.stderr, bytes) else (proc.stderr or "")
            raise SlurmSubmissionError(f"Failed to stage gpuLinkSHARK sources via ssh (exit {proc.returncode}): {raw_err.strip()}")
    else:
        target_dir = Path(os.path.expandvars("/shared/$USER/gpulinkshark_slurm"))
        target_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo_root / "pyproject.toml", target_dir / "pyproject.toml")
        shutil.copy2(repo_root / "gpuLinkSHARK.def", target_dir / "gpuLinkSHARK.def")
        shutil.copytree(
            repo_root / "gpulinkshark",
            target_dir / "gpulinkshark",
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )


def submit_to_slurm(cfg: Config, slurm: SlurmConfig) -> str:
    """Stage local build files and submit the rendered sbatch script to Slurm."""
    _stage_gpulink_source(slurm)
    script = render_sbatch_script(cfg, slurm)
    proc = _run_slurm_cmd(slurm, [slurm.sbatch_bin], stdin_text=script)

    if proc.returncode != 0:
        raise SlurmSubmissionError(
            f"Slurm submission failed (exit {proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
        )

    output = proc.stdout.strip()
    if not output:
        raise SlurmSubmissionError("sbatch succeeded but produced empty output")
    return output
