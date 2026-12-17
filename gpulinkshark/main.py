"""CLI entry point for gpuLinkSHARK."""

from __future__ import annotations

import logging
from importlib.metadata import PackageNotFoundError, version

from pycoshark.utils import get_base_argparser

from gpulinkshark.config import DEFAULT_MODEL, Config
from gpulinkshark.linker import GpuLinkSHARK
from gpulinkshark.slurm import (
    SlurmConfig,
    monitor_slurm_job,
    parse_sbatch_job_id,
    submit_to_slurm,
)


def _package_version() -> str:
    try:
        return version("gpuLinkSHARK")
    except PackageNotFoundError:
        return "1.0.0"


def main() -> None:
    parser = get_base_argparser("Link commits to GitHub Issues/PRs with a System One decision model.", _package_version())
    parser.add_argument("-n", "--project-name", required=True, help="Name of the SmartSHARK project.")
    parser.add_argument(
        "--endpoint-url",
        default="http://localhost:30000/v1/systemone",
        help="/v1/systemone endpoint URL.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Model as <name>@<Hugging Face commit> (default: %(default)s). "
        "The commit is required with --push-to-slurm.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.7,
        help="Minimum noul probability required to link.",
    )
    parser.add_argument(
        "--request-timeout-s",
        type=float,
        default=120.0,
        help="HTTP timeout in seconds for model requests; the run fails if it is exceeded.",
    )
    parser.add_argument(
        "--wait-for-server-s",
        type=float,
        default=0.0,
        help="Seconds to wait for the model server's /health before starting (0 = do not wait).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of commits to process (for trial runs).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Log predicted links without writing to MongoDB.",
    )
    parser.add_argument(
        "--dry-run-jsonl",
        default=None,
        help="Optional JSONL path to record per-commit model decisions.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
        help="Logging level.",
    )
    parser.add_argument(
        "--push-to-slurm",
        action="store_true",
        help="Submit gpuLinkSHARK as an sbatch GPU job instead of running locally.",
    )
    parser.add_argument("--slurm-partition", default="", help="Slurm partition (required with --push-to-slurm).")
    parser.add_argument("--slurm-gres", default="gpu:1", help="Slurm GRES specification (default: gpu:1).")
    parser.add_argument(
        "--slurm-constraint",
        default="nvidiagpu&gpumem.24gib",
        help="Slurm node feature constraint (default: nvidiagpu&gpumem.24gib).",
    )
    parser.add_argument("--slurm-time", default="04:00:00", help="Slurm wall-time limit (default: 04:00:00).")
    parser.add_argument("--slurm-mem", default="32G", help="Slurm memory request (default: 32G).")
    parser.add_argument("--slurm-cpus", type=int, default=2, help="Slurm CPUs per task (default: 2).")
    parser.add_argument("--slurm-sbatch-bin", default="sbatch", help="Path to sbatch binary.")
    parser.add_argument("--slurm-ssh-host", default=None, help="Optional SSH host for sbatch submission.")
    parser.add_argument(
        "--slurm-log-dir",
        default="/shared/%u/slurm_logs",
        help="Directory for Slurm stdout/stderr logs (default: /shared/%%u/slurm_logs).",
    )
    parser.add_argument(
        "--slurm-rebuild",
        action="store_true",
        help="Force rebuild of gpulinkshark.sif from gpuLinkSHARK.def on Slurm.",
    )
    parser.add_argument(
        "--no-slurm-follow",
        action="store_true",
        help="Exit immediately after sbatch submission instead of monitoring the job.",
    )

    args = parser.parse_args()
    cfg = Config.from_args(args)

    logging.basicConfig(
        level=getattr(logging, cfg.log_level),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    if args.push_to_slurm:
        slurm_cfg = SlurmConfig(
            partition=args.slurm_partition,
            gres=args.slurm_gres,
            constraint=args.slurm_constraint,
            time_limit=args.slurm_time,
            mem=args.slurm_mem,
            cpus_per_task=args.slurm_cpus,
            sbatch_bin=args.slurm_sbatch_bin,
            ssh_host=args.slurm_ssh_host,
            log_dir=args.slurm_log_dir,
            rebuild_sif=args.slurm_rebuild,
            follow=not args.no_slurm_follow,
        )
        result = submit_to_slurm(cfg, slurm_cfg)
        log = logging.getLogger("gpulinkshark")
        log.info("Slurm submission succeeded: %s", result)
        if slurm_cfg.follow:
            job_id = parse_sbatch_job_id(result)
            try:
                monitor_slurm_job(job_id, cfg.project_name, slurm_cfg)
            except KeyboardInterrupt:
                log.warning("Detached from monitoring; job %s is still running (cancel with: scancel %s)", job_id, job_id)
        return

    GpuLinkSHARK(cfg).run()


if __name__ == "__main__":
    main()
