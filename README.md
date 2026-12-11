# gpuLinkSHARK

Links commit messages to same-repository GitHub Issues and Pull Requests using a System 1 decision model (`Cloudflare/clef` or `Cloudflare/clef-flash`) via `/v1/systemone`.

## Assumptions (Optimal Path)

Any deviation from these assumptions raises an explicit exception rather than falling back:
- Python >= 3.10.
- Exactly one `Project`, one `VCSSystem`, and one GitHub `IssueSystem` (`github` in URL with a valid `owner/repo` slug).
- Every `Commit` has a non-null `message`.
- Every `Issue` has a unique, non-empty `external_id`.
- Commits with $>64$ candidate numbers are automatically chunked into 64-question Clef requests.
- The Clef `/v1/systemone` endpoint is reachable and returns valid `choice` answers with `probabilities`.

## Output

- `Commit.linked_issue_ids` is overwritten for every processed commit (also with `[]`), so links from earlier runs or other linkers do not survive a rerun.
- One `GpuLinkResult` per commit and `IssueSystem` with at least one candidate stores each candidate's `issue_id` and Clef `probability`; a candidate is linked if `probability >= threshold`. Results of earlier runs are removed for commits that no longer have candidates.

## Default Model

By default, `gpuLinkSHARK` uses **`Cloudflare/clef-flash`** (configured in `main.py`, `plugin_packaging/execute.sh`, and `plugin_packaging/info.json`):
- **Architecture:** 9B-parameter System 1 decision model (Qwen backbone + joint schema head), served via `sglang serve` on `/v1/systemone`.
- **Resource profile:** ~20–24 GB VRAM in BF16 (requiring a 24 GiB GPU constraint) and ~18 GB host RAM during weight loading (`32G` SLURM RAM, `2` CPUs).
- **Override:** Pass `--clef-model <model-id>` (or set `clef_model` in `serverSHARK`), e.g., `Cloudflare/clef` (27B, requires a larger-VRAM GPU).

## Usage

### Local / Direct Execution (on a GPU node with Clef running)

```bash
python3 -m gpulinkshark.main \
  -U "$DB_USER" -P "$DB_PW" -DB "$DB_NAME" -H "$DB_HOST" -p "$DB_PORT" -a admin \
  --project-name my-project \
  --clef-url http://127.0.0.1:30000/v1/systemone \
  --clef-model Cloudflare/clef-flash \
  --threshold 0.7
```

### Manual Push to Slurm (`--push-to-slurm`)

Submits an `sbatch` GPU job that stages `gpuLinkSHARK` to `/shared/$USER/gpulinkshark_slurm`, builds `gpulinkshark.sif` from `gpuLinkSHARK.def` (pass `--slurm-rebuild` to force a rebuild), starts `sglang serve` on the Slurm GPU node (caching Hugging Face weights in `/shared/$USER/hf_cache`), and connects back to MongoDB on `"$DB_HOST"` (loopback `db-hostname` values are rejected):

```bash
python3 -m gpulinkshark.main \
  -U "$DB_USER" -P "$DB_PW" -DB "$DB_NAME" -H "$DB_HOST" -p "$DB_PORT" -a admin \
  --project-name my-project \
  --push-to-slurm \
  --slurm-partition short \
  --slurm-gres gpu:1 \
  --slurm-constraint "nvidiagpu&gpumem.24gib" \
  --slurm-mem 32G \
  --slurm-cpus 2 \
  --limit 20 \
  --dry-run
```

Run from a `gpuLinkSHARK` checkout (or container), and pass `--slurm-ssh-host <login-node>` if `sbatch` is not available directly on the submitting host.

### Standalone Container

Build the standalone container image from `Containerfile`:

```bash
podman build -f Containerfile -t gpu-link-shark:1.0.0 .
```

### serverSHARK Plugin Packaging

`plugin_packaging/` contains `info.json`, `schema.json`, `install.sh`, `execute.sh`, and `build_plugin.sh` to build `gpuLinkSHARK_plugin.tar` for `serverSHARK` orchestration.

When executing `gpuLinkSHARK` in `serverSHARK`, these SLURM resource parameters are pre-configured from `plugin_packaging/info.json` (and can be overridden in the execution form):
- **Job queue:** `gpu` (or `short` for runs under `1:00:00`)
- **Cores per job:** `2`
- **Time limit:** `04:00:00`
- **Memory:** `32G`
- **GRES:** `gpu:1`
- **Constraint:** `nvidiagpu&gpumem.24gib`
