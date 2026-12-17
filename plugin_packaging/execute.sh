#!/usr/bin/env bash
set -euo pipefail

PLUGIN_PATH="${1:?plugin_path is required}"
DB_USER="${2:-}"
DB_PASSWORD="${3:-}"
DB_DATABASE="${4:?db_database is required}"
DB_HOSTNAME="${5:?db_hostname is required}"
DB_PORT="${6:?db_port is required}"
DB_AUTH="${7:-}"
SSL_ENABLED="${8:-}"
LOG_LEVEL="${9:-INFO}"
PROJECT_NAME="${10:?project_name is required}"
: "${SLURM_JOB_ID:?execute.sh must run in a SLURM job}"
MODEL="${11:?model is required}"
THRESHOLD="${12:-0.7}"

if [ "$LOG_LEVEL" = "None" ] || [ -z "$LOG_LEVEL" ]; then LOG_LEVEL="INFO"; fi
if [[ "$MODEL" != ?*@?* ]]; then
    echo "ERROR: model must be given as <name>@<Hugging Face commit>, got: $MODEL" >&2
    exit 1
fi
if [ "$THRESHOLD" = "None" ] || [ -z "$THRESHOLD" ]; then THRESHOLD="0.7"; fi

if [ -n "${PYCOSHARK_DEV:-}" ] && [ ! -d "$PYCOSHARK_DEV" ]; then
    echo "ERROR: PYCOSHARK_DEV directory does not exist: $PYCOSHARK_DEV" >&2
    exit 1
fi

export HF_HOME="/shared/$USER/hf_cache"
[ -f "/shared/$USER/.hf_token" ] && export HF_TOKEN="$(cat "/shared/$USER/.hf_token")"
export APPTAINER_CONFIGDIR="/shared/$USER/.apptainer"
export APPTAINER_TMPDIR="/local/$USER/apptainer_tmp_$SLURM_JOB_ID"
export APPTAINER_CACHEDIR="/local/$USER/apptainer_cache_$SLURM_JOB_ID"
SGLANG_SIF="/shared/$USER/containers/sglang-clef.sif"
GPULINK_SIF="$PLUGIN_PATH/gpulinkshark.sif"
# The model server gets its own /tmp: SGLang puts a lock file there, which fails if another user on the node owns it.
SERVER_TMPDIR="$APPTAINER_TMPDIR/server_tmp"

# Stop the server and the linking with all their child processes before deleting the folders they write to.
PROCESS_GROUPS=()
cleanup() {
    for SIGNAL in TERM KILL; do
        kill -"$SIGNAL" -- "${PROCESS_GROUPS[@]}" 2>/dev/null || break
        for _ in {1..10}; do
            kill -0 -- "${PROCESS_GROUPS[@]}" 2>/dev/null || break 2
            sleep 1
        done
    done
    rm -rf "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
}
trap cleanup EXIT

mkdir -p "$HF_HOME" "$APPTAINER_CONFIGDIR" "$SERVER_TMPDIR" "$APPTAINER_CACHEDIR" "/shared/$USER/containers"

# /home is not available on all compute nodes: set another HOME, and --ignore-subuid keeps Apptainer from mounting it.
[ -f "$SGLANG_SIF" ] || HOME="$APPTAINER_TMPDIR" apptainer pull "$SGLANG_SIF" docker://lmsysorg/sglang:dev-clef
# The .def file copies the sources with relative paths.
[ -f "$GPULINK_SIF" ] || (cd "$PLUGIN_PATH" && HOME="$APPTAINER_TMPDIR" apptainer build --ignore-subuid "$GPULINK_SIF" gpuLinkSHARK.def)

# One port per job, so that jobs on the same node do not use each other's model server.
SERVER_PORT=$((20000 + SLURM_JOB_ID % 10000))
if (exec 3<>"/dev/tcp/127.0.0.1/$SERVER_PORT") 2>/dev/null; then
    echo "ERROR: port $SERVER_PORT is already in use on $(hostname)" >&2
    exit 1
fi

setsid apptainer exec --nv --bind "/shared/$USER:/shared/$USER" --bind "$SERVER_TMPDIR:/tmp" "$SGLANG_SIF" sglang serve \
    --model-path "${MODEL%%@*}" \
    --revision "${MODEL#*@}" \
    --host 127.0.0.1 \
    --port "$SERVER_PORT" \
    --mem-fraction-static 0.88 \
    --max-running-requests 8 &
SGLANG_PID=$!
PROCESS_GROUPS+=("-$SGLANG_PID")

GPULINK_ARGS=(
    --db-database "$DB_DATABASE"
    --db-hostname "$DB_HOSTNAME"
    --db-port "$DB_PORT"
    --log-level "$LOG_LEVEL"
    --project-name "$PROJECT_NAME"
    --endpoint-url "http://127.0.0.1:$SERVER_PORT/v1/systemone"
    --model "$MODEL"
    --threshold "$THRESHOLD"
    --wait-for-server-s 1200
)
if [ -n "$DB_USER" ] && [ "$DB_USER" != "None" ]; then
    GPULINK_ARGS+=(--db-user "$DB_USER")
fi
if [ -n "$DB_PASSWORD" ] && [ "$DB_PASSWORD" != "None" ]; then
    GPULINK_ARGS+=(--db-password "$DB_PASSWORD")
fi
if [ -n "$DB_AUTH" ] && [ "$DB_AUTH" != "None" ]; then
    GPULINK_ARGS+=(--db-authentication "$DB_AUTH")
fi
if [ -n "$SSL_ENABLED" ] && [ "$SSL_ENABLED" != "None" ]; then
    GPULINK_ARGS+=(--ssl)
fi
# Further arguments go to gpuLinkSHARK unchanged (used by --push-to-slurm).
GPULINK_ARGS+=("${@:13}")

APPTAINER_ARGS=(--bind "/shared/$USER:/shared/$USER")
if [ -n "${PYCOSHARK_DEV:-}" ]; then
    APPTAINER_ARGS+=(--bind "$PYCOSHARK_DEV:/pycoSHARK:ro" --env PYTHONPATH=/pycoSHARK)
fi

setsid apptainer exec "${APPTAINER_ARGS[@]}" "$GPULINK_SIF" python3 -m gpulinkshark.main "${GPULINK_ARGS[@]}" &
LINK_PID=$!
PROCESS_GROUPS+=("-$LINK_PID")

# Whichever process ends first decides: the model server must not exit before the linking is done.
STATUS=0
wait -n -p ENDED_PID "$SGLANG_PID" "$LINK_PID" || STATUS=$?
if [ "$ENDED_PID" = "$SGLANG_PID" ]; then
    echo "ERROR: the model server exited with status $STATUS before gpuLinkSHARK was finished, see its output above" >&2
    exit 1
fi
exit "$STATUS"
