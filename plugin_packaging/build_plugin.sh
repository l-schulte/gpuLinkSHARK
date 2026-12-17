#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
STAGE_DIR="/tmp/gpuLinkSHARK_plugin"

rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR"
cp -R "$ROOT_DIR/gpulinkshark" "$STAGE_DIR/"
cp "$ROOT_DIR/pyproject.toml" "$STAGE_DIR/"
cp "$ROOT_DIR/LICENSE" "$STAGE_DIR/"
cp "$ROOT_DIR/gpuLinkSHARK.def" "$STAGE_DIR/"
cp "$SCRIPT_DIR/"* "$STAGE_DIR/"

cd "$STAGE_DIR"
tar -cvf "$SCRIPT_DIR/gpuLinkSHARK_plugin.tar" \
    --exclude="*.tar" \
    --exclude="build_plugin.sh" \
    --exclude="*/__pycache__" \
    --exclude="*.pyc" \
    *
