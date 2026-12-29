#!/usr/bin/env bash
# Launch phoenix-fast on this DSW (default 10 denoise steps, port 18770).
set -euo pipefail
FAST=/mnt/oss/zml/checkpoints/phoenix_meituan/fast/phoenix-fast
LOG="${LOG:-/mnt/workspace/zml/tmp/meituan_fast_server.log}"
export PHOENIX_SERVE_STEPS="${PHOENIX_SERVE_STEPS:-10}"
export PHOENIX_SERVE_PORT="${PHOENIX_SERVE_PORT:-18770}"
mkdir -p "$(dirname "$LOG")"
echo "log -> $LOG"
exec bash "$FAST/start_serve_fast_dsw.sh" >"$LOG" 2>&1
