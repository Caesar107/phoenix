#!/usr/bin/env bash
# Serve the meituan Joint96 RTC policy (cloud inference on this DSW).
#
# Default: 20261205_zml_rtc_v2 latest slot (step 20000), port 18080, cuda:0, 5 denoise steps.
# Reach from the robot PC via SSH tunnel to 127.0.0.1:18080.
#
# Usage:
#   bash /mnt/workspace/zml/code/Phoenix-MWA/serve_meituan_rtc.sh
#   DEVICE=cuda:1 PORT=18080 bash .../serve_meituan_rtc.sh
#   STEP=15000 bash .../serve_meituan_rtc.sh          # pin a specific saved step
#   CHECKPOINT=/path/to/slot_x.pt bash .../serve_meituan_rtc.sh
#   SAMPLE_STEPS=10 bash .../serve_meituan_rtc.sh     # override back to 10 steps
set -euo pipefail

DEPLOY="${DEPLOY:-/mnt/workspace/zml/deploy/phoenix_meituan_rm65b}"
RUN_DIR="${RUN_DIR:-/mnt/oss/zml/checkpoints/phoenix_meituan/20261205_zml_rtc_v2}"
export DEVICE="${DEVICE:-cuda:0}"
export PORT="${PORT:-18080}"
export SAMPLE_STEPS="${SAMPLE_STEPS:-5}"
export RUN_DIR

if [[ -z "${CHECKPOINT:-}" ]]; then
  if [[ -n "${STEP:-}" ]]; then
    CHECKPOINT="$(python3 - "$RUN_DIR/checkpoints/weights/weights_manifest.json" "$STEP" <<'EOF'
import json, sys
manifest = json.load(open(sys.argv[1]))
step = int(sys.argv[2])
for slot in manifest["slots"]:
    if int(slot["step"]) == step:
        print(slot["path"])
        break
else:
    raise SystemExit(f"no checkpoint for step={step} in {sys.argv[1]}")
EOF
)"
    CHECKPOINT="$RUN_DIR/checkpoints/weights/$CHECKPOINT"
  fi
fi
export CHECKPOINT="${CHECKPOINT:-}"

LOG="${LOG:-/mnt/workspace/zml/tmp/meituan_server.log}"
mkdir -p "$(dirname "$LOG")"
echo "RUN_DIR=$RUN_DIR"
echo "CHECKPOINT=${CHECKPOINT:-<latest from manifest>}"
echo "DEVICE=$DEVICE PORT=$PORT SAMPLE_STEPS=$SAMPLE_STEPS"
echo "log -> $LOG"
cd "$DEPLOY"
exec bash serve.sh >"$LOG" 2>&1
