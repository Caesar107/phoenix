#!/usr/bin/env bash
# Serve the meituan place Joint96 RTC policy on 127.0.0.1:18080.
# Letterboxes the 640x480 wrist frame. Do not use the pick crop server for this run.
#
#   bash /mnt/workspace/zml/code/Phoenix-MWA/serve_meituan_place.sh
#   STEP=5000 bash /mnt/workspace/zml/code/Phoenix-MWA/serve_meituan_place.sh
set -euo pipefail

DEPLOY="${DEPLOY:-/mnt/workspace/zml/deploy/phoenix_meituan_rm65b}"
RUN_DIR="${RUN_DIR:-/mnt/oss/zml/checkpoints/phoenix_meituan/20261219_meituan_place_rtc_v1}"
DATA_ROOT="${DATA_ROOT:-/mnt/oss/zml/datasets/meituan_place_joint96}"
TEXT_CACHE="${TEXT_CACHE:-/mnt/oss/zml/datasets/meituan_place_joint96/text}"
INSTRUCTION="${INSTRUCTION:-place the takeout bag on an empty spot on the shelf}"
export DEVICE="${DEVICE:-cuda:0}"
export PORT="${PORT:-18080}"
export SAMPLE_STEPS="${SAMPLE_STEPS:-5}"
export RUN_DIR

if [[ -z "${CHECKPOINT:-}" ]]; then
  if [[ -n "${STEP:-}" ]]; then
    slot="$(python3 - "$RUN_DIR/checkpoints/weights/weights_manifest.json" "$STEP" <<'EOF'
import json, sys
manifest = json.load(open(sys.argv[1]))
step = int(sys.argv[2])
for item in manifest["slots"]:
    if int(item["step"]) == step:
        print(item["path"])
        break
else:
    raise SystemExit(f"no checkpoint for step={step}")
EOF
)"
    CHECKPOINT="$RUN_DIR/checkpoints/weights/$slot"
  fi
fi
export CHECKPOINT="${CHECKPOINT:-}"

LOG="${LOG:-/mnt/workspace/zml/tmp/meituan_place_server.log}"
mkdir -p "$(dirname "$LOG")"
echo "RUN_DIR=$RUN_DIR"
echo "CHECKPOINT=${CHECKPOINT:-<latest from manifest>}"
echo "DEVICE=$DEVICE PORT=$PORT SAMPLE_STEPS=$SAMPLE_STEPS"
echo "instruction=$INSTRUCTION"
echo "image=letterbox"
echo "log -> $LOG"
cd "$DEPLOY"
exec bash serve.sh \
  --data-root "$DATA_ROOT" \
  --text-cache "$TEXT_CACHE" \
  --instruction "$INSTRUCTION" \
  --image-mode letterbox \
  >"$LOG" 2>&1
