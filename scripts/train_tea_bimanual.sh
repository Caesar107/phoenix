#!/usr/bin/env bash
# Dual-arm tea-snack Joint96 finetune. Same launcher as the meituan single-arm run.
# This DSW has one GPU, so the default process count is 1. A DLC job overrides it.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-python3}"
export PYTHONPATH="$ROOT/src:$ROOT" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 DIFFSYNTH_SKIP_DOWNLOAD=true
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export TORCH_COMPILE_ENABLED=false HYDRA_FULL_ERROR=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export EMBODIMENT_REGISTRY="${EMBODIMENT_REGISTRY:-$ROOT/configs/embodiment_registry/local_robot37_arm18_capacity28_v1.json}"
export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:?}"
export WAM_PRETRAIN_CHECKPOINT="${WAM_PRETRAIN_CHECKPOINT:?}"
export CSVAE_CHECKPOINT="${CSVAE_CHECKPOINT:?}"
export DINO_ENCODER_CHECKPOINT="${DINO_ENCODER_CHECKPOINT:?}"
export TEA_DATA_ROOT="${TEA_DATA_ROOT:?}"
export TEA_TEXT_CACHE="${TEA_TEXT_CACHE:?}"
if [[ -f /mnt/workspace/zml/secrets/swanlab.env ]]; then
  set -a
  # shellcheck disable=SC1091
  source /mnt/workspace/zml/secrets/swanlab.env
  set +a
fi
export LOGGER="${LOGGER:-swanlab}"
export TRAIN_LOGGER_PROJECT="${TRAIN_LOGGER_PROJECT:-phoenix-mwa}"
export TRAIN_LOGGER_MODE="${TRAIN_LOGGER_MODE:-cloud}"
export TRAIN_LOGGER_LOGDIR="${TRAIN_LOGGER_LOGDIR:-/mnt/workspace/zml/tmp/swanlab}"
mkdir -p "$TRAIN_LOGGER_LOGDIR"
export WANDB_MODE="${WANDB_MODE:-disabled}" WANDB_PROJECT="${WANDB_PROJECT:-phoenix-mwa}"
export WANDB_DIR="${WANDB_DIR:-/mnt/workspace/zml/tmp/wandb}"
mkdir -p "$WANDB_DIR"
NNODES=1
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
NODE_RANK=0
export RUN_ID="${RUN_ID:?Choose a new run name}"
OUTPUT="${WAM_OUTPUT_ROOT:-/mnt/oss/zml/checkpoints/phoenix_tea_bimanual}/$RUN_ID"
if [[ -e "$OUTPUT" ]]; then
  echo "Refusing existing output $OUTPUT" >&2
  exit 2
fi
mkdir -p "$(dirname "$OUTPUT")"
ARGS=("task=${TASK:-tea_bimanual_joint96}" "output_dir=$OUTPUT"
  "batch_size=${PER_DEVICE_BATCH_SIZE:-1}"
  "max_steps=${MAX_STEPS:-5000}"
  "save_every=${SAVE_EVERY:-500}"
  "gradient_accumulation_steps=${GRAD_ACCUM:-1}" "log_every=${LOG_EVERY:-10}"
  "num_workers=${NUM_WORKERS:-2}" "save_on_train_end=${SAVE_ON_TRAIN_END:-true}"
  "wandb.mode=disabled" "wandb.enabled=false" "wandb.name=$RUN_ID")
exec "$PYTHON" -m accelerate.commands.launch \
  --config_file scripts/accelerate_configs/accelerate_meituan_zero1_offload.yaml \
  --num_machines "$NNODES" --num_processes "$NPROC_PER_NODE" --machine_rank "$NODE_RANK" \
  --main_process_ip 127.0.0.1 --main_process_port "${MASTER_PORT:-24492}" \
  --deepspeed_multinode_launcher standard scripts/train.py "${ARGS[@]}"
