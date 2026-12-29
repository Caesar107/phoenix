#!/usr/bin/env bash
# Dual-arm clean_table Joint96 finetune for one 4-GPU DLC job.
# Same recipe as tea: training-time RTC delay 10, 20000 steps, save every
# 5000, 16 workers, lr 5e-5. Per-GPU batch is 8 (global 32).
# ZeRO-1 with optimizer offload.
# Data is the letterboxed full-frame package (no center crop).
# stats.json order is L7, left gripper, R7, right gripper.
# The package keeps the tea dual16 contract so the tea reader can load it.
#
# ========== DLC 控制台 ==========
# 任务类型: PyTorch, 节点数 1, 每节点 GPU 4 (A800/A100 80GB)
# 镜像: 当前这台 DSW 的用户镜像。训练依赖在镜像里的 /usr/local/bin/python3
#       (torch 2.10+cu128, accelerate, deepspeed, swanlab)，不在 NAS 上。
# 三方库: 留空，不要填 pip 安装。
# 挂载: NAS /mnt/workspace ，OSS 挂到 /mnt/oss/zml
#       (数据、权重、checkpoint、日志、swanlab.env 都靠这两个挂载)
# 启动命令:
#   bash /mnt/workspace/zml/code/Phoenix-MWA-posttrain/scripts/dlc_train_clean_table_bimanual.sh
# ================================
set -euo pipefail

ROOT="/mnt/workspace/zml/code/Phoenix-MWA-posttrain"
cd "${ROOT}"

export CUDA_VISIBLE_DEVICES="${GPUS:-0,1,2,3}"
export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-/mnt/oss/zml/models/Phoenix-MWA}"
export WAM_PRETRAIN_CHECKPOINT="${WAM_PRETRAIN_CHECKPOINT:-/mnt/oss/zml/models/Phoenix-MWA/pretrain/pretrain_256013.pt}"
export CSVAE_CHECKPOINT="${CSVAE_CHECKPOINT:-/mnt/oss/zml/models/Phoenix-MWA/csvae/csvae.pt}"
export DINO_ENCODER_CHECKPOINT="${DINO_ENCODER_CHECKPOINT:-/mnt/oss/zml/models/Phoenix-MWA/phoenix_encoder/step_00110000.pt}"
export TEA_DATA_ROOT="${TEA_DATA_ROOT:-/mnt/oss/zml/datasets/clean_table_joint96_fullframe}"
export TEA_TEXT_CACHE="${TEA_TEXT_CACHE:-/mnt/oss/zml/datasets/clean_table_joint96_fullframe/text}"
export WAM_OUTPUT_ROOT="${WAM_OUTPUT_ROOT:-/mnt/oss/zml/checkpoints/phoenix_clean_table_bimanual}"
export NPROC_PER_NODE=4
export PER_DEVICE_BATCH_SIZE=8
export GRAD_ACCUM=1
export NUM_WORKERS=16
export MAX_STEPS="${MAX_STEPS:-20000}"
export SAVE_EVERY="${SAVE_EVERY:-5000}"
export LOG_EVERY="${LOG_EVERY:-10}"
export TASK=tea_bimanual_joint96_rtc
export RUN_ID="${RUN_ID:-20261223_clean_table_bimanual_rtc_v1}"
export PYTHON="${PYTHON:-/usr/local/bin/python3}"
export PYTHONUNBUFFERED=1
if [[ ! -x "${PYTHON}" ]]; then
  echo "[dlc-clean-table-bimanual] missing ${PYTHON}. Use this DSW's image; the training packages are not on NAS." >&2
  exit 1
fi

IFS=',' read -ra GPU_LIST <<< "${CUDA_VISIBLE_DEVICES}"
if [[ "${#GPU_LIST[@]}" -ne 4 ]]; then
  echo "[dlc-clean-table-bimanual] need 4 GPUs, got ${CUDA_VISIBLE_DEVICES}" >&2
  exit 1
fi
if [[ ! -f "${TEA_DATA_ROOT}/meta/info.json" ]]; then
  echo "[dlc-clean-table-bimanual] missing package ${TEA_DATA_ROOT}" >&2
  exit 1
fi
if [[ ! -d "${TEA_TEXT_CACHE}" ]]; then
  echo "[dlc-clean-table-bimanual] missing text cache ${TEA_TEXT_CACHE}" >&2
  exit 1
fi
if [[ ! -f "${WAM_PRETRAIN_CHECKPOINT}" ]]; then
  echo "[dlc-clean-table-bimanual] missing pretrain ${WAM_PRETRAIN_CHECKPOINT}" >&2
  exit 1
fi

LOG_DIR="/mnt/oss/zml/logs/phoenix_clean_table_bimanual/${RUN_ID}"
mkdir -p "${LOG_DIR}"
LOG="${LOG_DIR}/train.log"
echo "DLC_START $(date -Iseconds) gpus=${CUDA_VISIBLE_DEVICES} batch=${PER_DEVICE_BATCH_SIZE} steps=${MAX_STEPS} run=${RUN_ID} data=${TEA_DATA_ROOT}" | tee -a "${LOG}"
set +e
bash "${ROOT}/scripts/train_tea_bimanual.sh" 2>&1 | tee -a "${LOG}"
code=${PIPESTATUS[0]}
set -e
echo "DLC_END $(date -Iseconds) code=${code} run=${RUN_ID}" | tee -a "${LOG}"
exit "${code}"
