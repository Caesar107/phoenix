#!/usr/bin/env bash
# 双臂回到 teleop home。默认双手保持当前手型；加 --reset-hands 才把手摆回 ready。
# 臂：teleop_params.yaml home_positions
# 手：默认不连接、不下发手势；--reset-hands 连接 O6 发 ready（左 101,101,101,111 / 右 0,121,121,121,121）。
#
# 用法:
#   bash scripts/goto_teleop_home.sh                       # 只打印目标
#   bash scripts/goto_teleop_home.sh --go --yes            # 只复位臂
#   bash scripts/goto_teleop_home.sh --go --yes --reset-hands   # 臂 + 手回 ready
#   bash scripts/goto_teleop_home.sh --go --yes --left-only     # 只左臂（配 --reset-hands 则只左手）
#
# 建议先: bash scripts/prep_vla_station.sh

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${HOME}/miniconda3/envs/zml_perception/bin/python"
if [[ ! -x "$PY" ]]; then
  echo "need $PY" >&2
  exit 1
fi
cd "$ROOT"
exec "$PY" tools/goto_teleop_home.py "$@"
