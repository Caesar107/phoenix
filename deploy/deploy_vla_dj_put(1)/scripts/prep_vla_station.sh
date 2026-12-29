#!/usr/bin/env bash
# 给 VLA 闭环腾出真机：停 luban 占臂 → 臂退出 rtControlling → 拉 CAN → 确认相机话题。
#
# 用法（另开终端，隧道保持不动）:
#   bash scripts/prep_vla_station.sh
#   bash scripts/prep_vla_station.sh --keep-luban-cameras   # 只停控制栈，不动已在跑的相机
#
# 然后:
#   python run.py --go --task tea --yes --seconds 20 --exec 2

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KEEP_CAMERAS=1
STOP_LUBAN=1

for arg in "$@"; do
  case "$arg" in
    --keep-luban-cameras) KEEP_CAMERAS=1 ;;
    --restart-cameras) KEEP_CAMERAS=0 ;;
    --skip-luban-stop) STOP_LUBAN=0 ;;
    -h|--help)
      sed -n '1,12p' "$0"
      exit 0
      ;;
    *)
      echo "unknown arg: $arg" >&2
      exit 2
      ;;
  esac
done

export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"

echo "==[1/4] stop luban framework (free Rokae RT) =="
if [[ "$STOP_LUBAN" -eq 1 ]]; then
  for svc in \
    "${HOME}/wyf/luban_framework/scripts/service.sh" \
    "${HOME}/luban_framework/scripts/service.sh"
  do
    if [[ -x "$svc" || -f "$svc" ]]; then
      echo "  -> bash $svc stop"
      # 未起过 framework 时 mode 文件可能空，stop 会报 Invalid cleanup mode
      bash "$svc" stop 2>&1 | tail -20 || true
      break
    fi
  done
  # 宿主机残留
  systemctl --user stop real-executor.service 2>/dev/null || true
  pkill -f real_executor_server.py 2>/dev/null || true
  pkill -f launch_onboard_nodes 2>/dev/null || true
  # 容器内再踢一次硬件关闭钩子（失败可忽略）
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -qx evo_dev_evolabs; then
    echo "  -> docker exec evo_dev_evolabs --stop-hardware (best effort)"
    docker exec evo_dev_evolabs bash -lc \
      'cd /evo && bash scripts/run_real_services.sh --stop-hardware' \
      >/tmp/vla_stop_hw.log 2>&1 || echo "  warn: stop-hardware failed (see /tmp/vla_stop_hw.log)"
  fi
  sleep 1
else
  echo "  skip (--skip-luban-stop)"
fi

echo "==[2/4] force arms out of rtControlling =="
PY=""
if [[ -x "${HOME}/miniconda3/envs/zml_perception/bin/python" ]]; then
  PY="${HOME}/miniconda3/envs/zml_perception/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY="$(command -v python3)"
else
  echo "  ERROR: need zml_perception python" >&2
  exit 1
fi
cd "$ROOT"
PYTHONPATH="${ROOT}/vendor:${ROOT}:${PYTHONPATH:-}" "$PY" - <<'PY'
import sys
sys.path.insert(0, ".")
sys.path.insert(0, "vendor")
from config import LEFT_IP, RIGHT_IP
from lib import arm_sdk as sdk
from rokae.xCoreSDK_python import Cobot_7

for name, ip in (("left", LEFT_IP), ("right", RIGHT_IP)):
    arm = Cobot_7(ip)
    ec = {}
    print(f"  {name} {ip} before op={arm.operationState(ec)}")
    sdk.force_leave_rt(arm, label=name)
    print(f"  {name} after  op={arm.operationState(ec)}")
    try:
        arm.disconnectFromRobot(ec)
    except Exception:
        pass
PY

echo "==[3/4] CAN up =="
if [[ -f "${ROOT}/scripts/setup_can.sh" ]]; then
  # 可能要 sudo；失败只警告
  bash "${ROOT}/scripts/setup_can.sh" can0 can1 || echo "  warn: setup_can failed (need sudo?)"
else
  echo "  skip: no setup_can.sh"
fi
ip -br link show type can 2>/dev/null || true

echo "==[4/4] cameras =="
if [[ "$KEEP_CAMERAS" -eq 1 ]]; then
  echo "  keep existing camera publishers (evo_dev Orbbec if already up)"
  echo "  expected topics (ROS_DOMAIN_ID=${ROS_DOMAIN_ID}):"
  echo "    /clawbot_cam_waist/color/image_raw"
  echo "    /clawbot_cam_left/color/image_raw"
  echo "    /clawbot_cam_right/color/image_raw"
else
  echo "  restart cameras via scripts/start_cameras.sh"
  bash "${ROOT}/scripts/start_cameras.sh" || true
fi

echo
echo "OK. 隧道保持后跑:"
echo "  cd ${ROOT}"
echo "  conda activate zml_perception"
echo "  python run.py --go --task tea --yes --seconds 20 --exec 2"
echo "Ctrl+C = 急停"
