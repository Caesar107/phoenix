#!/usr/bin/env bash
# 启动本站 Orbbec 三路（waist + left + right），供 run.py 订阅 /color/image_raw。
#
# 默认走 docker evo_dev 里的 cameras_run_collection.sh（和本机此前能出图的命令一致）。
# 不转发到 luban 的 DECXIN UVC start_cameras.sh。
#
# 用法:
#   bash scripts/start_cameras.sh
#   START_CAMERAS_EXTERNAL=/path/to/script bash scripts/start_cameras.sh
#   CAMERA_JSON=/etc/linkerbot_config/device/evolabs-pc_camera.json bash scripts/start_cameras.sh
# Stop: Ctrl+C
#
# 话题 (ROS_DOMAIN_ID=0):
#   /clawbot_cam_waist/color/image_raw
#   /clawbot_cam_left/color/image_raw
#   /clawbot_cam_right/color/image_raw

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# 本包约定：domain 0 + rmw_zenoh_cpp（与现场采集栈及 config.py / run.py 一致）。
# 相机若走默认 FastDDS，run.py（zenoh）只能看到话题名收不到图。
# 忽略 shell 里残留的错误 domain 等；要用环境值时设 VLA_KEEP_ROS_ENV=1。
if [[ -z "${VLA_KEEP_ROS_ENV:-}" ]]; then
  export ROS_DOMAIN_ID="${VLA_ROS_DOMAIN_ID:-0}"
  export RMW_IMPLEMENTATION="${VLA_RMW:-rmw_zenoh_cpp}"
  export ROS_AUTOMATIC_DISCOVERY_RANGE="${VLA_ROS_DISCOVERY:-LOCALHOST}"
else
  export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
  export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_zenoh_cpp}"
  export ROS_AUTOMATIC_DISCOVERY_RANGE="${ROS_AUTOMATIC_DISCOVERY_RANGE:-LOCALHOST}"
fi
# host 路径给本机；docker 内用 /evo 挂载路径（见下方 docker exec）。
ZENOH_SESSION_CONFIG_HOST="${ZENOH_SESSION_CONFIG_URI:-${HOME}/wyf/luban_framework/config/profiles/common/zenoh/session_config.json5}"
ZENOH_SESSION_CONFIG_DOCKER="${ZENOH_SESSION_CONFIG_DOCKER:-/evo/config/profiles/common/zenoh/session_config.json5}"
if [[ -f "${ZENOH_SESSION_CONFIG_HOST}" ]]; then
  export ZENOH_SESSION_CONFIG_URI="${ZENOH_SESSION_CONFIG_HOST}"
fi

# 显式外部脚本优先
if [[ -n "${START_CAMERAS_EXTERNAL:-}" ]]; then
  if [[ ! -f "${START_CAMERAS_EXTERNAL}" ]]; then
    echo "ERROR: START_CAMERAS_EXTERNAL not found: ${START_CAMERAS_EXTERNAL}" >&2
    exit 1
  fi
  echo "[cameras] exec START_CAMERAS_EXTERNAL=${START_CAMERAS_EXTERNAL} (ROS_DOMAIN_ID=${ROS_DOMAIN_ID})"
  exec bash "${START_CAMERAS_EXTERNAL}" "$@"
fi

CAMERA_JSON="${CAMERA_JSON:-/etc/linkerbot_config/device/$(hostname)_camera.json}"
ORBBEC_DOCKER="${ORBBEC_DOCKER:-${CAMERA_DOCKER:-evo_dev_evolabs}}"
DOCKER_USER="${DOCKER_USER:-$(id -u):$(id -g)}"
STREAMING_VIDEO_ON="${STREAMING_VIDEO_ON:-false}"
# Host-side notes; collection log_dir is chosen after pick_runner (docker cannot write $HOME).
HOST_LOG_DIR="${HOST_LOG_DIR:-${HOME}/log/cameras}"
mkdir -p "${HOST_LOG_DIR}" 2>/dev/null || true

# Station defaults (evolabs-pc Orbbec); JSON overrides when present.
SN_WAIST="${ORBBEC_WAIST_SN:-CPB94630004L}"
SN_LEFT="${ORBBEC_LEFT_SN:-AY696630025}"
SN_RIGHT="${ORBBEC_RIGHT_SN:-AY6H3630185}"
LAUNCH_WAIST="${ORBBEC_WAIST_LAUNCHER:-orbbec/orbbec.waist_gemini335L.composable.sh}"
LAUNCH_LEFT="${ORBBEC_LEFT_LAUNCHER:-orbbec/orbbec.left_wrist_gemini2.composable.sh}"
LAUNCH_RIGHT="${ORBBEC_RIGHT_LAUNCHER:-orbbec/orbbec.right_wrist_gemini2.composable.sh}"

load_sns_from_json() {
  local json="$1"
  [[ -f "$json" ]] || return 0
  python3 - "$json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
waist = (d.get("camera_waist") or d.get("camera_head") or "").strip()
left = (d.get("camera_left") or "").strip()
right = (d.get("camera_right") or "").strip()
if waist:
    print(f"SN_WAIST={waist}")
if left:
    print(f"SN_LEFT={left}")
if right:
    print(f"SN_RIGHT={right}")
PY
}

eval "$(load_sns_from_json "${CAMERA_JSON}")"

list_orbbec_usb() {
  local d
  for d in /sys/bus/usb/devices/*/idVendor; do
    [[ -f "$d" ]] || continue
    [[ "$(cat "$d" 2>/dev/null)" == "2bc5" ]] || continue
    local base product sn
    base="$(dirname "$d")"
    product="$(cat "${base}/product" 2>/dev/null || true)"
    sn="$(cat "${base}/serial" 2>/dev/null || true)"
    echo "  $(basename "${base}") product=${product} sn=${sn}"
  done
}

pick_runner() {
  if [[ -x /evo/scripts/sensors/cameras_run_collection.sh ]]; then
    echo "local"
    return 0
  fi
  if command -v docker >/dev/null 2>&1 \
    && docker inspect -f '{{.State.Running}}' "${ORBBEC_DOCKER}" 2>/dev/null | grep -qx true; then
    echo "docker"
    return 0
  fi
  echo "none"
}

RUNNER="$(pick_runner)"
if [[ "${RUNNER}" == "none" ]]; then
  echo "ERROR: need /evo/scripts/sensors/cameras_run_collection.sh or running docker '${ORBBEC_DOCKER}'" >&2
  exit 1
fi

# docker 用户无 $HOME 写权限；用 /tmp（已 bind）或 /evo/.ws/logs。
if [[ -n "${LOG_DIR:-}" ]]; then
  :
elif [[ "${RUNNER}" == "docker" ]]; then
  LOG_DIR="/tmp/vla_cameras_logs"
else
  LOG_DIR="${HOST_LOG_DIR}"
fi
mkdir -p "${LOG_DIR}" 2>/dev/null || true

COLLECTION_ARGS=(
  --camera left "${SN_LEFT}" "${LAUNCH_LEFT}" 2 ORBBEC_CAMERA_SN --rotation left 0
  --camera right "${SN_RIGHT}" "${LAUNCH_RIGHT}" 4 ORBBEC_CAMERA_SN --rotation right 0
  --camera waist "${SN_WAIST}" "${LAUNCH_WAIST}" 6 ORBBEC_CAMERA_SN --rotation waist 0
  --streaming "${STREAMING_VIDEO_ON}"
  --log-dir "${LOG_DIR}"
)

echo "==========================="
echo " deploy_vla_dj_put start_cameras (Orbbec)"
echo "==========================="
echo "CAMERA_JSON=${CAMERA_JSON}"
echo "SN waist=${SN_WAIST} left=${SN_LEFT} right=${SN_RIGHT}"
echo "runner=${RUNNER} docker=${ORBBEC_DOCKER} user=${DOCKER_USER}"
echo "ROS_DOMAIN_ID=${ROS_DOMAIN_ID} RMW=${RMW_IMPLEMENTATION} discovery=${ROS_AUTOMATIC_DISCOVERY_RANGE}"
echo "zenoh_session=${ZENOH_SESSION_CONFIG_URI:-<unset>} docker_zenoh=${ZENOH_SESSION_CONFIG_DOCKER}"
echo "streaming=${STREAMING_VIDEO_ON} log_dir=${LOG_DIR}"
echo "Orbbec USB now:"
list_orbbec_usb || true
echo "expected topics:"
echo "  /clawbot_cam_waist/color/image_raw"
echo "  /clawbot_cam_left/color/image_raw"
echo "  /clawbot_cam_right/color/image_raw"

kill_camera_procs() {
  local sig="${1:-TERM}"
  pkill -"${sig}" -x OrbbecViewer 2>/dev/null || true
  pkill -"${sig}" -f 'cameras_run_collection\.sh' 2>/dev/null || true
  pkill -"${sig}" -f 'ros2 launch orbbec_camera' 2>/dev/null || true
  pkill -"${sig}" -f 'orbbec\.(waist|left_wrist|right_wrist|head|single).*composable' 2>/dev/null || true
  pkill -"${sig}" -f 'clawbot_cam_(head|left|right|waist)_container' 2>/dev/null || true
  ps -eo pid,comm,args | awk '
    /component_conta/ && /clawbot_cam_/ {print $1}
    /component_container_mt/ && /clawbot_cam_/ {print $1}
  ' | sort -u | xargs -r kill -"${sig}" 2>/dev/null || true

  if [[ "${RUNNER}" == "docker" ]]; then
    docker exec "${ORBBEC_DOCKER}" bash -lc "
      pkill -${sig} -x OrbbecViewer 2>/dev/null || true
      pkill -${sig} -f 'cameras_run_collection\\.sh' 2>/dev/null || true
      pkill -${sig} -f 'ros2 launch orbbec_camera' 2>/dev/null || true
      pkill -${sig} -f 'orbbec\\.(waist|left_wrist|right_wrist|head|single).*composable' 2>/dev/null || true
      pkill -${sig} -f 'clawbot_cam_(head|left|right|waist)_container' 2>/dev/null || true
      ps -eo pid,comm,args | awk '/component_conta/ && /clawbot_cam_/ {print \$1}' | sort -u | xargs -r kill -${sig} 2>/dev/null || true
    " >/dev/null 2>&1 || true
  fi
}

echo "[1] cleanup old camera publishers"
kill_camera_procs TERM
sleep 2
kill_camera_procs KILL
sleep 1
# orbbec lock files are per-role: orbbec_device_lock_{waist,left,...}
rm -f /dev/shm/orbbec_device_lock /dev/shm/orbbec_device_lock_* 2>/dev/null || true
rm -f /dev/shm/fastrtps_port7005 /dev/shm/fastrtps_port7007 /dev/shm/fastrtps_port7009 2>/dev/null || true
if [[ "${RUNNER}" == "docker" ]]; then
  docker exec "${ORBBEC_DOCKER}" bash -lc '
    rm -f /dev/shm/orbbec_device_lock /dev/shm/orbbec_device_lock_* \
          /dev/shm/fastrtps_port7005 \
          /dev/shm/fastrtps_port7007 \
          /dev/shm/fastrtps_port7009 2>/dev/null || true
  ' >/dev/null 2>&1 || true
fi

echo "[2] ensure zenoh router (rmw_zenohd)"
# rmw_zenoh_cpp peers 需要 router，否则相机进程起了但 run.py 收不到图。
ensure_zenohd() {
  if pgrep -f '/rmw_zenoh_cpp/rmw_zenohd' >/dev/null 2>&1; then
    echo "[zenoh] rmw_zenohd already running"
    return 0
  fi
  if [[ "${RUNNER}" == "docker" ]]; then
    docker exec -d \
      -u "${DOCKER_USER}" \
      -e HOME=/tmp \
      -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID}" \
      -e RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION}" \
      -e ROS_AUTOMATIC_DISCOVERY_RANGE="${ROS_AUTOMATIC_DISCOVERY_RANGE}" \
      -e ZENOH_SESSION_CONFIG_URI="${ZENOH_SESSION_CONFIG_DOCKER}" \
      "${ORBBEC_DOCKER}" \
      bash -lc '
        set +u
        source /opt/ros/jazzy/setup.bash
        [[ -f /evo/install/setup.bash ]] && source /evo/install/setup.bash
        set -u
        exec ros2 run rmw_zenoh_cpp rmw_zenohd
      '
  else
    (
      set +u
      # shellcheck disable=SC1091
      source /opt/ros/jazzy/setup.bash 2>/dev/null || true
      [[ -f /evo/install/setup.bash ]] && source /evo/install/setup.bash
      set -u
      export ROS_DOMAIN_ID RMW_IMPLEMENTATION ROS_AUTOMATIC_DISCOVERY_RANGE
      export ZENOH_SESSION_CONFIG_URI="${ZENOH_SESSION_CONFIG_URI:-${ZENOH_SESSION_CONFIG_DOCKER}}"
      nohup ros2 run rmw_zenoh_cpp rmw_zenohd >/tmp/vla_rmw_zenohd.log 2>&1 &
    )
  fi
  sleep 1
  if pgrep -f '/rmw_zenoh_cpp/rmw_zenohd' >/dev/null 2>&1; then
    echo "[zenoh] rmw_zenohd started"
  else
    echo "[zenoh] WARNING: rmw_zenohd not detected; topics may be invisible to run.py" >&2
  fi
}
ensure_zenohd

echo "[3] start Orbbec collection"
COLLECTION_CMD=(
  bash /evo/scripts/sensors/cameras_run_collection.sh
  "${COLLECTION_ARGS[@]}"
)

cleanup() {
  echo ""
  echo "[cameras] stopping..."
  kill_camera_procs TERM
  sleep 1
  kill_camera_procs KILL
}
trap cleanup EXIT INT TERM

if [[ "${RUNNER}" == "local" ]]; then
  export STREAMING_VIDEO_ON
  export RMW_IMPLEMENTATION
  export ZENOH_SESSION_CONFIG_URI="${ZENOH_SESSION_CONFIG_URI:-${ZENOH_SESSION_CONFIG_DOCKER}}"
  cd /evo
  "${COLLECTION_CMD[@]}"
else
  # Same uid as host; must use rmw_zenoh_cpp so run.py (zenoh) receives frames.
  docker exec \
    -u "${DOCKER_USER}" \
    -e HOME=/tmp \
    -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID}" \
    -e RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION}" \
    -e ROS_AUTOMATIC_DISCOVERY_RANGE="${ROS_AUTOMATIC_DISCOVERY_RANGE}" \
    -e ZENOH_SESSION_CONFIG_URI="${ZENOH_SESSION_CONFIG_DOCKER}" \
    -e STREAMING_VIDEO_ON="${STREAMING_VIDEO_ON}" \
    -e CAM_ALL_LOG_TO_FILE=true \
    "${ORBBEC_DOCKER}" \
    bash -lc '
      set +u
      source /opt/ros/jazzy/setup.bash
      [[ -f /evo/install/setup.bash ]] && source /evo/install/setup.bash
      set -u
      export ROS_HOME=/tmp/ros_home_cameras_vla
      mkdir -p "$ROS_HOME/log"
      cd /evo
      exec bash /evo/scripts/sensors/cameras_run_collection.sh "$@"
    ' _ "${COLLECTION_ARGS[@]}"
fi
