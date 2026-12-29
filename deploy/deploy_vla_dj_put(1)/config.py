"""站点可改项。路径一律相对本包 ROOT；换机器只改这里。"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent

# --- 云端推理（SSH 隧道后的本地口）---
POLICY_HOST = "127.0.0.1"
POLICY_PORT = 8000

# --- 机器人（与本机 luban LEFT/RIGHT_ARM_REMOTE_IP 一致）---
LEFT_IP = "192.168.2.160"
RIGHT_IP = "192.168.2.161"  # 默认不用；goto_init --right 才碰

# --- ROS / 相机（本机相机走 zenoh，router 在 localhost:7447）---
# 当前采集相机栈未显式设置 domain，实际发布在 ROS domain 0。
# 与发布端不一致时会收不到图和 /joint_states。
ROS_DOMAIN_ID = "0"
RMW_IMPLEMENTATION = "rmw_zenoh_cpp"
ROS_AUTOMATIC_DISCOVERY_RANGE = "LOCALHOST"
ZENOH_SESSION_CONFIG = (
    Path.home() / "wyf/luban_framework/config/profiles/common/zenoh/session_config.json5"
)

# --- 包内资源（相对路径）---
VENDOR_DIR = ROOT / "vendor"
ASSETS_DIR = ROOT / "assets"
SCRIPTS_DIR = ROOT / "scripts"
LIB_DIR = ROOT / "lib"
NORM_STATS_JSON = ASSETS_DIR / "norm_stats.json"
INIT_Q_PATH = ASSETS_DIR / "init_q.txt"
SETUP_CAN_SH = SCRIPTS_DIR / "setup_can.sh"

# 相机启动脚本（本站依赖系统里的 Orbbec/ROS 栈，见 README）
# 可设环境变量 START_CAMERAS_EXTERNAL 指向现场脚本。
START_CAMERAS_SH = SCRIPTS_DIR / "start_cameras.sh"


def apply_site_env(*, force: bool = True) -> None:
    """把本站 ROS/zenoh 写进进程环境。

    默认 force=True：覆盖 shell 里残留的错误 ROS domain / RMW 等，
    否则 setdefault 会被旧环境盖住，run.py 会一直 [cam] waiting。
    设 VLA_KEEP_ROS_ENV=1 时改为不覆盖（仅补缺）。
    """
    import os

    if os.environ.get("VLA_KEEP_ROS_ENV", "").strip() in ("1", "true", "yes"):
        force = False

    def _set(key: str, value: str) -> None:
        if force or key not in os.environ:
            os.environ[key] = value

    _set("ROS_DOMAIN_ID", ROS_DOMAIN_ID)
    _set("RMW_IMPLEMENTATION", RMW_IMPLEMENTATION)
    _set("ROS_AUTOMATIC_DISCOVERY_RANGE", ROS_AUTOMATIC_DISCOVERY_RANGE)
    if ZENOH_SESSION_CONFIG.is_file():
        _set("ZENOH_SESSION_CONFIG_URI", str(ZENOH_SESSION_CONFIG))
