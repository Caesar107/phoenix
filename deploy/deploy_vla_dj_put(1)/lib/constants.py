"""arm_sdk 依赖的常量（从 zml/new/lib/constants.py 抽最小集，ARM_IP 跟 config）。"""

from __future__ import annotations

import os

from config import LEFT_IP

ARM_SIDE = "L"
ARM_IP = LEFT_IP
FAST_MOVE_SPEED = float(os.environ.get("FAST_MOVE_SPEED", "80"))
DEFAULT_MOVE_SPEED = FAST_MOVE_SPEED
SOFT_LIMIT_MARGIN_RAD = 0.0174533  # ~1°
