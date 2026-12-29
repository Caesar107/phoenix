#!/usr/bin/env python3
"""只读左臂当前关节，打印 deg 和 rad。

  conda activate zml_perception
  python tools/read_pose.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import LEFT_IP  # noqa: E402


def main() -> int:
    from rokae.xCoreSDK_python import Cobot_7

    arm = Cobot_7(LEFT_IP)
    ec: dict = {}
    try:
        j = list(arm.jointPos(ec))[:7]
    finally:
        try:
            arm.disconnectFromRobot(ec)
        except Exception:
            pass

    deg = [math.degrees(x) for x in j]
    print(f"left arm {LEFT_IP}")
    print(f"  rad = [{', '.join(f'{v:+.8f}' for v in j)}]")
    print(f"  deg = [{', '.join(f'{v:+7.2f}' for v in deg)}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
