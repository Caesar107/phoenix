#!/usr/bin/env python3
"""MoveAbsJ 到 assets/init_q.txt 的机械臂初始关节，双手保持当前手型。

不连接双手，不下发手势；init_q 中的两个 grip 通道不会执行。

  conda activate zml_perception
  python tools/goto_init.py --go
  python tools/goto_init.py --go --right
"""

from __future__ import annotations

import argparse
import ast
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))

from config import INIT_Q_PATH, LEFT_IP, RIGHT_IP  # noqa: E402
from lib.estop import ESTOP  # noqa: E402


def load_init_q(path: Path = INIT_Q_PATH) -> list[float]:
    text = path.read_text(encoding="utf-8")
    m = re.search(r"init_q\s*=\s*(\[[\s\S]*?\])", text)
    if not m:
        raise RuntimeError(f"在 {path} 里找不到 init_q = [...]")
    q = ast.literal_eval(m.group(1))
    if len(q) != 16:
        raise RuntimeError(f"init_q 长度 {len(q)}，期望 16")
    return [float(x) for x in q]


def confirm_or_die(args: argparse.Namespace, q: list[float]) -> None:
    print(f"[plan] 来源 {args.init}")
    print(f"  左臂 {LEFT_IP}  deg={[round(math.degrees(x), 1) for x in q[:7]]}")
    if args.right:
        print(f"  右臂 {RIGHT_IP}  deg={[round(math.degrees(x), 1) for x in q[8:15]]}")
    else:
        print("  右臂跳过（加 --right 才动右臂）")
    print("  双手保持当前手型：不连接、不下发手势，忽略 init_q 的 grip 通道。")
    if not args.go:
        print("没有 --go：不运动。真跑：")
        print("  python tools/goto_init.py --go")
        raise SystemExit(0)
    print()
    print("没有硬件急停按钮。随时 Ctrl+C = 急停：立刻停臂并断电，手停在当前手形。")
    if args.yes:
        return
    try:
        ans = input("输入 yes 继续（Ctrl+C 取消）: ").strip().lower()
    except KeyboardInterrupt:
        print("\n已取消")
        raise SystemExit(130) from None
    if ans != "yes":
        raise SystemExit("已取消")


def connect_arm(sdk, ip: str, label: str, speed: float):
    from rokae.xCoreSDK_python import Cobot_7, PowerState

    print(f"[{label}] 连接 {ip}")
    arm = Cobot_7(ip)
    ec: dict = {}
    if arm.powerState(ec) == PowerState.estop:
        raise RuntimeError(f"{label} 已在急停态，请先在示教器恢复")
    ESTOP.attach_arm(arm)
    sdk.prepare_motion(arm, speed=speed)
    return arm


def move_arm(sdk, arm, target7: list[float], speed: float, label: str) -> None:
    cur = [float(x) for x in sdk.get_joints(arm)[:7]]
    try:
        _enabled, limits = sdk.get_soft_limits(arm)
        q = sdk.unwrap_joints_nearest(cur, list(target7), limits)
    except Exception as exc:
        print(f"  [{label}] 软限位读取失败: {exc}")
        q = sdk.unwrap_joints_nearest(cur, list(target7))
    print(
        f"[{label}] now_deg={[round(math.degrees(x), 1) for x in cur]} → "
        f"{[round(math.degrees(x), 1) for x in q]}  speed={speed}",
        flush=True,
    )
    sdk.move_abs_j(arm, q, speed=speed)


def disconnect_arm(sdk, arm, label: str) -> None:
    if arm is None:
        return
    if ESTOP.tripped:
        try:
            ec: dict = {}
            arm.disconnectFromRobot(ec)
        except Exception:
            pass
        print(f"[{label}] 急停后已断开", flush=True)
        return
    try:
        sdk.disconnect(arm)
    except Exception as exc:
        print(f"[{label}] disconnect: {exc}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="只复位机械臂到 assets/init_q.txt，双手保持当前手型")
    ap.add_argument("--go", action="store_true", help="真正运动")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--right", action="store_true", help="同时把右臂也送到初始角")
    ap.add_argument("--no-hand", "--no-hands", action="store_true", help="兼容旧命令；复位固定不操作双手")
    ap.add_argument("--speed", type=float, default=30.0, help="MoveAbsJ 速度档，15≈100mm/s")
    ap.add_argument("--init", type=Path, default=INIT_Q_PATH)
    args = ap.parse_args()

    q = load_init_q(args.init)
    confirm_or_die(args, q)
    ESTOP.install()
    print("[急停] Ctrl+C 立刻 arm.stop() 并断电", flush=True)

    from lib import arm_sdk as sdk

    left = None
    right = None
    try:
        sdk.stop_onboard_stack_if_running()
        sdk.release_rt_control_occupier()
        left = connect_arm(sdk, LEFT_IP, "左臂", args.speed)
        if args.right:
            right = connect_arm(sdk, RIGHT_IP, "右臂", args.speed)

        move_arm(sdk, left, q[:7], args.speed, "左臂")
        if right is not None:
            move_arm(sdk, right, q[8:15], args.speed, "右臂")

        cur_l = [round(math.degrees(x), 1) for x in sdk.get_joints(left)[:7]]
        print(f"[ok] 左臂到位 deg={cur_l}", flush=True)
        if right is not None:
            cur_r = [round(math.degrees(x), 1) for x in sdk.get_joints(right)[:7]]
            print(f"[ok] 右臂到位 deg={cur_r}", flush=True)
        return 130 if ESTOP.tripped else 0
    except KeyboardInterrupt:
        ESTOP.trip("Ctrl+C")
        return 130
    finally:
        ESTOP.attach_hand(None)
        disconnect_arm(sdk, left, "左臂")
        disconnect_arm(sdk, right, "右臂")
        ESTOP.attach_arm(None)


if __name__ == "__main__":
    raise SystemExit(main())
