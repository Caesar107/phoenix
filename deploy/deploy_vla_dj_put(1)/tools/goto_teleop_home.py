#!/usr/bin/env python3
"""Move arms to teleop home; hands untouched unless --reset-hands.

Arms: teleop_params.yaml → home_positions.left / .right (rad)
Hands: 默认不连接双手、不下发手势，保持复位前的手型。
       加 --reset-hands 才连接 O6 并发 ready（左 [255,0,101,101,101,111]；右 [255,0,121,121,121,121]）。

  conda activate zml_perception
  python tools/goto_teleop_home.py                      # dry print
  python tools/goto_teleop_home.py --go --yes           # 只复位臂
  python tools/goto_teleop_home.py --go --yes --reset-hands   # 臂 + 手回 ready
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))

from config import LEFT_IP, RIGHT_IP  # noqa: E402
from lib.estop import ESTOP  # noqa: E402

DEFAULT_TELEOP_PARAMS = (
    Path.home()
    / "wyf/luban_framework/src/teleop/linkerbot_evo_wbc_teleop/config/teleop_params.yaml"
)


def load_home_positions(path: Path) -> tuple[list[float], list[float]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    params = data["/**"]["ros__parameters"]
    home = params["home_positions"]
    left = [float(x) for x in home["left"]]
    right = [float(x) for x in home["right"]]
    if len(left) != 7 or len(right) != 7:
        raise RuntimeError(f"home_positions must be 7+7, got {len(left)}/{len(right)}")
    return left, right


def hand_sides_for(args) -> tuple[str, ...]:
    return ("left",) if args.left_only else ("left", "right")


def apply_ready_hands(hands, sides: tuple[str, ...]) -> None:
    """把已连接的手摆到 O6 ready，并读回确认。"""
    from lib.grip import describe_o6, radians_for_closure
    from lib.hand_o6_radian import radians_to_sdk100

    connected = [s for s in sides if s in hands._hands]
    for side in sides:
        if side not in hands._hands:
            print(f"[hand] WARN skip {side}: not found", flush=True)
            continue
        print(f"[hand] {side} → ready  {describe_o6(side)}", flush=True)
        hands.apply_radians(side, radians_for_closure(0.0, side=side))
    if not connected:
        return
    time.sleep(2.0)
    for side in connected:
        cur = hands.radians(side)
        if cur is None:
            print(f"[hand] {side} ready 后读角失败", flush=True)
            continue
        hw = [round(x * 2.55) for x in radians_to_sdk100(cur)]
        print(f"[hand] {side} after-ready hw255≈{hw}", flush=True)


def confirm_or_die(args, left7, right7) -> None:
    if not args.go:
        print("没有 --go：只打印目标。真跑：")
        print("  bash scripts/goto_teleop_home.sh --go --yes [--reset-hands]")
        raise SystemExit(0)
    print()
    print("没有硬件急停按钮。随时 Ctrl+C = 急停：停臂断电，手保持当前形。")
    print(f"  teleop: {args.teleop_params}")
    print(f"  L arm deg={[round(math.degrees(x), 1) for x in left7]}")
    if not args.left_only:
        print(f"  R arm deg={[round(math.degrees(x), 1) for x in right7]}")
    if args.reset_hands:
        print(f"  双手回 ready: {hand_sides_for(args)}（左 101,101,101,111 / 右 0,121,121,121,121）")
    else:
        print("  双手保持当前手型：不连接、不下发手势（要复位手加 --reset-hands）。")
    if args.yes:
        return
    try:
        ans = input("输入 yes 继续（Ctrl+C 取消）: ").strip().lower()
    except KeyboardInterrupt:
        print("\n已取消")
        raise SystemExit(130) from None
    if ans != "yes":
        raise SystemExit("已取消")


def main() -> int:
    ap = argparse.ArgumentParser(description="复位机械臂到 teleop home；默认不碰手，--reset-hands 才复位手")
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument(
        "--reset-hands",
        action="store_true",
        help="连接 O6 并把手摆回 ready（默认不碰手）",
    )
    ap.add_argument(
        "--no-hands",
        "--no-hand",
        action="store_true",
        help="不碰手（默认行为；与 --reset-hands 同时给则以 --no-hands 为准）",
    )
    ap.add_argument(
        "--left-only",
        action="store_true",
        help="只动左臂（--reset-hands 时也只复位左手）",
    )
    ap.add_argument("--speed", type=float, default=30.0)
    ap.add_argument("--hand-speed", type=float, default=100.0, help="--reset-hands 时 O6 速度 0-100")
    ap.add_argument("--hand-torque", type=float, default=80.0, help="--reset-hands 时 O6 力矩 0-100")
    ap.add_argument("--teleop-params", type=Path, default=DEFAULT_TELEOP_PARAMS)
    args = ap.parse_args()
    if args.no_hands:
        args.reset_hands = False

    if not args.teleop_params.is_file():
        raise SystemExit(f"missing teleop params: {args.teleop_params}")

    left7, right7 = load_home_positions(args.teleop_params)
    print(f"[plan] arms from {args.teleop_params}")
    print(f"  left  rad={left7}")
    if not args.left_only:
        print(f"  right rad={right7}")
    if args.reset_hands:
        print(f"[plan] 双手回 ready: {hand_sides_for(args)}")
    else:
        print("[plan] 双手保持当前手型：不连接、不下发手势。")

    confirm_or_die(args, left7, right7)
    ESTOP.install()

    from lib import arm_sdk as sdk
    from lib.joint26_io import DualArms, DualHands

    arms_obj = None
    hands = None
    try:
        sdk.stop_onboard_stack_if_running()
        sdk.release_rt_control_occupier()

        sides = ("left",) if args.left_only else ("left", "right")
        targets = {"left": left7, "right": right7}
        arms_obj = DualArms(sides=sides)
        for side, arm in arms_obj.arms.items():
            ESTOP.attach_arm(arm)
            sdk.force_leave_rt(arm, label=side)
            sdk.prepare_motion(arm, speed=args.speed)

        if args.reset_hands:
            hsides = hand_sides_for(args)
            hands = DualHands(
                sides=hsides,
                enable_motion=True,
                hand_speed=args.hand_speed,
                hand_torque=args.hand_torque,
            )
            ESTOP.attach_hand(hands)
            apply_ready_hands(hands, hsides)

        for side in sides:
            arm = arms_obj.arms[side]
            cur = [float(x) for x in sdk.get_joints(arm)[:7]]
            q = sdk.unwrap_joints_nearest(cur, list(targets[side]))
            print(
                f"[arm] {side} "
                f"{[round(math.degrees(x), 1) for x in cur]} → "
                f"{[round(math.degrees(x), 1) for x in q]}",
                flush=True,
            )
            sdk.move_abs_j(arm, q, speed=args.speed, timeout=40.0)

        for side in sides:
            arm = arms_obj.arms[side]
            cur = [round(math.degrees(x), 1) for x in sdk.get_joints(arm)[:7]]
            print(f"[ok] {side} arm deg={cur}", flush=True)
        return 130 if ESTOP.tripped else 0
    except KeyboardInterrupt:
        ESTOP.trip("Ctrl+C")
        return 130
    finally:
        ESTOP.attach_hand(None)
        if hands is not None:
            try:
                hands.close()
            except Exception as exc:
                print(f"[hand] close: {exc}", flush=True)
        if arms_obj is not None:
            for side, arm in list(arms_obj.arms.items()):
                if not ESTOP.tripped:
                    try:
                        sdk.disconnect(arm)
                    except Exception as exc:
                        print(f"[arm] disconnect {side}: {exc}", flush=True)
                else:
                    try:
                        ec: dict = {}
                        arm.disconnectFromRobot(ec)
                    except Exception:
                        pass
        ESTOP.attach_arm(None)


if __name__ == "__main__":
    raise SystemExit(main())
