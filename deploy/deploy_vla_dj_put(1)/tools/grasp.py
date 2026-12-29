#!/usr/bin/env python3
"""左手 O6 手动抓取测试：预备抓 ↔ 三指捏合。启动时右手发准备抓。

  conda activate zml_perception
  python tools/grasp.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))

from lib.estop import ESTOP  # noqa: E402
from lib.grip import describe_o6, primitive_name  # noqa: E402


def _wait_enter(prompt: str) -> bool:
    try:
        ans = input(prompt).strip().lower()
    except EOFError:
        return False
    return ans not in ("q", "quit", "exit")


def main() -> int:
    from lib.robot_state import ReadOnlyHands

    print()
    print("手动抓取测试：左手 Enter 切换 预备抓 ↔ 三指捏合。右手启动时发准备抓。Ctrl+C = 急停。")
    print(f"  {describe_o6('left')}")
    print(f"  {describe_o6('right')}")

    ESTOP.install()
    print("[急停] Ctrl+C 立刻手停在当前手形", flush=True)

    hands = ReadOnlyHands(
        sides=("left", "right"),
        enable_motion=True,
        hand_speed=80.0,
        hand_torque=80.0,
    )
    if "left" not in hands._hands:
        raise RuntimeError("左手 O6 没读到，检查 can0")
    ESTOP.attach_hand(hands)

    try:
        grip = 0
        hands.apply_grip("left", grip)
        if "right" in hands._hands:
            hands.apply_grip("right", 0)
            print("[hand] right 已到准备抓 (grip=0)", flush=True)
        else:
            print("[hand] 右手 O6 没读到，跳过准备抓", flush=True)
        time.sleep(0.6)
        print(f"[hand] 起手 → {primitive_name(grip)} (grip={grip})", flush=True)

        while not ESTOP.tripped:
            nxt = 1 - grip
            action = "捏合" if nxt == 1 else "松开"
            if not _wait_enter(
                f"\n当前 grip={grip}({primitive_name(grip)})；回车{action}到 {nxt}({primitive_name(nxt)})，q 退出: "
            ):
                print("退出")
                break
            if ESTOP.tripped:
                break
            hands.apply_grip("left", nxt)
            time.sleep(0.6)
            grip = nxt
            print(f"[hand] 已到 {primitive_name(grip)} (grip={grip})", flush=True)
        return 130 if ESTOP.tripped else 0
    except KeyboardInterrupt:
        ESTOP.trip("Ctrl+C")
        return 130
    finally:
        ESTOP.attach_hand(None)
        try:
            hands.close()
        except Exception as exc:
            print(f"[hand] close: {exc}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
