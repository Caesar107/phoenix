#!/usr/bin/env python3
"""左手 O6：初始手形 → 抓取手形，看能否抓稳。每步按 Enter 才切换。

初始 hw255: [255, 0, 91, 91, 91, 91]  # 弯曲开、侧摆 0
抓取 hw255: [254, 125, 0, 0, 0, 0]     # close，拇指侧摆约一半

  conda activate zml_perception
  cd ~/zml/deploy_vla_dj_put
  python test/test_o6_grasp_hold.py --go --yes
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))

from lib.hand_o6_radian import (  # noqa: E402
    JOINT_SUFFIXES,
    radians_to_sdk100,
    sdk255_to_radians,
)
from lib.joint26_io import DualHands  # noqa: E402

INIT_HW255 = np.asarray([255.0, 0.0, 91.0, 91.0, 91.0, 91.0], dtype=np.float32)
GRASP_HW255 = np.asarray([254.0, 125.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)


def _fmt(v) -> str:
    return "[" + ", ".join(f"{float(x):.3f}" for x in v) + "]"


def _wait_enter(prompt: str) -> None:
    try:
        input(prompt)
    except EOFError:
        print("(EOF) continue")


def _read(hands: DualHands, side: str):
    rad = hands.radians(side)
    if rad is None:
        return None, None
    return rad, radians_to_sdk100(rad)


def _sample_hold(hands: DualHands, side: str, seconds: float, hz: float = 10.0) -> dict:
    n = max(1, int(seconds * hz))
    rows = []
    dt = 1.0 / hz
    for _ in range(n):
        rad = hands.radians(side)
        if rad is not None:
            rows.append(np.asarray(rad, dtype=np.float64))
        time.sleep(dt)
    if not rows:
        return {"ok": False, "reason": "no feedback"}
    arr = np.stack(rows, axis=0)
    return {
        "ok": True,
        "n": int(arr.shape[0]),
        "mean": arr.mean(axis=0).tolist(),
        "std": arr.std(axis=0).tolist(),
        "max_abs_delta": (arr.max(axis=0) - arr.min(axis=0)).tolist(),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="O6 init→grasp hold test (Enter to step)")
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--side", choices=("left", "right"), default="left")
    ap.add_argument("--cycles", type=int, default=1)
    ap.add_argument("--settle", type=float, default=1.2)
    ap.add_argument("--hold", type=float, default=4.0)
    ap.add_argument("--hand-speed", type=float, default=80.0)
    ap.add_argument("--hand-torque", type=float, default=100.0)
    args = ap.parse_args()

    init_rad = sdk255_to_radians(INIT_HW255)
    grasp_rad = sdk255_to_radians(GRASP_HW255)

    print("joints:", list(JOINT_SUFFIXES))
    print(f"INIT  hw255={INIT_HW255.tolist()}  rad={_fmt(init_rad)}")
    print(f"GRASP hw255={GRASP_HW255.tolist()}  rad={_fmt(grasp_rad)}")
    print(f"side={args.side}  cycles={args.cycles}  hold={args.hold}s")
    print("每一步都要按 Enter 才会动。")

    if not args.go:
        print("没有 --go：不运动。真测：")
        print("  python test/test_o6_grasp_hold.py --go --yes")
        return 0
    if not args.yes:
        try:
            ans = input("输入 yes 继续（Ctrl+C 取消）: ").strip().lower()
        except KeyboardInterrupt:
            print("\n已取消")
            return 130
        if ans != "yes":
            return 1

    hands = DualHands(
        sides=(args.side,),
        enable_motion=True,
        hand_speed=args.hand_speed,
        hand_torque=args.hand_torque,
    )
    try:
        if args.side not in hands._hands:
            print(f"ERROR: {args.side} O6 not found (CAN?)")
            return 1

        for c in range(args.cycles):
            print(f"\n===== cycle {c + 1}/{args.cycles} =====")
            before, before_sdk = _read(hands, args.side)
            print(f"before rad={None if before is None else _fmt(before)}  sdk100={before_sdk}")

            _wait_enter("按 Enter → 到 INIT… ")
            print("→ INIT")
            hands.apply_radians(args.side, init_rad)
            time.sleep(args.settle)
            mid, mid_sdk = _read(hands, args.side)
            print(f"init   rad={None if mid is None else _fmt(mid)}  sdk100={mid_sdk}")

            _wait_enter("放好物体后按 Enter → GRASP… ")
            print("→ GRASP/close")
            hands.apply_radians(args.side, grasp_rad)
            time.sleep(args.settle)
            after, after_sdk = _read(hands, args.side)
            print(f"grasp  rad={None if after is None else _fmt(after)}  sdk100={after_sdk}")

            _wait_enter(f"按 Enter → HOLD 采样 {args.hold}s… ")
            print(f"→ HOLD sample {args.hold}s @10Hz")
            stats = _sample_hold(hands, args.side, args.hold)
            if not stats.get("ok"):
                print("hold failed:", stats)
            else:
                print(f"  n={stats['n']}")
                print(f"  mean rad={_fmt(stats['mean'])}")
                print(f"  std  rad={_fmt(stats['std'])}")
                print(f"  peak-peak rad={_fmt(stats['max_abs_delta'])}")
                unstable = [
                    JOINT_SUFFIXES[i]
                    for i, d in enumerate(stats["max_abs_delta"])
                    if float(d) > 0.08
                ]
                if unstable:
                    print(f"  RESULT: UNSTABLE (pp>0.08) on {unstable}")
                else:
                    print("  RESULT: STABLE-ish (all joints peak-peak ≤ 0.08 rad)")

            if c + 1 < args.cycles:
                _wait_enter("按 Enter → 回 INIT… ")
                print("→ back to INIT")
                hands.apply_radians(args.side, init_rad)
                time.sleep(args.settle)

        print("\n[ok] done")
        return 0
    except KeyboardInterrupt:
        print("\nCtrl+C")
        return 130
    finally:
        hands.close()


if __name__ == "__main__":
    raise SystemExit(main())
