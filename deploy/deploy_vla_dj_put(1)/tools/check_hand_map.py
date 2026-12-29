#!/usr/bin/env python3
"""Round-trip O6 SDK ↔ URDF radian mapping (no motion command unless --set)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))

from lib.hand_o6_radian import (  # noqa: E402
    O6_SPECS,
    radians_to_sdk100,
    sdk100_to_radians,
)
from lib.joint26_io import DualHands  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", choices=("left", "right"), default="left")
    ap.add_argument(
        "--set",
        nargs=6,
        type=float,
        metavar="RAD",
        help="optional: command these 6 radians then read back",
    )
    args = ap.parse_args()

    print("O6 specs (URDF rad, invert):")
    for s in O6_SPECS:
        print(f"  {s.name:18s} [{s.lower:.3f}, {s.upper:.3f}] invert={s.invert}")

    hands = DualHands(sides=(args.side,), enable_motion=bool(args.set))
    try:
        if args.side not in hands._hands:
            print(f"no O6 on {args.side}")
            return 1
        before = hands.radians(args.side)
        print("measured rad:", None if before is None else [round(float(x), 4) for x in before])
        if before is not None:
            q = radians_to_sdk100(before)
            print("→ sdk100:   ", [round(x, 1) for x in q])
            print("→ rad again:", [round(float(x), 4) for x in sdk100_to_radians(q)])
        if args.set:
            tgt = np.asarray(args.set, dtype=np.float32)
            print("command rad:", [round(float(x), 4) for x in tgt])
            print("command sdk:", [round(x, 1) for x in radians_to_sdk100(tgt)])
            hands.apply_radians(args.side, tgt)
            import time

            time.sleep(1.0)
            after = hands.radians(args.side)
            print("after rad:  ", None if after is None else [round(float(x), 4) for x in after])
    finally:
        hands.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
