#!/usr/bin/env python3
"""Open-loop Phoenix tea policy against recorded episodes, and time the server.

Reads the training package (already 256x256, no rot180). Does not move the robot.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))
sys.path.insert(0, str(ROOT / "joint26"))

from client import Client  # noqa: E402
from contract import PROMPT, PROTOCOL  # noqa: E402

ARM = np.array([0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14], dtype=np.int64)
GRIP = np.array([7, 15], dtype=np.int64)


def state16(q: np.ndarray, grip: np.ndarray) -> np.ndarray:
    out = np.zeros((q.shape[0], 16), dtype=np.float32)
    out[:, 0:7] = q[:, 0:7]
    out[:, 7] = grip[:, 0]
    out[:, 8:15] = q[:, 7:14]
    out[:, 15] = grip[:, 1]
    return out


def read_frame(cap: cv2.VideoCapture, index: int) -> np.ndarray:
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, bgr = cap.read()
    if not ok:
        raise RuntimeError(f"failed to read frame {index}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--data", default="/mnt/oss/zml/datasets/tea_bimanual_joint96")
    ap.add_argument("--episodes", type=int, nargs="+", default=[0, 10])
    ap.add_argument("--times", type=float, nargs="+", default=[2, 8, 15, 25], help="seconds into the episode")
    args = ap.parse_args()

    root = Path(args.data)
    client = Client(args.host, args.port)
    print(
        f"server step={client.metadata.get('checkpoint_step')} "
        f"sample_steps={client.metadata.get('sample_steps')} "
        f"rtc={client.metadata.get('rtc')} speed={client.metadata.get('speed')}",
        flush=True,
    )
    rows = []
    try:
        warm = {
            "protocol": PROTOCOL,
            "observation/image": np.zeros((256, 256, 3), np.uint8),
            "observation/wrist_image_left": np.zeros((256, 256, 3), np.uint8),
            "observation/wrist_image_right": np.zeros((256, 256, 3), np.uint8),
            "observation/state": np.zeros((16,), np.float32),
            "prompt": PROMPT,
        }
        warm_ms = client.infer(warm)["client_roundtrip_ms"]
        print(f"warmup {warm_ms:.0f} ms (not in the mean)", flush=True)

        for ep in args.episodes:
            tag = f"episode_{ep:06d}"
            with np.load(root / "data" / f"{tag}.npz") as blob:
                states = state16(blob["q"], blob["grip"])
            tmp = Path(tempfile.mkdtemp(prefix=f"tea_ol_{ep}_"))
            caps = {}
            try:
                for view, key in (("waist", "observation/image"), ("left", "observation/wrist_image_left"), ("right", "observation/wrist_image_right")):
                    src = root / "videos" / f"{tag}_{view}.mp4"
                    dst = tmp / src.name
                    shutil.copyfile(src, dst)
                    cap = cv2.VideoCapture(str(dst))
                    if not cap.isOpened():
                        raise RuntimeError(f"cannot open {dst}")
                    caps[key] = cap
                fps = caps["observation/image"].get(cv2.CAP_PROP_FPS) or 30.0
                for sec in args.times:
                    t = int(round(sec * fps))
                    if t + 32 >= len(states):
                        print(f"{tag} t={sec}s skipped, episode too short", flush=True)
                        continue
                    obs = {
                        "protocol": PROTOCOL,
                        "observation/state": states[t],
                        "prompt": PROMPT,
                    }
                    for key, cap in caps.items():
                        obs[key] = read_frame(cap, t)
                    result = client.infer(obs)
                    pred = np.asarray(result["actions"], dtype=np.float32)
                    gt = states[t + 1 : t + 1 + pred.shape[0]]
                    arm = np.abs(pred[:, ARM] - gt[:, ARM])
                    grip_ok = (pred[:, GRIP] > 0.5) == (gt[:, GRIP] > 0.5)
                    row = {
                        "ep": ep,
                        "t": t,
                        "ms": result["client_roundtrip_ms"],
                        "arm8": float(arm[:8].mean()),
                        "arm16": float(arm[:16].mean()),
                        "grip8": float(grip_ok[:8].mean()),
                    }
                    rows.append(row)
                    print(
                        f"{tag} t={t:4d}  {row['ms']:7.0f} ms  "
                        f"armMAE@8={row['arm8']:.4f} rad  armMAE@16={row['arm16']:.4f} rad  "
                        f"grip@8={row['grip8']:.2f}",
                        flush=True,
                    )
            finally:
                for cap in caps.values():
                    cap.release()
                shutil.rmtree(tmp, ignore_errors=True)
    finally:
        client.close()

    if not rows:
        print("no open-loop rows")
        return 1
    ms = np.array([r["ms"] for r in rows])
    print(
        f"latency n={len(ms)}  mean={ms.mean():.0f} ms  min={ms.min():.0f} ms  max={ms.max():.0f} ms",
        flush=True,
    )
    print(
        f"arm MAE @8 steps {np.mean([r['arm8'] for r in rows]):.4f} rad   "
        f"@16 steps {np.mean([r['arm16'] for r in rows]):.4f} rad   "
        f"grip match @8 {np.mean([r['grip8'] for r in rows]):.2f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
