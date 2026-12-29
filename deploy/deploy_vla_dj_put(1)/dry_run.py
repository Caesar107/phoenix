#!/usr/bin/env python3
"""Tea-snack16 dry-run: infer only — never moves.

  conda activate zml_perception
  python dry_run.py --dummy --steps 1
  python dry_run.py --live --task tea --steps 3

Points at SSH-tunneled serve_policy on 127.0.0.1:8001 (rokae-tea-snack16-v1).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))
sys.path.insert(0, str(ROOT / "joint26"))

from config import POLICY_HOST, POLICY_PORT, apply_site_env  # noqa: E402
from joint26.client import Client, fixture_observation  # noqa: E402
from lib.infer_contract import (  # noqa: E402
    ACTION_DIM,
    ACTION_HORIZON,
    GROUPS,
    JOINT_NAMES,
    PROMPT,
    PROTOCOL,
    make_obs,
    resolve_prompt,
)

OUT = ROOT / "artifacts"
DEFAULT_FIXTURE = ROOT / "assets" / "joint26_real_observation.npz"


def _as_2d(actions) -> np.ndarray:
    a = np.asarray(actions, dtype=np.float32)
    if a.ndim == 3:
        a = a[0]
    return a


def _print_chunk(actions: np.ndarray, tag: str) -> None:
    a = _as_2d(actions)
    print(f"[{tag}] actions {a.shape} (expect {(ACTION_HORIZON, ACTION_DIM)})")
    if a.ndim != 2 or a.shape[1] != ACTION_DIM:
        print(a)
        return
    t0 = a[0]
    la, lh, ra, rh = GROUPS["left_arm"], GROUPS["left_hand"], GROUPS["right_arm"], GROUPS["right_hand"]
    print(
        f"[{tag}] t=0 Ldeg="
        + str([round(math.degrees(x), 1) for x in t0[la[0] : la[1]]])
        + f"  Lclos={float(t0[lh[0]]):.3f}"
        + "  Rdeg="
        + str([round(math.degrees(x), 1) for x in t0[ra[0] : ra[1]]])
        + f"  Rclos={float(t0[rh[0]]):.3f}",
        flush=True,
    )


def _save_preview(obs: dict, actions: np.ndarray, step: int, extra: dict | None = None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tiles = []
    for key, name in (
        ("observation/image", "waist"),
        ("observation/wrist_image_left", "left_wrist"),
        ("observation/wrist_image_right", "right_wrist"),
    ):
        rgb = np.asarray(obs[key])
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        vis = cv2.resize(bgr, (320, 240))
        cv2.putText(vis, name, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        tiles.append(vis)
        cv2.imwrite(str(OUT / f"step{step:02d}_{name}.png"), bgr)
    cv2.imwrite(str(OUT / f"step{step:02d}_montage.png"), np.hstack(tiles))
    a = _as_2d(actions)
    np.save(OUT / f"step{step:02d}_actions.npy", a)
    t0 = a[0] if a.ndim == 2 and a.size else None
    payload = {
        "prompt": obs.get("prompt"),
        "joint_names": list(obs.get("joint_names") or JOINT_NAMES),
        "state": np.asarray(obs["observation/state"]).tolist(),
        "action_t0": [] if t0 is None else t0.tolist(),
        "action_shape": list(a.shape),
    }
    if extra:
        payload.update(extra)
    (OUT / f"step{step:02d}_state.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    )


def _run_steps(client: Client, make_obs_fn, steps: int) -> None:
    dts = []
    for i in range(steps):
        obs = make_obs_fn()
        t0 = time.time()
        out = client.infer(obs)
        dt = time.time() - t0
        dts.append(dt)
        actions = _as_2d(out["actions"])
        _print_chunk(actions, f"step {i} {dt * 1000:.0f}ms")
        _save_preview(
            obs,
            actions,
            i,
            extra={
                "client_roundtrip_ms": out.get("client_roundtrip_ms"),
                "server_timing": out.get("server_timing"),
                "checkpoint": client.metadata.get("checkpoint"),
            },
        )
        assert actions.shape == (ACTION_HORIZON, ACTION_DIM), actions.shape
    if dts:
        ms = [x * 1000 for x in dts]
        print(
            f"[latency] n={len(ms)}  first={ms[0]:.0f}ms  "
            f"mean={sum(ms) / len(ms):.0f}ms  min={min(ms):.0f}ms  max={max(ms):.0f}ms"
        )
    print(f"[ok] previews in {OUT}")


def main() -> None:
    ap = argparse.ArgumentParser(description="VLA dry-run tea-snack16: infer only, never move")
    ap.add_argument("--host", default=POLICY_HOST)
    ap.add_argument("--port", type=int, default=POLICY_PORT)
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--task", default="tea", help="tea|snack → fixed server prompt")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--dummy",
        action="store_true",
        help="solid-color images + zero state16 (sanity / latency)",
    )
    mode.add_argument(
        "--fixture",
        action="store_true",
        help="replay assets/joint26_real_observation.npz (must be 16-D)",
    )
    mode.add_argument(
        "--live",
        action="store_true",
        help="ROS2 waist+left+right cameras and /joint_states",
    )
    ap.add_argument("--fixture-path", type=Path, default=DEFAULT_FIXTURE)
    ap.add_argument("--site", type=Path, default=ROOT / "joint26" / "site.json")
    ap.add_argument("--ros-domain-id", type=int, default=None)
    args = ap.parse_args()
    if not (args.dummy or args.fixture or args.live):
        args.dummy = True
    args.task = resolve_prompt(args.task)

    apply_site_env()
    print("没有硬件急停按钮。本脚本不运动；Ctrl+C 只停推理。")
    print(f"protocol={PROTOCOL}  dim={ACTION_DIM}  horizon={ACTION_HORIZON}")
    print(f"prompt={args.task!r}")
    print(f"connect ws://{args.host}:{args.port}")

    provider = None
    client = None
    try:
        if args.live:
            from joint26.live_ros import LiveObservations

            provider = LiveObservations(args.site, args.ros_domain_id)
        client = Client(args.host, args.port)
        meta = client.metadata
        print("CHECKPOINT", meta.get("checkpoint"), flush=True)
        print("server protocol:", meta.get("protocol"), "action_shape:", meta.get("action_shape"))

        if args.live:
            assert provider is not None
            _run_steps(client, lambda: provider.snapshot(args.task), args.steps)
        elif args.fixture:
            if not args.fixture_path.is_file():
                raise SystemExit(f"fixture missing: {args.fixture_path}")
            _run_steps(
                client,
                lambda: fixture_observation(args.fixture_path, args.task),
                args.steps,
            )
        else:
            print("[dummy] solid RGB images + zero state16 (server rejects all-black)")
            img = np.zeros((240, 320, 3), dtype=np.uint8)
            img[:] = (40, 90, 140)
            state = np.zeros((ACTION_DIM,), dtype=np.float32)

            def _dummy():
                return make_obs(img, img.copy(), img.copy(), state, prompt=args.task)

            _run_steps(client, _dummy, args.steps)
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass
        if provider is not None:
            try:
                provider.close()
            except Exception:
                pass


if __name__ == "__main__":
    main()
