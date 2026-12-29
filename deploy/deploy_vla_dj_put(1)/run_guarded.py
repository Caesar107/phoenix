#!/usr/bin/env python3
"""带三道护栏的闭环推理（不改动 run.py）。

护栏：
  A 关节硬限位：按训练标签 min/max±1° 对 14 个臂关节逐点 clip
  B 单 chunk 位移限幅：max|action-state| 超过 --max-chunk-deg 时按比例缩放
  C 持续越界停机：连续 --max-ood-chunks 个 chunk 触发 A 或 B，或读回 state 出界 → 停机

用法同 run.py，另加：
  python run_guarded.py --go --yes --task tea --exec 8 --arm-speed 50
  python run_guarded.py --go --yes --infer-only        # 只推理不运动，验证护栏
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))
sys.path.insert(0, str(ROOT / "joint26"))

from config import LEFT_IP, POLICY_HOST, POLICY_PORT, RIGHT_IP, apply_site_env  # noqa: E402
from joint26.client import Client  # noqa: E402
from lib.estop import ESTOP  # noqa: E402
from lib.infer_contract import ACTION_DIM, ACTION_HORIZON, GROUPS, PROMPT, make_obs, resolve_prompt  # noqa: E402
from lib.grip import GripHoldLock, HOLD_AFTER_CLOSE_CHUNKS, describe_o6, radians_for_closure  # noqa: E402
from lib.joint26_io import (  # noqa: E402
    DualArms, DualHands, apply_action16, describe_state16, read_state16,
)

ARM_GROUPS = (GROUPS["left_arm"], GROUPS["right_arm"])
LATENCY_DIR = ROOT / "_logs" / "latency"
DEFAULT_LIMITS = ROOT / "assets" / "joint_limits.json"
DEFAULT_MAX_CHUNK_DEG = 20.0
DEFAULT_MAX_OOD_CHUNKS = 5


def load_limits(path: Path):
    data = json.loads(path.read_text())
    joints = data["joints"]
    order = [f"l_joint_{i}" for i in range(1, 8)] + [f"r_joint_{i}" for i in range(1, 8)]
    lower = np.array([joints[n]["lower"] for n in order], dtype=np.float64)
    upper = np.array([joints[n]["upper"] for n in order], dtype=np.float64)
    if np.any(lower >= upper):
        raise ValueError("joint limits: lower >= upper")
    return data, order, lower, upper


def arm_index():
    idx = []
    for lo, hi in ARM_GROUPS:
        idx.extend(range(lo, hi))
    return np.array(idx)


def clip_arms(actions: np.ndarray, lower: np.ndarray, upper: np.ndarray):
    """护栏 A：逐点 clip 14 个臂关节。返回 (clipped, 越界明细)。"""
    idx = arm_index()
    raw = actions[:, idx]
    clipped = np.clip(raw, lower, upper)
    delta = np.abs(raw - clipped)
    mask = delta > 1e-9
    info = {
        "n_points": int(np.any(mask, axis=1).sum()),
        "n_dims": int(mask.sum()),
        "max_deg": float(np.degrees(delta.max())) if mask.any() else 0.0,
        "worst_joint": None,
    }
    if mask.any():
        j = int(np.unravel_index(np.argmax(delta), delta.shape)[1])
        info["worst_joint"] = ["l", "r"][j // 7] + f"_joint_{j % 7 + 1}"
    out = actions.copy()
    out[:, idx] = clipped
    return out, info


def cap_chunk(actions: np.ndarray, state: np.ndarray, n: int, max_deg: float):
    """护栏 B：把前 n 点的臂位移相对 state 等比缩放到 max_deg 以内。"""
    idx = arm_index()
    seg = actions[:n, idx]
    d = np.abs(seg - state[idx][None, :])
    dmax = float(np.degrees(d.max()))
    if dmax <= max_deg or dmax <= 0.0:
        return actions, 1.0, dmax
    scale = max_deg / dmax
    out = actions.copy()
    out[:n, idx] = state[idx][None, :] + (seg - state[idx][None, :]) * scale
    return out, scale, dmax


def state_out_of_bounds(state: np.ndarray, lower: np.ndarray, upper: np.ndarray):
    idx = arm_index()
    s = state[idx]
    bad = (s < lower) | (s > upper)
    if not bad.any():
        return None
    j = int(np.argmax(np.abs(s - np.clip(s, lower, upper))))
    return ["l", "r"][j // 7] + f"_joint_{j % 7 + 1}", float(np.degrees(s[j]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default=POLICY_HOST)
    ap.add_argument("--port", type=int, default=POLICY_PORT)
    ap.add_argument("--go", action="store_true", help="really move")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--task", default="tea")
    ap.add_argument("--exec", type=int, default=8)
    ap.add_argument("--arm-speed", type=float, default=50.0)
    ap.add_argument("--hand-speed", type=float, default=80.0)
    ap.add_argument("--hand-torque", type=float, default=80.0)
    ap.add_argument("--seconds", type=float, default=0.0)
    ap.add_argument("--max-first-step-deg", type=float, default=25.0)
    ap.add_argument("--no-hands", action="store_true")
    ap.add_argument("--left-only", action="store_true")
    ap.add_argument("--infer-only", action="store_true")
    ap.add_argument("--limits", type=Path, default=DEFAULT_LIMITS)
    ap.add_argument("--max-chunk-deg", type=float, default=DEFAULT_MAX_CHUNK_DEG)
    ap.add_argument("--max-ood-chunks", type=int, default=DEFAULT_MAX_OOD_CHUNKS)
    args = ap.parse_args()

    apply_site_env()
    args.exec = max(1, min(int(args.exec), ACTION_HORIZON))
    args.task = resolve_prompt(args.task)
    move = bool(args.go) and not args.infer_only

    lim_data, order, lower, upper = load_limits(args.limits)
    print(f"[guard] limits: {args.limits} ({len(order)} joints, rule={lim_data.get('rule','')})", flush=True)
    print(f"[guard] max_chunk_deg={args.max_chunk_deg} max_ood_chunks={args.max_ood_chunks}", flush=True)
    if not args.go:
        print("没有 --go：只推理、不运动。", flush=True)
    elif args.infer_only:
        print("--infer-only：连接硬件但不执行动作。", flush=True)
    if not args.yes and args.go:
        if input("输入 yes 继续: ").strip().lower() != "yes":
            return 2

    ESTOP.install()
    from lib import arm_sdk as sdk
    from lib.cameras import OrbbecVLACameras

    client = Client(args.host, args.port)
    print("CHECKPOINT", client.metadata.get("checkpoint"), flush=True)
    print(f"contract {client.metadata.get('protocol')} horizon={client.metadata.get('action_horizon')}", flush=True)

    cams = arms = hands = None
    lat_f = lat_w = None
    stats = {"chunks": 0, "clip_chunks": 0, "cap_chunks": 0, "stop": None}
    try:
        cams = OrbbecVLACameras(head_rot180=False, use_wrist=True)
        print("[cam] waiting head+left+right", flush=True)
        cams.wait(("head", "left", "right"), timeout=30.0)
        print("[cam]", cams.status(), flush=True)

        if move:
            sdk.stop_onboard_stack_if_running()
            sdk.release_rt_control_occupier()

        arm_sides = ("left", "right")
        arms = DualArms(sides=arm_sides)
        for side, arm in arms.arms.items():
            ESTOP.attach_arm(arm)
            if move:
                sdk.prepare_motion(arm, speed=args.arm_speed)

        if not args.no_hands:
            hand_sides = ("left",) if args.left_only else ("left", "right")
            hands = DualHands(sides=hand_sides, enable_motion=move,
                              hand_speed=args.hand_speed, hand_torque=args.hand_torque)
            ESTOP.attach_hand(hands)
            if "left" not in hands._hands:
                raise RuntimeError("左手 O6 未连接")
            if move:
                for side in hand_sides:
                    if side in hands._hands:
                        hands.apply_radians(side, radians_for_closure(0.0, side=side))
                time.sleep(0.8)

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        LATENCY_DIR.mkdir(parents=True, exist_ok=True)
        lat_path = LATENCY_DIR / f"guarded_{stamp}.csv"
        lat_f = lat_path.open("w", newline="", encoding="utf-8")
        fields = ["chunk", "t_unix", "obs_ms", "infer_ms", "exec_ms", "loop_ms",
                  "arm_delta_max_deg", "clip_points", "clip_dims", "clip_max_deg",
                  "cap_scale", "chunk_dmax_deg", "ood_flags"]
        lat_w = csv.DictWriter(lat_f, fieldnames=fields)
        lat_w.writeheader()
        print(f"[log] {lat_path}", flush=True)

        grip_lock = GripHoldLock(HOLD_AFTER_CLOSE_CHUNKS)
        t_end = None if args.seconds <= 0 else time.time() + args.seconds
        chunk_i = 0
        first = True
        ood_streak = 0

        while not ESTOP.tripped:
            if t_end is not None and time.time() >= t_end:
                print("[ok] 到时停止", flush=True)
                break
            t0 = time.time()
            t_obs = time.time()
            snap = cams.snapshot()
            for k in ("head", "left", "right"):
                if k not in snap:
                    raise RuntimeError(f"missing camera frame: {k}")
            state = read_state16(arms, hands)
            obs = make_obs(snap["head"], snap["left"], snap["right"], state, prompt=args.task)
            obs_ms = (time.time() - t_obs) * 1000

            t_inf = time.time()
            result = client.infer(obs)
            infer_ms = (time.time() - t_inf) * 1000

            actions = np.asarray(result["actions"], dtype=np.float32)
            if actions.ndim == 3:
                actions = actions[0]
            if actions.shape != (ACTION_HORIZON, ACTION_DIM):
                raise RuntimeError(f"bad actions shape {actions.shape}")

            n = args.exec
            dmax0 = max(float(np.degrees(np.abs(actions[t][arm_index()] - state[arm_index()]).max())) for t in range(n))
            if first and dmax0 > args.max_first_step_deg and not args.force:
                raise RuntimeError(f"第一步臂跳 {dmax0:.1f}° > {args.max_first_step_deg:.0f}°")
            first = False

            actions_c, clip_info = clip_arms(actions, lower, upper)
            actions_c, cap_scale, chunk_dmax = cap_chunk(actions_c, state, n, args.max_chunk_deg)

            ood = state_out_of_bounds(state, lower, upper)
            flagged = clip_info["n_dims"] > 0 or cap_scale < 1.0 or ood is not None
            ood_streak = ood_streak + 1 if flagged else 0

            print(f"[chunk {chunk_i}] infer {infer_ms:.0f}ms obs {obs_ms:.0f}ms "
                  f"Δmax={chunk_dmax:.1f}° clip={clip_info['n_dims']}dim/{clip_info['max_deg']:.1f}° "
                  f"cap={cap_scale:.2f}", flush=True)
            if clip_info["n_dims"]:
                stats["clip_chunks"] += 1
                print(f"  [guardA] clipped {clip_info['n_dims']} dims, max {clip_info['max_deg']:.1f}° "
                      f"on {clip_info['worst_joint']}", flush=True)
            if cap_scale < 1.0:
                stats["cap_chunks"] += 1
                print(f"  [guardB] chunk scaled x{cap_scale:.2f} (Δmax {chunk_dmax:.1f}° > {args.max_chunk_deg}°)", flush=True)
            if ood:
                print(f"  [guardC] state out of bounds: {ood[0]}={ood[1]:.1f}°", flush=True)
            print(f"  now  {describe_state16(state)}", flush=True)
            print(f"  want {describe_state16(actions_c[n - 1])}", flush=True)

            exec_ms = 0.0
            if move:
                t_ex = time.time()
                for t in range(n):
                    if ESTOP.tripped:
                        break
                    apply_action16(actions_c[t], arms, hands, arm_sdk=sdk, arm_speed=args.arm_speed,
                                   move_arms=True, move_hands=not args.no_hands, grip_lock=grip_lock)
                exec_ms = (time.time() - t_ex) * 1000
                grip_lock.end_chunk()

            loop_ms = (time.time() - t0) * 1000
            lat_w.writerow({
                "chunk": chunk_i, "t_unix": f"{time.time():.3f}",
                "obs_ms": f"{obs_ms:.1f}", "infer_ms": f"{infer_ms:.1f}",
                "exec_ms": f"{exec_ms:.1f}", "loop_ms": f"{loop_ms:.1f}",
                "arm_delta_max_deg": f"{dmax0:.2f}",
                "clip_points": clip_info["n_points"], "clip_dims": clip_info["n_dims"],
                "clip_max_deg": f"{clip_info['max_deg']:.2f}",
                "cap_scale": f"{cap_scale:.3f}", "chunk_dmax_deg": f"{chunk_dmax:.2f}",
                "ood_flags": f"{int(clip_info['n_dims']>0)}/{int(cap_scale<1.0)}/{int(ood is not None)}",
            })
            lat_f.flush()
            stats["chunks"] += 1
            chunk_i += 1

            if ood_streak >= args.max_ood_chunks:
                stats["stop"] = f"OOD streak {ood_streak}"
                print(f"[guardC] 连续 {ood_streak} 个 chunk 出界，停机", flush=True)
                ESTOP.trip("OOD guard")
                break

        return 130 if ESTOP.tripped and stats["stop"] is None else (3 if stats["stop"] else 0)
    except KeyboardInterrupt:
        ESTOP.trip("Ctrl+C")
        return 130
    finally:
        if lat_f is not None:
            lat_f.close()
        print(f"[summary] chunks={stats['chunks']} clip_chunks={stats['clip_chunks']} "
              f"cap_chunks={stats['cap_chunks']} stop={stats['stop']}", flush=True)
        ESTOP.attach_hand(None)
        if hands is not None:
            try:
                hands.close()
            except Exception as exc:
                print(f"[hand] close: {exc}", flush=True)
        if arms is not None:
            for side, arm in list(arms.arms.items()):
                if not ESTOP.tripped:
                    try:
                        sdk.disconnect(arm)
                    except Exception as exc:
                        print(f"[arm] disconnect {side}: {exc}", flush=True)
                else:
                    try:
                        arm.disconnectFromRobot({})
                    except Exception:
                        pass
        ESTOP.attach_arm(None)
        if cams is not None:
            cams.close()
        try:
            client.close()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
