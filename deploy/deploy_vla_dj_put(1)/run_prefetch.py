#!/usr/bin/env python3
"""Closed-loop rokae-tea-snack16-v1. Dual Rokae + O6 as 0–1 closure.

观测：三路相机原图（不旋转、不在本地缩放）+ float32[16]
      [L7, L_closure, R7, R_closure]。发给模型前夹爪按执行阈值收成 0/1。
执行：绝对关节 → MoveAbsJ；手 closure>0.4 发 close，闭合后 <0.03 才松开（迟滞）。
抓取后连续 3 个 chunk 内忽略松开。

  conda activate zml_perception
  python run.py --go --task tea --yes --left-only
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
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
from lib.infer_contract import (  # noqa: E402
    ACTION_DIM,
    ACTION_HORIZON,
    GROUPS,
    PROMPT,
    make_obs,
    resolve_prompt,
)
from lib.grip import (  # noqa: E402
    HOLD_AFTER_CLOSE_CHUNKS,
    GripHoldLock,
    describe_o6,
    radians_for_closure,
)
from lib.joint26_io import (  # noqa: E402
    DualArms,
    DualHands,
    apply_action16,
    describe_state16,
    read_state16,
)

DEFAULT_MAX_FIRST_STEP_DEG = 25.0
LATENCY_DIR = ROOT / "_logs" / "latency"


def _wrap_angle_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return ((d + math.pi) % (2 * math.pi)) - math.pi


def _arm_delta_max_deg(action, state) -> float:
    a = np.asarray(action, dtype=np.float64)
    s = np.asarray(state, dtype=np.float64)
    dmax = 0.0
    for key in ("left_arm", "right_arm"):
        lo, hi = GROUPS[key]
        dmax = max(dmax, float(np.abs(_wrap_angle_diff(a[lo:hi], s[lo:hi])).max()))
    return math.degrees(dmax)


def confirm_or_die(args: argparse.Namespace) -> None:
    if not args.go:
        print("没有 --go：只推理、不运动。真跑：")
        print("  python run.py --go --task tea --yes")
        return
    print()
    print("没有硬件急停按钮。随时 Ctrl+C = 急停：双臂 stop+断电，双手保持当前手形。")
    print(
        f"  arms {LEFT_IP}/{RIGHT_IP}  hands=O6 closure0-1  "
        f"exec={args.exec}/{ACTION_HORIZON}  arm-speed={args.arm_speed}  "
        f"task={args.task}  seconds={args.seconds}"
        f"{'  left-hand-only(右臂仍动)' if args.left_only else ''}"
    )
    print(f"  prompt={PROMPT!r}")
    print(
        f"  手：closure>0.4 → close；闭合后需 <0.03 才松开；"
        f"抓取后 {HOLD_AFTER_CLOSE_CHUNKS} 个 chunk 内不松开"
        f"{'；右手跳过' if args.left_only else ''}"
    )
    if args.yes:
        return
    try:
        ans = input("输入 yes 继续（Ctrl+C 取消）: ").strip().lower()
    except KeyboardInterrupt:
        print("\n已取消")
        raise SystemExit(130) from None
    if ans != "yes":
        raise SystemExit("已取消")


def build_obs_from_station(cams, arms, hands, task: str):
    snap = cams.snapshot()
    for key in ("head", "left", "right"):
        if key not in snap:
            raise RuntimeError(f"missing camera frame: {key}")
    state = read_state16(arms, hands)
    obs = make_obs(snap["head"], snap["left"], snap["right"], state, prompt=task)
    return obs, state


def apply_ready_hands(hands: DualHands, sides: tuple[str, ...]) -> None:
    """启动时把已连接手摆到 O6 ready（左 255,0,101,101,101,111 / 右 255,0,121,121,121,121）。"""
    for side in sides:
        if side not in hands._hands:
            print(f"[hand] skip ready: {side} not connected", flush=True)
            continue
        q = radians_for_closure(0.0, side=side)
        print(f"[hand] {side} → ready_pose  {describe_o6(side)}", flush=True)
        # O6 偶尔忽略单次 set_angles（尤其急停后 speed 被置 0），这里 2s 内反复下发
        for _ in range(10):
            hands.apply_radians(side, q)
            time.sleep(0.2)
    time.sleep(0.3)
    for side in sides:
        if side not in hands._hands:
            continue
        cur = hands.radians(side)
        if cur is None:
            print(f"[hand] {side} ready 后读角失败", flush=True)
        else:
            print(
                f"[hand] {side} after-ready rad={[round(float(x), 3) for x in cur]}",
                flush=True,
            )
            try:
                import numpy as _np
                from lib.hand_o6_radian import radians_to_sdk100 as _r2s
                still = [round(float(x), 1) for x in _r2s(cur)]
                if still[2] < 25 and still[3] < 25:
                    print(f"[hand] {side} 仍未张开 sdk100={still}（可加 --hand-torque 提高）", flush=True)
            except Exception:
                pass


def open_latency_log(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    f = path.open("w", newline="", encoding="utf-8")
    w = csv.DictWriter(
        f,
        fieldnames=[
            "chunk",
            "t_unix",
            "obs_ms",
            "infer_ms",
            "client_roundtrip_ms",
            "exec_ms",
            "loop_ms",
            "arm_delta_max_deg",
            "exec_n",
        ],
    )
    w.writeheader()
    return f, w


def main() -> int:
    ap = argparse.ArgumentParser(description="Tea-snack16 closed-loop: dual arm + O6 closure")
    ap.add_argument("--host", default=POLICY_HOST)
    ap.add_argument("--port", type=int, default=POLICY_PORT)
    ap.add_argument("--go", action="store_true", help="really move")
    ap.add_argument("--yes", action="store_true", help="skip yes prompt")
    ap.add_argument("--force", action="store_true", help="allow large first arm jump")
    ap.add_argument(
        "--task",
        default="tea",
        help="tea|snack (both map to the fixed server prompt)",
    )
    ap.add_argument(
        "--exec",
        type=int,
        default=16,
        help="new waypoints per cycle (RTC execution horizon s)",
    )
    ap.add_argument(
        "--inference-delay",
        type=int,
        default=8,
        help="RTC committed prefix d. Must be <= the server max prefix (10)",
    )
    ap.add_argument(
        "--arm-speed",
        type=float,
        default=50.0,
        help="MoveAbsJ speed (%% of joint speed; 100 → 1000 mm/s, 50 → 400 mm/s)",
    )
    ap.add_argument("--hand-speed", type=float, default=100.0, help="O6 motor speed 0-100")
    ap.add_argument("--hand-accel", type=float, default=100.0, help="O6 motor accel 0-100")
    ap.add_argument("--hand-torque", type=float, default=80.0)
    ap.add_argument("--seconds", type=float, default=0.0, help="0=until Ctrl+C")
    ap.add_argument(
        "--max-first-step-deg",
        type=float,
        default=DEFAULT_MAX_FIRST_STEP_DEG,
        help="max arm jump on first waypoint (deg)",
    )
    ap.add_argument("--no-hands", action="store_true", help="arms only")
    ap.add_argument(
        "--left-only",
        action="store_true",
        help="skip right hand only (both arms still move; right hand removed)",
    )
    ap.add_argument("--infer-only", action="store_true", help="force no motion even with --go")
    ap.add_argument("--prefetch", dest="prefetch", action="store_true", default=True,
                    help="执行后半段时预取下一 chunk，并把未执行的步作为 RTC action_prefix")
    ap.add_argument("--no-prefetch", dest="prefetch", action="store_false",
                    help="关掉 RTC 预取，每轮同步推理")
    args = ap.parse_args()
    apply_site_env()
    args.exec = max(1, min(int(args.exec), ACTION_HORIZON))
    args.inference_delay = max(1, min(int(args.inference_delay), 10))
    args.task = resolve_prompt(args.task)

    confirm_or_die(args)
    move = bool(args.go) and not args.infer_only
    if not args.go:
        from dry_run import main as dry_main

        sys.argv = [
            "dry_run.py",
            "--task",
            "tea",
            "--steps",
            "1",
            "--dummy",
            "--host",
            args.host,
            "--port",
            str(args.port),
        ]
        dry_main()
        return 0

    ESTOP.install()

    from lib import arm_sdk as sdk
    from lib.cameras import OrbbecVLACameras

    print(f"prompt={args.task!r}")
    print(f"connect ws://{args.host}:{args.port}")
    client = Client(args.host, args.port)
    print("CHECKPOINT", client.metadata.get("checkpoint"), flush=True)
    print(
        f"contract {client.metadata.get('protocol')} "
        f"state={client.metadata.get('state_dim')} "
        f"action={client.metadata.get('action_dim')} "
        f"horizon={client.metadata.get('action_horizon')}",
        flush=True,
    )

    cams = None
    arms = None
    hands = None
    try:
        # 先挂相机再停控制栈：旧逻辑里 service.sh stop 会误杀 Orbbec。
        import os

        print(
            "[cam] ROS "
            f"domain={os.environ.get('ROS_DOMAIN_ID')} "
            f"rmw={os.environ.get('RMW_IMPLEMENTATION')} "
            f"discovery={os.environ.get('ROS_AUTOMATIC_DISCOVERY_RANGE')}",
            flush=True,
        )
        cams = OrbbecVLACameras(head_rot180=False, use_wrist=True)
        print("[cam] waiting head+left+right (no rot180)", flush=True)
        cams.wait(("head", "left", "right"), timeout=30.0)
        print("[cam]", cams.status())

        if move:
            sdk.stop_onboard_stack_if_running()
            sdk.release_rt_control_occupier()

        # 双臂始终连接；--left-only 只卸右手，右臂照常跟策略
        arm_sides = ("left", "right")
        arms = DualArms(sides=arm_sides)
        for side, arm in arms.arms.items():
            ESTOP.attach_arm(arm)
            if move:
                sdk.prepare_motion(arm, speed=args.arm_speed)
        print("[急停] Ctrl+C → 已连接臂全部 stop+断电", flush=True)

        if not args.no_hands:
            hand_sides = ("left",) if args.left_only else ("left", "right")
            hands = DualHands(
                sides=hand_sides,
                enable_motion=move,
                hand_speed=args.hand_speed,
                hand_torque=args.hand_torque,
                hand_accel=args.hand_accel,
            )
            ESTOP.attach_hand(hands)
            missing = [s for s in hand_sides if s not in hands._hands]
            if missing:
                print(f"[hand] WARNING missing {missing}; those hand dims stay 0 / skipped")
            if "left" not in hands._hands:
                raise RuntimeError(
                    "左手 O6 未连接（检查 can0/can1、是否被 RobotAssist 占用）"
                )
            if move:
                apply_ready_hands(hands, tuple(s for s in hand_sides if s in hands._hands))

        obs, state = build_obs_from_station(cams, arms, hands, args.task)
        print(f"[start] {describe_state16(state)}", flush=True)

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        lat_path = LATENCY_DIR / f"latency_{stamp}.csv"
        lat_f, lat_w = open_latency_log(lat_path)
        print(f"[latency] writing {lat_path}", flush=True)
        infer_ms_hist: list[float] = []

        t_end = None if args.seconds <= 0 else time.time() + args.seconds
        rclos_trigger = None
        rclos_release = 0.03
        rclos_hold_n = 1
        rclos_hold = 0
        rclos_active = False
        chunk_i = 0
        first = True
        exec_from = 0
        grip_lock = GripHoldLock(HOLD_AFTER_CLOSE_CHUNKS)
        # --- 异步预取：执行当前 chunk 的中途就预取下一 chunk ---
        pf_pool = ThreadPoolExecutor(max_workers=1)
        pf_future = None
        pf_obs = None
        pf_state = None
        pf_infer_ms = 0.0
        try:
            while not ESTOP.tripped:
                if t_end is not None and time.time() >= t_end:
                    print("[ok] 到时停止", flush=True)
                    break
                t_loop0 = time.time()
                t_obs0 = time.time()
                if pf_future is not None:
                    # 上一 chunk 中途预取的观测+推理结果
                    result = pf_future.result()
                    obs, state = pf_obs, pf_state
                    obs_ms, infer_ms = 0.0, pf_infer_ms
                    pf_future = pf_obs = pf_state = None
                    print("  [prefetch] 使用预取结果", flush=True)
                else:
                    obs, state = build_obs_from_station(cams, arms, hands, args.task)
                    obs_ms = (time.time() - t_obs0) * 1000.0
                    t_inf0 = time.time()
                    result = client.infer(obs)
                    infer_ms = (time.time() - t_inf0) * 1000.0
                rt_ms = float(result.get("client_roundtrip_ms") or infer_ms)
                infer_ms_hist.append(infer_ms)

                actions = np.array(result["actions"], dtype=np.float32, copy=True)
                if actions.ndim == 3:
                    actions = actions[0]
                if actions.shape != (ACTION_HORIZON, ACTION_DIM):
                    raise RuntimeError(f"bad actions shape {actions.shape}")

                s = args.exec
                d = args.inference_delay
                lo = exec_from
                hi = lo + s
                if hi > actions.shape[0]:
                    raise RuntimeError(f"RTC window [{lo}:{hi}] outside chunk {actions.shape[0]}")
                n = s
                next_from = 0

                # --- 右手夹取辅助（带迟滞）---
                # 张开时：原始 closure > RCLOS_CLOSE_THRESHOLD（默认 0.05）才闭合到 1.0；
                # 闭合后：原始 closure 必须降到 RCLOS_RELEASE_THRESHOLD(默认 0.03) 以下才允许松开。
                # 原因：策略输出几乎不会恰好 =0，若释放也用 >0 判断，保持会被一直续上，永远不松开。
                # 只看本 chunk 实际执行的前 n 步（不看整个 50 步窗口）。
                # 保持时长：RCLOS_CLOSE_HOLD（默认 1 个 chunk）。
                if rclos_trigger is None:
                    rclos_trigger = float(os.environ.get("RCLOS_CLOSE_THRESHOLD", "0.1"))
                    rclos_release = float(os.environ.get("RCLOS_RELEASE_THRESHOLD", "0.03"))
                    rclos_hold_n = int(os.environ.get("RCLOS_CLOSE_HOLD", "3"))
                    print(
                        f"[grasp] right-hand close>{rclos_trigger} / release≤{rclos_release} "
                        f"(first {n} steps) hold={rclos_hold_n} chunks",
                        flush=True,
                    )
                rclos_raw_max = float(actions[lo:hi, 15].max())
                rclos_raw_min = float(actions[lo:hi, 15].min())
                if rclos_active:
                    # 已闭合：本 chunk 任一步 ≤ 释放阈值 就松开（不强制闭合）
                    if rclos_raw_min <= rclos_release:
                        rclos_active = False
                        rclos_hold = 0
                        print(
                            f"  [grasp] Rclos min={rclos_raw_min:.3f} ≤ {rclos_release} -> release",
                            flush=True,
                        )
                    else:
                        rclos_hold = rclos_hold_n
                        print(
                            f"  [grasp] Rclos min={rclos_raw_min:.3f} > {rclos_release} -> keep closed",
                            flush=True,
                        )
                elif rclos_raw_max > rclos_trigger:
                    rclos_hold = rclos_hold_n
                    rclos_active = True
                    print(
                        f"  [grasp] Rclos max={rclos_raw_max:.3f} > {rclos_trigger} -> close",
                        flush=True,
                    )
                if rclos_hold > 0:
                    actions[:, 15] = 1.0
                    rclos_hold -= 1
                dmax = max(_arm_delta_max_deg(actions[t], state) for t in range(lo, hi))
                print(
                    f"[chunk {chunk_i}] infer {infer_ms:.0f}ms  "
                    f"obs {obs_ms:.0f}ms  Δarm_max={dmax:.1f}°  exec={lo}:{hi}",
                    flush=True,
                )
                print(f"  now  {describe_state16(state)}", flush=True)
                print(f"  want {describe_state16(actions[hi - 1])}", flush=True)

                if first and dmax > args.max_first_step_deg and not args.force:
                    raise RuntimeError(
                        f"第一步臂跳 {dmax:.1f}° > {args.max_first_step_deg:.0f}°。"
                        "把双臂摆近训练分布后再跑，或加 --force"
                    )
                first = False

                exec_ms = 0.0
                if not move:
                    print("  (infer-only，跳过执行)", flush=True)
                else:
                    t_ex0 = time.time()
                    for t in range(lo, hi):
                        if ESTOP.tripped:
                            break
                        if (
                            args.prefetch
                            and pf_future is None
                            and t == lo + s // 2
                            and not ESTOP.tripped
                        ):
                            try:
                                _pf_obs, _pf_state = build_obs_from_station(
                                    cams, arms, hands, args.task
                                )
                                prefix = np.ascontiguousarray(actions[t:hi], dtype=np.float32)
                                if not 0 < len(prefix) <= 10:
                                    raise RuntimeError(f"RTC prefix length {len(prefix)} not in 1..10")
                                pf_obs, pf_state = _pf_obs, _pf_state
                                pf_future = pf_pool.submit(client.infer, _pf_obs, prefix)
                                next_from = len(prefix)
                                print(
                                    f"  [rtc] 第 {t - lo}/{s} 步预取，prefix={len(prefix)}",
                                    flush=True,
                                )
                            except Exception as _exc:
                                print(f"  [rtc] 预取跳过: {_exc}", flush=True)
                                pf_future = None
                                next_from = 0
                        apply_action16(
                            actions[t],
                            arms,
                            hands,
                            arm_sdk=sdk,
                            arm_speed=args.arm_speed,
                            move_arms=True,
                            move_hands=not args.no_hands,
                            grip_lock=None if args.no_hands else grip_lock,
                        )
                    exec_ms = (time.time() - t_ex0) * 1000.0
                    hold_rem = {
                        s: grip_lock.remaining(s)
                        for s in (("left",) if args.left_only else ("left", "right"))
                        if hands is not None
                        and s in hands._hands
                        and grip_lock.remaining(s) > 0
                    }
                    if hold_rem:
                        print(f"  [grip-hold] remain={hold_rem}", flush=True)
                    grip_lock.end_chunk()

                loop_ms = (time.time() - t_loop0) * 1000.0
                print(
                    f"  [lat] obs={obs_ms:.0f}ms infer={infer_ms:.0f}ms "
                    f"rt={rt_ms:.0f}ms exec={exec_ms:.0f}ms loop={loop_ms:.0f}ms",
                    flush=True,
                )
                lat_w.writerow(
                    {
                        "chunk": chunk_i,
                        "t_unix": f"{time.time():.3f}",
                        "obs_ms": f"{obs_ms:.1f}",
                        "infer_ms": f"{infer_ms:.1f}",
                        "client_roundtrip_ms": f"{rt_ms:.1f}",
                        "exec_ms": f"{exec_ms:.1f}",
                        "loop_ms": f"{loop_ms:.1f}",
                        "arm_delta_max_deg": f"{dmax:.2f}",
                        "exec_n": n,
                    }
                )
                lat_f.flush()
                exec_from = next_from
                chunk_i += 1
        finally:
            if infer_ms_hist:
                print(
                    f"[latency] n={len(infer_ms_hist)}  "
                    f"infer mean={sum(infer_ms_hist)/len(infer_ms_hist):.0f}ms  "
                    f"min={min(infer_ms_hist):.0f}ms  max={max(infer_ms_hist):.0f}ms  "
                    f"file={lat_path}",
                    flush=True,
                )
            lat_f.close()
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
        if arms is not None:
            for side, arm in list(arms.arms.items()):
                if not ESTOP.tripped:
                    try:
                        sdk.disconnect(arm)
                    except Exception as exc:
                        print(f"[arm] disconnect {side}: {exc}", flush=True)
                else:
                    try:
                        ec2: dict = {}
                        arm.disconnectFromRobot(ec2)
                    except Exception:
                        pass
            if ESTOP.tripped:
                print("[臂] 急停后已断开", flush=True)
        ESTOP.attach_arm(None)
        if cams is not None:
            cams.close()
        try:
            client.close()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
