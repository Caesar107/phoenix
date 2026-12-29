"""Read/write tea-snack16 state on this station via Rokae + linkerbot O6.

Layout float32[16] = [L_arm7, L_closure, R_arm7, R_closure].
Closure 0=open … 1=closed is mapped to O6 ready/close poses.
"""

from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Optional

import numpy as np

from config import LEFT_IP, RIGHT_IP
from lib.grip import (
    angles_from_snapshot,
    clamp_closure,
    closure_from_sdk100,
    radians_for_closure,
)
from lib.hand_o6_radian import (
    clamp_radians,
    radians_to_sdk100,
    sdk100_to_radians,
)
from lib.infer_contract import GROUPS, JOINT_NAMES, STATE_DIM
from lib.robot_state import ensure_can_up

CAN_IFACES = ("can0", "can1", "can_left", "can_right")
# 最大关节角变化小于此值则跳过 MoveAbsJ（省掉右臂“原地待命”的等待）
SKIP_ARM_MOVE_DEG = 0.35


def _check_ec(ec: dict, what: str) -> None:
    if ec.get("ec", 0) not in (0, None):
        raise RuntimeError(f"{what} failed: {ec}")


class DualArms:
    """Left/right Rokae Cobot_7. Right optional if unreachable."""

    def __init__(self, sides: tuple[str, ...] = ("left", "right")) -> None:
        from rokae.xCoreSDK_python import Cobot_7, PowerState

        self.arms: dict[str, Any] = {}
        for side in sides:
            ip = LEFT_IP if side == "left" else RIGHT_IP
            arm = Cobot_7(ip)
            ec: dict = {}
            ps = arm.powerState(ec)
            print(f"[arm] {side} {ip} power={ps}")
            if ps == PowerState.estop:
                raise RuntimeError(f"{side} arm is in estop")
            self.arms[side] = arm

    def joints7(self, side: str) -> list[float]:
        arm = self.arms[side]
        ec: dict = {}
        joints = list(arm.jointPos(ec))
        _check_ec(ec, f"{side}.jointPos")
        return [float(x) for x in joints[:7]]

    def close(self) -> None:
        for side, arm in list(self.arms.items()):
            try:
                ec: dict = {}
                arm.disconnectFromRobot(ec)
            except Exception as exc:
                print(f"[arm] disconnect {side}: {exc}")


class DualHands:
    """Left/right O6; command/read in URDF radians via official invert mapping."""

    def __init__(
        self,
        sides: tuple[str, ...] = ("left", "right"),
        *,
        enable_motion: bool = False,
        hand_speed: float = 100.0,
        hand_torque: float = 80.0,
        hand_accel: float = 100.0,
    ) -> None:
        from linkerbot import O6
        from linkerbot.hand.o6 import SensorSource

        self._enable_motion = enable_motion
        self._hand_speed = float(hand_speed)
        self._hand_torque = float(hand_torque)
        self._hand_accel = float(hand_accel)
        self._hands: dict[str, Any] = {}
        self._ifaces: dict[str, str] = {}
        ensure_can_up(("can0", "can1"))
        present = [i for i in CAN_IFACES if _iface_exists(i) and _iface_up(i)]
        print(f"[hand] CAN up: {present or 'none'}")
        if not present:
            print(
                "[hand] ERROR: can0/can1 都是 DOWN。先在终端执行:\n"
                "  sudo bash scripts/setup_can.sh can0 can1",
                flush=True,
            )
        for side in sides:
            hand, iface = self._open_o6(O6, SensorSource, side)
            if hand is None:
                print(f"[hand] {side} O6: not found on {present}")
                continue
            self._hands[side] = hand
            self._ifaces[side] = iface
            print(f"[hand] {side} O6 on {iface}")

    def _open_o6(self, O6, SensorSource, side: str):
        last = None
        order = [i for i in ("can0", "can1") if _iface_exists(i) and _iface_up(i)]
        order += [
            i
            for i in CAN_IFACES
            if i not in order and _iface_exists(i) and _iface_up(i)
        ]
        for iface in order:
            hand = None
            try:
                hand = O6(side=side, interface_name=iface)
                hand.__enter__()
                hand.start_polling({SensorSource.ANGLE: 1 / 20})
                time.sleep(0.35)
                angs = angles_from_snapshot(hand.get_snapshot())
                if angs is None:
                    angs = angles_from_snapshot(hand.angle.get_blocking(timeout_ms=800))
                if angs is None or len(angs) != 6:
                    hand.__exit__(None, None, None)
                    continue
                if self._enable_motion:
                    # 目标是一步到位；闭合快慢由电机速度/加速度/力矩上限决定。
                    hand.speed.set_speeds([self._hand_speed] * 6)
                    hand.acceleration.set_accelerations([self._hand_accel] * 6)
                    hand.torque.set_torques([self._hand_torque] * 6)
                rad = sdk100_to_radians(angs)
                print(
                    f"[hand] {side} {iface} sdk100={[round(x, 1) for x in angs]} "
                    f"rad={[round(float(x), 3) for x in rad]}"
                    f"{' MOTION' if self._enable_motion else ''}"
                    f"{f' speed={self._hand_speed:.0f} accel={self._hand_accel:.0f} torque={self._hand_torque:.0f}' if self._enable_motion else ''}"
                )
                return hand, iface
            except Exception as exc:
                last = exc
                if hand is not None:
                    try:
                        hand.__exit__(None, None, None)
                    except Exception:
                        pass
        if last:
            print(f"[hand] {side} last error: {last}")
        return None, ""

    def radians(self, side: str) -> Optional[np.ndarray]:
        hand = self._hands.get(side)
        if hand is None:
            return None
        angs = angles_from_snapshot(hand.get_snapshot())
        if angs is None:
            try:
                angs = angles_from_snapshot(hand.angle.get_blocking(timeout_ms=500))
            except Exception:
                return None
        if angs is None or len(angs) != 6:
            return None
        return sdk100_to_radians(angs)

    def apply_radians(self, side: str, radians6) -> None:
        if not self._enable_motion:
            raise RuntimeError("O6 motion disabled")
        hand = self._hands.get(side)
        if hand is None:
            raise RuntimeError(f"no O6 on {side}")
        q100 = radians_to_sdk100(clamp_radians(radians6))
        hand.angle.set_angles(q100)

    def estop_hold(self) -> None:
        for side, hand in list(self._hands.items()):
            try:
                hand.speed.set_speeds([0.0] * 6)
            except Exception as exc:
                print(f"[hand] estop_hold {side}: {exc}", flush=True)

    def close(self) -> None:
        for side, hand in list(self._hands.items()):
            try:
                hand.__exit__(None, None, None)
            except Exception as exc:
                print(f"[hand] close {side}: {exc}")
        self._hands.clear()


def _iface_exists(iface: str) -> bool:
    from pathlib import Path

    return Path(f"/sys/class/net/{iface}").exists()


def _iface_up(iface: str) -> bool:
    from pathlib import Path

    op = Path(f"/sys/class/net/{iface}/operstate")
    if not op.exists():
        return False
    try:
        return op.read_text().strip().lower() in ("up", "unknown")
    except Exception:
        return False


def read_state16(arms: DualArms, hands: DualHands | None) -> np.ndarray:
    """Build float32[16] from SDK feedback; missing side/hand → zeros / open."""
    state = np.zeros((STATE_DIM,), dtype=np.float32)
    la, lh, ra, rh = (
        GROUPS["left_arm"],
        GROUPS["left_hand"],
        GROUPS["right_arm"],
        GROUPS["right_hand"],
    )
    if "left" in arms.arms:
        state[la[0] : la[1]] = arms.joints7("left")
    if "right" in arms.arms:
        state[ra[0] : ra[1]] = arms.joints7("right")
    if hands is not None:
        for side, sl in (("left", lh), ("right", rh)):
            hand = hands._hands.get(side)
            if hand is None:
                continue
            angs = angles_from_snapshot(hand.get_snapshot())
            if angs is None or len(angs) != 6:
                try:
                    angs = angles_from_snapshot(hand.angle.get_blocking(timeout_ms=500))
                except Exception:
                    angs = None
            if angs is not None and len(angs) == 6:
                state[sl[0]] = closure_from_sdk100(angs, side=side)
    return state


# Back-compat names used by run.py / older scripts.
read_state26 = read_state16


def _max_joint_delta_deg(cur: list[float], tgt: list[float]) -> float:
    dmax = 0.0
    for i in range(min(7, len(cur), len(tgt))):
        d = float(tgt[i]) - float(cur[i])
        d = ((d + math.pi) % (2 * math.pi)) - math.pi
        dmax = max(dmax, abs(math.degrees(d)))
    return dmax


def apply_action16(
    action,
    arms: DualArms,
    hands: DualHands | None,
    *,
    arm_sdk,
    arm_speed: float,
    move_arms: bool = True,
    move_hands: bool = True,
    grip_lock=None,
) -> None:
    """Apply one absolute tea-snack16 target via Rokae MoveAbsJ + O6 closure.

    左右臂并行；关节跳变 < SKIP_ARM_MOVE_DEG 则跳过该侧 MoveAbsJ。
    """
    a = np.asarray(action, dtype=np.float64).reshape(-1)
    if a.size != STATE_DIM:
        raise ValueError(f"action dim {a.size}, need {STATE_DIM}")
    la, lh, ra, rh = (
        GROUPS["left_arm"],
        GROUPS["left_hand"],
        GROUPS["right_arm"],
        GROUPS["right_hand"],
    )
    if move_arms:
        jobs: list[tuple[str, Any, list[float]]] = []
        for side, sl in (("left", la), ("right", ra)):
            arm = arms.arms.get(side)
            if arm is None:
                continue
            cur = arms.joints7(side)
            q = arm_sdk.unwrap_joints_nearest(cur, [float(x) for x in a[sl[0] : sl[1]]])
            if _max_joint_delta_deg(cur, q) < SKIP_ARM_MOVE_DEG:
                continue
            jobs.append((side, arm, q))
        if len(jobs) == 1:
            _, arm, q = jobs[0]
            arm_sdk.move_abs_j(arm, q, speed=arm_speed, timeout=20.0)
        elif len(jobs) >= 2:
            with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
                futs = [
                    pool.submit(
                        arm_sdk.move_abs_j,
                        arm,
                        q,
                        speed=arm_speed,
                        timeout=20.0,
                    )
                    for _, arm, q in jobs
                ]
                for fut in as_completed(futs):
                    fut.result()
    if move_hands and hands is not None:
        for side, sl in (("left", lh), ("right", rh)):
            if side not in hands._hands:
                continue
            closure = clamp_closure(float(a[sl[0]]))
            if grip_lock is not None and getattr(grip_lock, "enabled", True):
                closure = float(grip_lock.filter_closure(side, closure))
            hands.apply_radians(side, radians_for_closure(closure, side=side))


apply_action26 = apply_action16


def describe_state16(state) -> str:
    s = np.asarray(state, dtype=np.float64).reshape(-1)
    if s.size != STATE_DIM:
        return f"bad state {s.shape}"
    la, lh, ra, rh = (
        GROUPS["left_arm"],
        GROUPS["left_hand"],
        GROUPS["right_arm"],
        GROUPS["right_hand"],
    )
    return (
        "Ldeg="
        + str([round(math.degrees(x), 1) for x in s[la[0] : la[1]]])
        + f" Lclos={float(s[lh[0]]):.3f}"
        + " Rdeg="
        + str([round(math.degrees(x), 1) for x in s[ra[0] : ra[1]]])
        + f" Rclos={float(s[rh[0]]):.3f}"
    )


describe_state26 = describe_state16


def joint_name_groups() -> dict[str, list[str]]:
    return {
        "left_arm": JOINT_NAMES[0:7],
        "left_hand": [JOINT_NAMES[7]],
        "right_arm": JOINT_NAMES[8:15],
        "right_hand": [JOINT_NAMES[15]],
    }
