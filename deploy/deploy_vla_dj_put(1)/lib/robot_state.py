"""Read-only left Rokae joints + left O6 gripper 0/1 (open vs tripod). Never commands motion."""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from config import LEFT_IP, RIGHT_IP, SETUP_CAN_SH
from lib.grip import angles_from_snapshot, classify_o6

CAN_IFACES = ("can0", "can1", "can_left", "can_right")


def _check_ec(ec: dict, what: str) -> None:
    if ec.get("ec", 0) not in (0, None):
        raise RuntimeError(f"{what} failed: {ec}")


class ReadOnlyArms:
    """Left arm only: connect + jointPos. Never touches the right arm."""

    def __init__(self) -> None:
        from rokae.xCoreSDK_python import Cobot_7, PowerState

        self.left = Cobot_7(LEFT_IP)
        self.right = None
        ec: dict = {}
        ps = self.left.powerState(ec)
        print(f"[arm-ro] left {LEFT_IP} power={ps}  (right arm skipped)")
        if ps == PowerState.estop:
            raise RuntimeError("left arm is in estop")

    def joints7(self, arm) -> list[float]:
        ec: dict = {}
        joints = list(arm.jointPos(ec))
        _check_ec(ec, "jointPos")
        return [float(x) for x in joints[:7]]

    def state16(self, left_grip: float, right_grip: float = 0.0) -> np.ndarray:
        l7 = self.joints7(self.left)
        r7 = [0.0] * 7
        return np.asarray(
            l7 + [float(left_grip)] + r7 + [float(right_grip)], dtype=np.float32
        )

    def close(self) -> None:
        try:
            ec: dict = {}
            self.left.disconnectFromRobot(ec)
        except Exception as exc:
            print(f"[arm-ro] disconnect warn: {exc}")


def _iface_exists(iface: str) -> bool:
    return Path(f"/sys/class/net/{iface}").exists()


def _iface_up(iface: str) -> bool:
    op = Path(f"/sys/class/net/{iface}/operstate")
    if not op.exists():
        return False
    try:
        return op.read_text().strip().lower() in ("up", "unknown")
    except Exception:
        return False


def ensure_can_up(ifaces: tuple[str, ...] = ("can0", "can1")) -> None:
    """CAN 口 down 就自动 setup_can.sh 拉起（需 sudo）。已 UP 不动。"""
    need = [i for i in ifaces if _iface_exists(i) and not _iface_up(i)]
    if not need:
        return
    if not SETUP_CAN_SH.is_file():
        print(f"[can] {need} 需要 up，但找不到 {SETUP_CAN_SH}", flush=True)
        return
    print(f"[can] {need} 是 DOWN，调用 setup_can.sh …", flush=True)
    sudo = shutil.which("sudo") or ""
    cmd = ([sudo, "-n"] if sudo else []) + ["bash", str(SETUP_CAN_SH), *need]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    except Exception as exc:
        print(f"[can] setup_can.sh 失败: {exc}", flush=True)
        return
    if r.returncode != 0:
        print(f"[can] setup_can.sh rc={r.returncode}\n{r.stdout}\n{r.stderr}", flush=True)
        return
    for i in need:
        print(f"[can] {i} {'UP' if _iface_up(i) else 'still DOWN'}", flush=True)


class ReadOnlyHands:
    """Left O6 only (CAN ID 0x28). Prefer can0. Motion only if enable_motion=True."""

    def __init__(
        self,
        sides: tuple[str, ...] = ("left",),
        *,
        enable_motion: bool = False,
        hand_speed: float = 80.0,
        hand_torque: float = 80.0,
    ) -> None:
        from linkerbot import O6
        from linkerbot.hand.o6 import SensorSource

        self._enable_motion = enable_motion
        self._hand_speed = float(hand_speed)
        self._hand_torque = float(hand_torque)
        self._hands: dict[str, Any] = {}
        self._ifaces: dict[str, str] = {}
        self._models: dict[str, str] = {}
        ensure_can_up(("can0", "can1"))
        present = [i for i in CAN_IFACES if _iface_exists(i) and _iface_up(i)]
        print(f"[hand] CAN up: {present or 'none'}  left O6")
        for side in sides:
            hand, iface = self._open_o6(O6, SensorSource, side)
            if hand is None:
                print(f"[hand] {side} O6 (0x28): no angle on {present}")
                continue
            self._hands[side] = hand
            self._ifaces[side] = iface
            self._models[side] = "O6"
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
                g = classify_o6(angs)
                if self._enable_motion:
                    hand.speed.set_speeds([self._hand_speed] * 6)
                    hand.torque.set_torques([self._hand_torque] * 6)
                print(
                    f"[hand] {side} O6 {iface} "
                    f"q={[round(x, 1) for x in angs]} grip={int(g)}"
                    f"{'  MOTION' if self._enable_motion else ''}"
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
            print(f"[hand-ro] O6 last error: {last}")
        return None, ""

    def estop_hold(self) -> None:
        """Zero O6 speeds; keep current pose. Do not open."""
        for side, hand in list(self._hands.items()):
            try:
                hand.speed.set_speeds([0.0] * 6)
            except Exception as exc:
                print(f"[hand] estop_hold {side}: {exc}", flush=True)

    def apply_grip(self, side: str, grip: int) -> None:
        if not self._enable_motion:
            raise RuntimeError("O6 motion disabled (dry-run)")
        from lib.grip import primitive_name, sdk100_for_grip

        hand = self._hands.get(side)
        if hand is None:
            raise RuntimeError(f"no O6 on {side}")
        q100 = sdk100_for_grip(int(grip), side=side)
        hand.angle.set_angles(q100)
        print(
            f"[hand] {side} {primitive_name(int(grip))} "
            f"sdk100={[round(x, 1) for x in q100]}",
            flush=True,
        )

    def grip(self, side: str) -> Optional[float]:
        hand = self._hands.get(side)
        if hand is None:
            return None
        angs = angles_from_snapshot(hand.get_snapshot())
        if angs is None:
            try:
                angs = angles_from_snapshot(hand.angle.get_blocking(timeout_ms=500))
            except Exception:
                return None
        if angs is None:
            return None
        return float(classify_o6(angs))

    def close(self) -> None:
        for side, hand in list(self._hands.items()):
            try:
                hand.__exit__(None, None, None)
            except Exception as exc:
                print(f"[hand-ro] close {side}: {exc}")
        self._hands.clear()
