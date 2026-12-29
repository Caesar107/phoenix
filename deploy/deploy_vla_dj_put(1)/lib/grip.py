"""O6 hand from policy closure 0=open … 1=closed.

不做插值：closure < 阈值 → ready；≥ 阈值 → 直接发 close 最终手势。
"""

from __future__ import annotations

import numpy as np

from lib.hand_o6_radian import sdk255_to_radians

GRIP_OPEN = 0.0
GRIP_CLOSED = 1.0
# closure > GRIP_THRESHOLD → close；闭合后必须 < GRIP_RELEASE_THRESHOLD 才允许松开（迟滞）
GRIP_THRESHOLD = 0.1
# 右手：closure > 0.05 才闭合
RIGHT_GRIP_THRESHOLD = 0.1
GRIP_RELEASE_THRESHOLD = 0.03
# "binary"=阈值二值吸附(默认：要么 ready 要么完全 close) | "continuous"=按 closure 连续插值
import os as _os
GRIP_MODE = _os.environ.get("GRIP_MODE", "binary")
# 首次闭合后，连续 N 个 chunk 内忽略松开，强制保持 close
HOLD_AFTER_CLOSE_CHUNKS = 3
OPEN_PRIMITIVE = "ready_pose"
CLOSED_PRIMITIVE = "close"
HAND_MODEL = "o6"

# hw255: [thumb_flex, thumb_abd, index, middle, ring, pinky]
# left: ready 255,0,101,101,101,111 (食指/中指/无名指101，小指111) / close 254,125,0×4
# right: ready 255,0,121,121,121,121 (拇指侧摆 0，四指都 121) / close 254,214,0×4
#        (119 = training right_open yaw 0.6933 rad)
#   实测(腰相机 A/B): yaw=0 → 拇指朝下(与左手镜像); yaw=125 → 拇指上翘(错)。
#   训练标定 right-open yaw≈0.693 rad(hw119)不参与 state(closure 只用 4 个屈曲关节)。
# 实际发给手的 ready；想单独调 ready 就改这里。
_READY_HW = {
    "left": np.asarray([255.0, 0.0, 101.0, 101.0, 101.0, 111.0], dtype=np.float32),
    "right": np.asarray([255.0, 0.0, 140.0, 140.0, 140.0, 140.0], dtype=np.float32),
}
# closure 读数归一化用的“张开”端点（训练标定 81），与命令用的 ready 解耦：
# ready 改动时，送给策略的 state closure 口径不变。
_OPEN_HW = {
    "left": np.asarray([255.0, 0.0, 81.0, 81.0, 81.0, 81.0], dtype=np.float32),
    "right": np.asarray([255.0, 119.0, 81.0, 81.0, 81.0, 81.0], dtype=np.float32),
}
_CLOSED_HW = {
    "left": np.asarray([254.0, 125.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
    "right": np.asarray([254.0, 214.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
}


def clamp_closure(value: float) -> float:
    return float(np.clip(float(value), 0.0, 1.0))


def grip_threshold(side: str = "left") -> float:
    return RIGHT_GRIP_THRESHOLD if side == "right" else GRIP_THRESHOLD


def binary_grip(value: float, side: str = "left") -> int:
    """closure > 阈值 → close；否则 open。左手 0.4，右手 >0。"""
    return 1 if float(value) > grip_threshold(side) else 0


def primitive_name(grip: int) -> str:
    """Back-compat: return the O6 primitive name for a discrete grip value."""
    return CLOSED_PRIMITIVE if int(grip) else OPEN_PRIMITIVE


class GripHoldLock:
    """抓取后若干 chunk 内禁止松开。

    首次 binary close 时锁定 HOLD_AFTER_CLOSE_CHUNKS 个 chunk（含当次），
    期间 filter 一律返回 closed；每 chunk 结束调用 end_chunk() 递减。
    """

    def __init__(self, hold_chunks: int = HOLD_AFTER_CLOSE_CHUNKS) -> None:
        self.hold_chunks = max(int(hold_chunks), 0)
        self.enabled = GRIP_MODE != "continuous"
        self._remain: dict[str, int] = {}
        self._latched: dict[str, bool] = {}

    def filter_closure(self, side: str, closure: float) -> float:
        """迟滞判决：>0.4 闭合；闭合后只有 <0.03 才松开；中间区保持上一状态。"""
        remain = self._remain.get(side, 0)
        if remain > 0:
            self._latched[side] = True
            return GRIP_CLOSED
        if self._latched.get(side, False):
            # 已闭合：必须跌破释放阈值才松手
            if float(closure) < GRIP_RELEASE_THRESHOLD:
                self._latched[side] = False
                return GRIP_OPEN
            return GRIP_CLOSED
        if bool(binary_grip(closure, side)):
            self._latched[side] = True
            if self.hold_chunks > 0:
                self._remain[side] = self.hold_chunks
            return GRIP_CLOSED
        return GRIP_OPEN

    def end_chunk(self) -> None:
        for side, n in list(self._remain.items()):
            if n > 0:
                self._remain[side] = n - 1

    def remaining(self, side: str) -> int:
        return int(self._remain.get(side, 0))


def pose_hw255_for_closure(closure: float, side: str = "left") -> np.ndarray:
    """GRIP_MODE=continuous 时按 closure 线性插值；binary 时二值吸附。"""
    opened = _READY_HW.get(side, _READY_HW["left"])
    closed = _CLOSED_HW.get(side, _CLOSED_HW["left"])
    if GRIP_MODE == "continuous":
        t = clamp_closure(closure)
        return (opened + (closed - opened) * t).astype(np.float32)
    if binary_grip(closure, side):
        return closed.copy()
    return opened.copy()


def radians_for_closure(closure: float, side: str = "left") -> np.ndarray:
    return sdk255_to_radians(pose_hw255_for_closure(closure, side=side))


def sdk100_for_closure(closure: float, side: str = "left") -> list[float]:
    hw = pose_hw255_for_closure(closure, side=side)
    return [float(np.clip(x * 100.0 / 255.0, 0.0, 100.0)) for x in hw]


def pose_for_grip(grip: int, side: str = "left") -> np.ndarray:
    """Back-compat: discrete 0/1 → hw255."""
    return pose_hw255_for_closure(1.0 if int(grip) else 0.0, side=side)


def sdk100_for_grip(grip: int, side: str = "left") -> list[float]:
    return sdk100_for_closure(1.0 if int(grip) else 0.0, side=side)


def closure_from_sdk100(angles6: list[float] | np.ndarray, side: str = "left") -> float:
    """与训练口径一致：只取 4 个屈曲关节(索引 2..5)，按标定端点归一化后取均值。

    对齐 openpi `HandClosureMapping.closure()`：
        mean_i ( q_i - open_i ) / ( closed_i - open_i )
    拇指 pitch / yaw 不参与（训练时同样排除）。
    """
    a = np.asarray(angles6, dtype=np.float32).reshape(-1)
    if a.size != 6:
        return 0.0
    hw = np.clip(a * 255.0 / 100.0, 0.0, 255.0)
    open_hw = _OPEN_HW.get(side, _OPEN_HW["left"])
    closed_hw = _CLOSED_HW.get(side, _CLOSED_HW["left"])
    num = hw[2:] - open_hw[2:]
    den = closed_hw[2:] - open_hw[2:]
    if np.any(np.abs(den) < 1e-6):
        return 0.0
    return clamp_closure(float(np.mean(num / den)))


def classify_o6(angles6: list[float] | np.ndarray, side: str = "left") -> int:
    return binary_grip(closure_from_sdk100(angles6, side=side), side)


def classify_sdk(angles: list[float] | np.ndarray, side: str = "left") -> int:
    a = np.asarray(angles, dtype=np.float32).reshape(-1)
    if a.size == 6:
        return classify_o6(a, side=side)
    return 0


def angles_from_snapshot(snap) -> list[float] | None:
    if snap is None:
        return None
    ang = getattr(snap, "angle", None)
    if ang is None:
        ang = getattr(snap, "angles", None)
    inner = getattr(ang, "angles", None)
    if inner is not None:
        ang = inner
    if ang is None:
        return None
    if hasattr(ang, "to_list"):
        return [float(v) for v in ang.to_list()]
    try:
        return [float(v) for v in list(ang)]
    except TypeError:
        return None


def describe_o6(side: str = "left") -> str:
    o = [int(round(x)) for x in _READY_HW[side]]
    t = [int(round(x)) for x in _CLOSED_HW[side]]
    return f"O6 {side} closure 0=open hw={o}  1=closed hw={t}"
