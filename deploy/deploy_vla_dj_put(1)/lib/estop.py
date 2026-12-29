"""Ctrl+C / SIGTERM 软件急停。没有硬件按钮时靠这个。

信号处理函数里立刻停止所有已挂接的机械臂并断电。O6 手保持当前手形，
不主动松开。run.py 会分别挂接左右臂和双手。
"""

from __future__ import annotations

import signal
from typing import Any


class Estop:
    def __init__(self) -> None:
        self.arm = None
        self.arms: list[Any] = []
        self.hand = None
        self.rt_con = None
        self.tripped = False

    def attach_arm(self, arm: Any) -> None:
        """Cobot_7 or ReadOnlyArms (uses .left). Pass None to clear."""
        if arm is None:
            self.arm = None
            self.arms.clear()
            return
        a = getattr(arm, "left", arm)
        self.arm = a
        if a is not None and a not in self.arms:
            self.arms.append(a)

    def attach_hand(self, hand: Any) -> None:
        self.hand = hand

    def attach_rt(self, rt_con: Any) -> None:
        self.rt_con = rt_con

    def trip(self, why: str = "Ctrl+C") -> None:
        if self.tripped:
            return
        self.tripped = True
        print(f"\n[急停] {why}：立即停臂断电，手停在当前手形", flush=True)
        rt_con = self.rt_con
        self.rt_con = None
        if rt_con is not None:
            try:
                rt_con.stopLoop()
            except Exception:
                pass
            try:
                rt_con.stopMove()
            except Exception:
                pass
        arms = [a for a in self.arms if a is not None] or (
            [self.arm] if self.arm is not None else []
        )
        for arm in arms:
            try:
                ec: dict = {}
                arm.stop(ec)
            except Exception as exc:
                print(f"  arm.stop 失败: {exc}", flush=True)
            try:
                from rokae.xCoreSDK_python import OperateMode

                ec = {}
                arm.setPowerState(False, ec)
                arm.setOperateMode(OperateMode.manual, ec)
            except Exception as exc:
                print(f"  臂断电失败: {exc}", flush=True)
        hand = self.hand
        if hand is not None:
            try:
                if hasattr(hand, "estop_hold"):
                    hand.estop_hold()
                elif hasattr(hand, "speed"):
                    hand.speed.set_speeds([0.0] * 6)
            except Exception:
                pass

    def install(self) -> None:
        def _handler(signum, _frame):
            name = "Ctrl+C" if signum == signal.SIGINT else f"SIGTERM({signum})"
            self.trip(name)
            raise KeyboardInterrupt

        signal.signal(signal.SIGINT, _handler)
        signal.signal(signal.SIGTERM, _handler)


ESTOP = Estop()
