"""LB-DC-0008 Orbbec RGB frames for the VLA client.

The current station uses waist + left wrist + right wrist, all without 180°
rotation.  Canonical topics and thresholds live in joint26/site.json.  The
fallback topic aliases below are legacy compatibility only; production should
use the canonical clawbot_cam_* topics.
"""

from __future__ import annotations

import threading
import time
from typing import Optional

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image

# This station: waist Gemini 335L is the VLA head. Wrists are clawbot_cam_left/right.
HEAD_TOPICS = (
    "/clawbot_cam_waist/color/image_raw",
    "/clawbot_cam_head/color/image_raw",
)
LEFT_TOPICS = (
    "/clawbot_cam_left/color/image_raw",
    "/clawbot_cam_waist_left/left_color/image_raw",
    "/clawbot_cam_waist_left/color/image_raw",
)
RIGHT_TOPICS = (
    "/clawbot_cam_right/color/image_raw",
    "/clawbot_cam_waist_right/left_color/image_raw",
    "/clawbot_cam_waist_right/color/image_raw",
)


def _msg_to_rgb(msg: Image) -> np.ndarray:
    h, w = int(msg.height), int(msg.width)
    enc = (msg.encoding or "").lower()
    if enc == "rgb8":
        return np.frombuffer(msg.data, dtype=np.uint8).reshape(h, w, 3).copy()
    if enc == "bgr8":
        bgr = np.frombuffer(msg.data, dtype=np.uint8).reshape(h, w, 3)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if enc in ("rgba8", "bgra8"):
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(h, w, 4)
        code = cv2.COLOR_RGBA2RGB if enc == "rgba8" else cv2.COLOR_BGRA2RGB
        return cv2.cvtColor(arr, code)
    if enc in ("mono8", "8uc1"):
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(h, w)
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    raise ValueError(f"unsupported encoding {msg.encoding!r}")


class OrbbecVLACameras:
    """Latest RGB frames for head, and optionally left/right wrist."""

    def __init__(self, head_rot180: bool = True, use_wrist: bool = False) -> None:
        self.head_rot180 = head_rot180
        self.use_wrist = use_wrist
        self._lock = threading.Lock()
        self._rgb: dict[str, np.ndarray] = {}
        self._stamp: dict[str, float] = {}
        self._topic: dict[str, str] = {}
        if not rclpy.ok():
            rclpy.init()
        self._node = Node("vla_dj_put_cameras")
        qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
        )
        self._subs = []
        streams = [("head", HEAD_TOPICS)]
        if use_wrist:
            streams.extend((("left", LEFT_TOPICS), ("right", RIGHT_TOPICS)))
        for key, topics in streams:
            for topic in topics:
                sub = self._node.create_subscription(
                    Image, topic, self._make_cb(key, topic), qos
                )
                self._subs.append(sub)
        self._spin_stop = threading.Event()
        self._spin_th = threading.Thread(target=self._spin, daemon=True)
        self._spin_th.start()

    def _make_cb(self, key: str, topic: str):
        def _cb(msg: Image) -> None:
            rgb = _msg_to_rgb(msg)
            if key == "head" and self.head_rot180:
                rgb = cv2.rotate(rgb, cv2.ROTATE_180)
            with self._lock:
                self._rgb[key] = rgb
                self._stamp[key] = time.time()
                self._topic[key] = topic

        return _cb

    def _spin(self) -> None:
        while not self._spin_stop.is_set() and rclpy.ok():
            rclpy.spin_once(self._node, timeout_sec=0.05)

    def required_keys(self) -> tuple[str, ...]:
        # joint26 needs waist + both wrists; head-only is legacy left8.
        return ("head", "left", "right") if self.use_wrist else ("head",)

    def wait(self, keys: tuple[str, ...] | None = None, timeout: float = 20.0) -> None:
        if keys is None:
            keys = self.required_keys()
        deadline = time.time() + timeout
        missing = list(keys)
        while time.time() < deadline:
            with self._lock:
                missing = [k for k in keys if k not in self._rgb]
            if not missing:
                return
            time.sleep(0.05)
        raise TimeoutError(
            f"no frames for {missing} after {timeout}s. "
            "Start cameras: bash scripts/start_cameras.sh "
            "(see README; needs system Orbbec/ROS). Right wrist often unplugged."
        )

    def snapshot(self) -> dict[str, np.ndarray]:
        with self._lock:
            out = {k: v.copy() for k, v in self._rgb.items()}
        if "left" not in out:
            out["left"] = placeholder_rgb()
        if "right" not in out:
            out["right"] = placeholder_rgb(like=out.get("left"))
        return out

    def status(self) -> str:
        now = time.time()
        with self._lock:
            parts = []
            for k in ("head", "left", "right"):
                if k not in self._rgb:
                    parts.append(f"{k}=NONE")
                    continue
                h, w = self._rgb[k].shape[:2]
                age = now - self._stamp[k]
                parts.append(f"{k}={w}x{h} {age:.2f}s {self._topic.get(k, '')}")
        return " ".join(parts)

    def close(self) -> None:
        self._spin_stop.set()
        self._spin_th.join(timeout=1.0)
        try:
            self._node.destroy_node()
        except Exception:
            pass


def placeholder_rgb(like: Optional[np.ndarray] = None, h: int = 480, w: int = 640) -> np.ndarray:
    if like is not None:
        h, w = like.shape[:2]
    img = np.zeros((h, w, 3), dtype=np.uint8)
    cv2.putText(img, "NO CAMERA", (20, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
    return img
