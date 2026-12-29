#!/usr/bin/env python3
"""Read-only health check for the three VLA Orbbec RGB streams.

This tool never imports the robot SDK and never publishes commands.  It checks
the exact camera topics from joint26/site.json, writes the latest raw/model
views, and exits non-zero when the streams are not safe to use for inference.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))

from config import apply_site_env  # noqa: E402
from lib.infer_contract import to_policy_image  # noqa: E402

CAMERAS = ("waist", "left", "right")


def image_rgb(message) -> np.ndarray:
    """Decode a sensor_msgs/Image while honoring its per-row stride."""
    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}
    encoding = (message.encoding or "").lower()
    if encoding not in channels:
        raise ValueError(f"unsupported image encoding: {encoding!r}")
    height = int(message.height)
    width = int(message.width)
    count = channels[encoding]
    step = int(message.step)
    if height <= 0 or width <= 0 or step < width * count:
        raise ValueError(
            f"invalid image geometry {width}x{height} encoding={encoding} step={step}"
        )
    raw = np.frombuffer(message.data, dtype=np.uint8)
    if raw.size < height * step:
        raise ValueError(f"short image buffer: {raw.size} < {height * step}")
    array = raw[: height * step].reshape(height, step)
    array = array[:, : width * count].reshape(height, width, count)
    if count == 1:
        return np.repeat(array, 3, axis=2).copy()
    rgb = array[:, :, :3]
    if encoding in ("bgr8", "bgra8"):
        rgb = rgb[:, :, ::-1]
    return np.ascontiguousarray(rgb)


def header_ns(message) -> int:
    stamp = message.header.stamp
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def write_previews(out_dir: Path, frames: dict[str, np.ndarray]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_tiles = []
    policy_tiles = []
    for name in CAMERAS:
        rgb = frames[name]
        policy = to_policy_image(rgb)
        cv2.imwrite(str(out_dir / f"{name}_raw.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(
            str(out_dir / f"{name}_policy224.png"),
            cv2.cvtColor(policy, cv2.COLOR_RGB2BGR),
        )

        raw_vis = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (320, 240))
        cv2.putText(
            raw_vis,
            name,
            (8, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        raw_tiles.append(raw_vis)
        policy_vis = cv2.cvtColor(policy, cv2.COLOR_RGB2BGR)
        cv2.putText(
            policy_vis,
            name,
            (6, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            1,
        )
        policy_tiles.append(policy_vis)
    cv2.imwrite(str(out_dir / "montage_raw.png"), np.hstack(raw_tiles))
    cv2.imwrite(str(out_dir / "montage_policy224.png"), np.hstack(policy_tiles))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read-only three-camera VLA preflight; never moves the robot"
    )
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--wait-timeout", type=float, default=30.0)
    parser.add_argument("--min-fps", type=float, default=25.0)
    parser.add_argument("--site", type=Path, default=ROOT / "joint26" / "site.json")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.seconds <= 0 or args.wait_timeout <= 0 or args.min_fps <= 0:
        parser.error("seconds, wait-timeout, and min-fps must be positive")

    site = json.loads(args.site.read_text(encoding="utf-8"))
    topics = site["camera_topics"]
    missing_topics = [name for name in CAMERAS if not topics.get(name)]
    if missing_topics:
        raise SystemExit(f"site.json is missing camera topics: {missing_topics}")

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = args.out or ROOT / "_logs" / "camera_preflight" / stamp
    max_age_ms = float(site.get("max_observation_age_ms", 250))
    max_skew_ms = float(site.get("camera_max_skew_ms", 40))

    apply_site_env()
    import os

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    if not rclpy.ok():
        rclpy.init()
    node = Node("vla_camera_preflight_readonly")
    latest: dict[str, dict] = {}
    arrivals: dict[str, list[float]] = {name: [] for name in CAMERAS}
    headers: dict[str, list[int]] = {name: [] for name in CAMERAS}
    errors: dict[str, str] = {}
    latest_skews_ms: list[float] = []
    subscriptions = []

    def callback(name: str):
        def receive(message) -> None:
            try:
                rgb = image_rgb(message)
                now_mono = time.monotonic()
                stamp_value = header_ns(message)
                latest[name] = {
                    "rgb": rgb,
                    "arrival_monotonic": now_mono,
                    "header_ns": stamp_value,
                    "encoding": message.encoding,
                    "step": int(message.step),
                }
                arrivals[name].append(now_mono)
                headers[name].append(stamp_value)
                errors.pop(name, None)
                if all(camera in latest for camera in CAMERAS):
                    values = [latest[camera]["header_ns"] for camera in CAMERAS]
                    if all(value > 0 for value in values):
                        latest_skews_ms.append((max(values) - min(values)) / 1e6)
            except Exception as exc:
                errors[name] = f"{type(exc).__name__}: {exc}"

        return receive

    try:
        for name in CAMERAS:
            subscriptions.append(
                node.create_subscription(Image, topics[name], callback(name), qos_profile_sensor_data)
            )

        print("[camera-preflight] READ ONLY; no robot SDK and no command publishers", flush=True)
        print(
            "[camera-preflight] "
            f"domain={os.environ.get('ROS_DOMAIN_ID')} "
            f"rmw={os.environ.get('RMW_IMPLEMENTATION')} "
            f"discovery={os.environ.get('ROS_AUTOMATIC_DISCOVERY_RANGE')}",
            flush=True,
        )
        for name in CAMERAS:
            print(f"  {name}: {topics[name]}", flush=True)

        wait_deadline = time.monotonic() + args.wait_timeout
        while time.monotonic() < wait_deadline and len(latest) < len(CAMERAS):
            rclpy.spin_once(node, timeout_sec=0.05)
        missing = [name for name in CAMERAS if name not in latest]
        if missing:
            report = {
                "ok": False,
                "reasons": [f"no frames before timeout: {missing}"],
                "errors": errors,
                "topics": topics,
            }
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "report.json").write_text(
                json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
            print(f"[camera-preflight] FAIL report={out_dir / 'report.json'}", flush=True)
            return 2

        for name in CAMERAS:
            arrivals[name].clear()
            headers[name].clear()
        latest_skews_ms.clear()
        sample_deadline = time.monotonic() + args.seconds
        while time.monotonic() < sample_deadline:
            rclpy.spin_once(node, timeout_sec=0.02)

        now_mono = time.monotonic()
        reasons: list[str] = []
        warnings: list[str] = []
        streams: dict[str, dict] = {}
        frames: dict[str, np.ndarray] = {}
        for name in CAMERAS:
            item = latest[name]
            rgb = item["rgb"]
            frames[name] = rgb
            age_ms = (now_mono - item["arrival_monotonic"]) * 1000.0
            deltas = np.diff(arrivals[name]) if len(arrivals[name]) > 1 else np.asarray([])
            fps = float(1.0 / deltas.mean()) if deltas.size else 0.0
            positive_headers = [value for value in headers[name] if value > 0]
            header_deltas = np.diff(positive_headers) / 1e9 if len(positive_headers) > 1 else np.asarray([])
            header_fps = float(1.0 / header_deltas.mean()) if header_deltas.size else 0.0
            duplicate_headers = len(positive_headers) - len(set(positive_headers))
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            streams[name] = {
                "topic": topics[name],
                "shape": list(rgb.shape),
                "encoding": item["encoding"],
                "step": item["step"],
                "frames": len(arrivals[name]),
                "arrival_fps": fps,
                "header_fps": header_fps,
                "arrival_age_ms": age_ms,
                "duplicate_positive_headers": duplicate_headers,
                "rgb_mean": [float(value) for value in rgb.reshape(-1, 3).mean(axis=0)],
                "gray_mean": float(gray.mean()),
                "gray_std": float(gray.std()),
                "black_fraction": float((gray < 5).mean()),
                "white_fraction": float((gray > 250).mean()),
            }
            if fps < args.min_fps:
                reasons.append(f"{name} arrival FPS {fps:.2f} < {args.min_fps:.2f}")
            if age_ms > max_age_ms:
                reasons.append(f"{name} latest frame age {age_ms:.1f} ms > {max_age_ms:.1f} ms")
            if item["header_ns"] <= 0:
                reasons.append(f"{name} has no positive ROS header timestamp")
            if duplicate_headers:
                reasons.append(f"{name} repeated {duplicate_headers} ROS header timestamps")
            if streams[name]["black_fraction"] > 0.95:
                reasons.append(f"{name} is more than 95% black")
            if streams[name]["white_fraction"] > 0.95:
                reasons.append(f"{name} is more than 95% white")
            expected_step = int(rgb.shape[1]) * 3
            if int(item["step"]) != expected_step:
                warnings.append(
                    f"{name} step={item['step']} differs from packed RGB step={expected_step}; decoder handled it"
                )

        latest_header_values = [latest[name]["header_ns"] for name in CAMERAS]
        latest_skew_ms = (
            (max(latest_header_values) - min(latest_header_values)) / 1e6
            if all(value > 0 for value in latest_header_values)
            else None
        )
        skew_p95_ms = percentile(latest_skews_ms, 95)
        if latest_skew_ms is not None and latest_skew_ms > max_skew_ms:
            reasons.append(
                f"latest three-camera header skew {latest_skew_ms:.1f} ms > {max_skew_ms:.1f} ms"
            )
        if skew_p95_ms is not None and skew_p95_ms > max_skew_ms:
            reasons.append(
                f"P95 three-camera header skew {skew_p95_ms:.1f} ms > {max_skew_ms:.1f} ms"
            )
        if errors:
            reasons.append(f"decode/callback errors: {errors}")

        write_previews(out_dir, frames)
        report = {
            "ok": not reasons,
            "sample_seconds": args.seconds,
            "thresholds": {
                "min_fps": args.min_fps,
                "max_observation_age_ms": max_age_ms,
                "camera_max_skew_ms": max_skew_ms,
            },
            "environment": {
                "ROS_DOMAIN_ID": os.environ.get("ROS_DOMAIN_ID"),
                "RMW_IMPLEMENTATION": os.environ.get("RMW_IMPLEMENTATION"),
                "ROS_AUTOMATIC_DISCOVERY_RANGE": os.environ.get(
                    "ROS_AUTOMATIC_DISCOVERY_RANGE"
                ),
            },
            "streams": streams,
            "three_camera_header_skew_ms": {
                "latest": latest_skew_ms,
                "mean": float(np.mean(latest_skews_ms)) if latest_skews_ms else None,
                "p95": skew_p95_ms,
                "max": max(latest_skews_ms) if latest_skews_ms else None,
            },
            "warnings": warnings,
            "reasons": reasons,
            "artifacts": {
                "directory": str(out_dir),
                "raw_montage": str(out_dir / "montage_raw.png"),
                "policy_montage": str(out_dir / "montage_policy224.png"),
            },
        }
        (out_dir / "report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
        verdict = "PASS" if report["ok"] else "FAIL"
        print(f"[camera-preflight] {verdict} artifacts={out_dir}", flush=True)
        return 0 if report["ok"] else 2
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
