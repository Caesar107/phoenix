"""Extract one rokae dual-arm episode: 26-dof joint state and three HEVC cameras.

Cameras are left wrist, waist, and right wrist. Each camera keeps its own
header timestamps so later alignment does not assume a shared frame index.
"""
import json
from pathlib import Path

import numpy as np

from mcap_lite import Decoder, Mcap

CAMERAS = {
    "left": "/clawbot_cam_left/color/image_raw/ffmpeg",
    "waist": "/clawbot_cam_waist/color/image_raw/ffmpeg",
    "right": "/clawbot_cam_right/color/image_raw/ffmpeg",
}
JOINT_TOPIC = "/joint_states"
GESTURE_TOPICS = {
    "left": "/left_hand/gesture_status",
    "right": "/right_hand/gesture_status",
}
JOINT_NAMES = (
    "l_hand_thumb_cmc_pitch", "l_hand_thumb_cmc_yaw", "l_hand_index_mcp_pitch",
    "l_hand_middle_mcp_pitch", "l_hand_ring_mcp_pitch", "l_hand_pinky_mcp_pitch",
    "r_hand_thumb_cmc_pitch", "r_hand_thumb_cmc_yaw", "r_hand_index_mcp_pitch",
    "r_hand_middle_mcp_pitch", "r_hand_ring_mcp_pitch", "r_hand_pinky_mcp_pitch",
    "l_joint_1", "l_joint_2", "l_joint_3", "l_joint_4", "l_joint_5", "l_joint_6", "l_joint_7",
    "r_joint_1", "r_joint_2", "r_joint_3", "r_joint_4", "r_joint_5", "r_joint_6", "r_joint_7",
)


def stamp(header):
    tick = header["stamp"]
    return tick["sec"] + tick["nanosec"] * 1e-9


def _irap(data):
    i = 0
    while True:
        j = data.find(b"\x00\x00\x01", i)
        if j < 0 or j + 3 >= len(data):
            return False
        if (data[j + 3] >> 1) in (19, 20, 21):
            return True
        i = j + 3


def collect(mcap_path, out_dir, tag):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reader = Mcap(mcap_path)
    topics = [JOINT_TOPIC, *CAMERAS.values(), *GESTURE_TOPICS.values()]
    decoders = {topic: Decoder(reader, topic) for topic in topics}
    joint_t, joint_q = [], []
    camera = {name: {"t": [], "blob": bytearray(), "key": None} for name in CAMERAS}
    gestures = {name: [] for name in GESTURE_TOPICS}
    camera_of = {topic: name for name, topic in CAMERAS.items()}
    gesture_of = {topic: name for name, topic in GESTURE_TOPICS.items()}
    for topic, log_t, payload in reader.messages(topics):
        try:
            decoded = decoders[topic](payload)
        except Exception:
            continue
        if topic == JOINT_TOPIC:
            names = tuple(decoded["name"])
            if names != JOINT_NAMES:
                raise ValueError(f"unexpected joint names: {names}")
            joint_t.append(stamp(decoded["header"]))
            joint_q.append(np.asarray(decoded["position"], dtype=np.float64))
        elif topic in camera_of:
            name = camera_of[topic]
            data = decoded["data"]
            if not isinstance(data, (bytes, bytearray)):
                data = bytes(data)
            slot = camera[name]
            if slot["key"] is None and _irap(data):
                slot["key"] = len(slot["t"])
            slot["t"].append(stamp(decoded["header"]))
            slot["blob"] += data
        elif topic in gesture_of:
            gestures[gesture_of[topic]].append((log_t * 1e-9, decoded["data"]))
    if len(joint_t) < 2:
        raise ValueError("missing_joint_states")
    arrays = {
        "joint_t": np.asarray(joint_t, dtype=np.float64),
        "joint_q": np.stack(joint_q),
    }
    np.savez(out_dir / f"{tag}_raw.npz", **arrays)
    meta = {}
    for name, slot in camera.items():
        if slot["key"] is None:
            raise ValueError(f"no_keyframe_{name}")
        (out_dir / f"{tag}_{name}.h265").write_bytes(bytes(slot["blob"]))
        np.save(out_dir / f"{tag}_{name}_t.npy", np.asarray(slot["t"], dtype=np.float64))
        meta[name] = {"packets": len(slot["t"]), "key": int(slot["key"])}
    (out_dir / f"{tag}_events.json").write_text(json.dumps({"gesture_status": gestures, "cameras": meta}))
    return arrays
