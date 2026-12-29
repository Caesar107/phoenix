"""The measured/commanded joint and camera contract used by the trained policy."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

CONTRACT = json.loads(Path(__file__).with_name("contract.json").read_text())
JOINT_NAMES = CONTRACT["joint_names"]
IMAGE_KEYS = CONTRACT["image_keys"]
PROTOCOL = CONTRACT["protocol"]
STATE_DIM = int(CONTRACT["state_dim"])
ACTION_DIM = int(CONTRACT["action_dim"])
ACTION_HORIZON = int(CONTRACT["action_horizon"])
PROMPT = CONTRACT["prompt"]


def reorder_joints(names, values):
    if len(names) != len(values) or len(set(names)) != len(names):
        raise ValueError("Joint names/positions differ in length or contain duplicate names")
    lookup = dict(zip(names, values))
    missing = [name for name in JOINT_NAMES if name not in lookup]
    if missing:
        raise ValueError("Missing measured joints: " + ", ".join(missing))
    state = np.asarray([lookup[name] for name in JOINT_NAMES], dtype=np.float32)
    if not np.isfinite(state).all():
        raise ValueError("Measured joint state contains NaN/Inf")
    return state


def resize_rgb(rgb):
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Camera must provide HWC uint8 RGB")
    height, width = rgb.shape[:2]
    if not height or not width:
        raise ValueError("Empty image")
    scale = min(224 / height, 224 / width)
    size = (max(1, int(width * scale)), max(1, int(height * scale)))
    image = Image.fromarray(rgb).resize(size, Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (224, 224))
    canvas.paste(image, ((224 - size[0]) // 2, (224 - size[1]) // 2))
    return np.asarray(canvas).copy()


def validate_observation(obs):
    if obs.get("protocol") != PROTOCOL:
        raise ValueError(f"Expected protocol={PROTOCOL}")
    state = np.asarray(obs.get("observation/state"), dtype=np.float32)
    if state.shape != (STATE_DIM,) or not np.isfinite(state).all():
        raise ValueError(f"Expected measured state float32[{STATE_DIM}], got {state.shape}")
    if obs.get("prompt") != PROMPT:
        raise ValueError(f"This checkpoint expects prompt: {PROMPT}")
    for key in IMAGE_KEYS.values():
        value = np.asarray(obs.get(key))
        if value.ndim != 3 or value.shape[-1] != 3 or value.dtype != np.uint8 or min(value.shape[:2]) < 16:
            raise ValueError(f"{key} must be RGB uint8 HWC; the server cover-crops to 256")


def validate_actions(actions):
    actions = np.asarray(actions, dtype=np.float32)
    if actions.ndim == 3 and actions.shape[0] == 1:
        actions = actions[0]
    if actions.shape != (ACTION_HORIZON, ACTION_DIM) or not np.isfinite(actions).all():
        raise ValueError(
            f"Policy must return finite absolute actions[{ACTION_HORIZON},{ACTION_DIM}], got {actions.shape}"
        )
    return actions
