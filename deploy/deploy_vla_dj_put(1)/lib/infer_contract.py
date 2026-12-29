"""Observation / action contract for Phoenix tea dual-arm.

Server: protocol=phoenix_tea_bimanual_joint96, state/action float32[16], horizon 32.
Layout: [L_arm7, L_hand_closure, R_arm7, R_hand_closure].
Hand closure 0=open … 1=closed. Images: waist + left + right, no rot180.
Send the raw RGB frame. The server cover-crops to 256 the same way training did.
Prompt is fixed: prepare tea and a snack.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

_CONTRACT_PATH = Path(__file__).resolve().parents[1] / "joint26" / "contract.json"
CONTRACT = json.loads(_CONTRACT_PATH.read_text())

PROTOCOL = CONTRACT["protocol"]
PROMPT = CONTRACT["prompt"]
PROMPTS = list(CONTRACT["prompts"])
ACTION_DIM = int(CONTRACT["action_dim"])
STATE_DIM = int(CONTRACT["state_dim"])
ACTION_HORIZON = int(CONTRACT["action_horizon"])
IMAGE_SIZE = int(CONTRACT["image_shape"][0])
ROTATE180 = bool(CONTRACT.get("rotate180", False))
JOINT_NAMES = list(CONTRACT["joint_names"])
GROUPS = {k: tuple(v) for k, v in CONTRACT["groups"].items()}
DIM_NAMES = JOINT_NAMES
IMAGE_KEYS = dict(CONTRACT["image_keys"])


def to_policy_image(img: np.ndarray) -> np.ndarray:
    """Pass the camera frame through. The server letterboxes into 256 with black bars."""
    rgb = np.asarray(img)
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError(f"expected HWC RGB, got {rgb.shape}")
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(rgb[..., :3])


def state16(state) -> np.ndarray:
    s = np.asarray(state, dtype=np.float32).reshape(-1)
    if s.size != STATE_DIM:
        raise ValueError(f"state dim {s.size}, need {STATE_DIM}")
    if not np.isfinite(s).all():
        raise ValueError("state contains NaN/Inf")
    return s.astype(np.float32, copy=False)


# Back-compat alias used by older call sites.
state26 = state16


def resolve_prompt(task: str | None = None) -> str:
    """CLI may still say tea/snack; server wants the fixed training sentence."""
    if task is None or task in ("tea", "snack", "tea_snack", "default"):
        return PROMPT
    if task == PROMPT:
        return PROMPT
    raise ValueError(f"prompt must be tea|snack (mapped) or exact server prompt, got {task!r}")


def make_obs(
    head_hwc: np.ndarray,
    left_wrist_hwc: np.ndarray,
    right_wrist_hwc: np.ndarray,
    state,
    *,
    prompt: str | None = None,
    use_wrist: bool = True,
) -> dict:
    """Build a tea-snack16 observation. All three views are required."""
    del use_wrist
    # Training only ever saw gripper bits. Threshold with the same cut the
    # executor uses to command the hand, so proprio stays in {0, 1}.
    from lib.grip import grip_threshold

    proprio = state16(state).copy()
    proprio[7] = np.float32(proprio[7] > grip_threshold("left"))
    proprio[15] = np.float32(proprio[15] > grip_threshold("right"))
    return {
        "protocol": PROTOCOL,
        "observation/image": to_policy_image(head_hwc),
        "observation/wrist_image_left": to_policy_image(left_wrist_hwc),
        "observation/wrist_image_right": to_policy_image(right_wrist_hwc),
        "observation/state": proprio,
        "prompt": resolve_prompt(prompt),
    }


def dummy_obs(
    h: int = IMAGE_SIZE,
    w: int = IMAGE_SIZE,
    *,
    prompt: str | None = None,
) -> dict:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    return make_obs(
        img,
        img.copy(),
        img.copy(),
        np.zeros((STATE_DIM,), dtype=np.float32),
        prompt=prompt,
    )


if __name__ == "__main__":
    obs = dummy_obs()
    print("protocol:", PROTOCOL)
    print("obs keys:", list(obs.keys()))
    print("state:", obs["observation/state"].shape)
    print("action: (horizon, dim) =", (ACTION_HORIZON, ACTION_DIM))
    print("prompt:", obs["prompt"])
