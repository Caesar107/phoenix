"""O6 URDF-radian ↔ linkerbot SDK 0–100, matching linkerhand_hardware.

Source of truth: hand_joint_tables.hpp kO6Joints + radians_to_sdk/sdk_to_radians
(all six joints invert=true; SDK native 0–255, linkerbot set_angles uses 0–100).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

JOINT_SUFFIXES = (
    "thumb_cmc_pitch",
    "thumb_cmc_yaw",
    "index_mcp_pitch",
    "middle_mcp_pitch",
    "ring_mcp_pitch",
    "pinky_mcp_pitch",
)


@dataclass(frozen=True)
class JointSpec:
    name: str
    lower: float
    upper: float
    neutral: float
    invert: bool


# linkerhand_hardware/include/linkerhand_hardware/hand_joint_tables.hpp kO6Joints
O6_SPECS: tuple[JointSpec, ...] = (
    JointSpec("thumb_cmc_pitch", 0.00, 0.58, 0.12, True),
    JointSpec("thumb_cmc_yaw", 0.00, 1.3, 0.00, True),
    JointSpec("index_mcp_pitch", 0.00, 1.60, 0.06, True),
    JointSpec("middle_mcp_pitch", 0.00, 1.60, 0.06, True),
    JointSpec("ring_mcp_pitch", 0.00, 1.60, 0.06, True),
    JointSpec("pinky_mcp_pitch", 0.00, 1.60, 0.06, True),
)


def radians_to_sdk255(radians6) -> np.ndarray:
    r = np.asarray(radians6, dtype=np.float64).reshape(-1)
    if r.size != 6:
        raise ValueError(f"need 6 hand radians, got {r.size}")
    out = np.zeros(6, dtype=np.float64)
    for i, spec in enumerate(O6_SPECS):
        lo, hi = spec.lower, spec.upper
        if not (hi > lo):
            out[i] = 0.0
            continue
        ratio = (float(np.clip(r[i], lo, hi)) - lo) / (hi - lo)
        if spec.invert:
            ratio = 1.0 - ratio
        out[i] = float(np.clip(ratio * 255.0, 0.0, 255.0))
    return out


def sdk255_to_radians(sdk255) -> np.ndarray:
    s = np.asarray(sdk255, dtype=np.float64).reshape(-1)
    if s.size != 6:
        raise ValueError(f"need 6 sdk values, got {s.size}")
    out = np.zeros(6, dtype=np.float32)
    for i, spec in enumerate(O6_SPECS):
        lo, hi = spec.lower, spec.upper
        if not (hi > lo):
            out[i] = lo
            continue
        ratio = float(np.clip(s[i], 0.0, 255.0)) / 255.0
        if spec.invert:
            ratio = 1.0 - ratio
        out[i] = np.float32(lo + ratio * (hi - lo))
    return out


def radians_to_sdk100(radians6) -> list[float]:
    """linkerbot O6Angle.set_angles units."""
    return [float(x) for x in radians_to_sdk255(radians6) * (100.0 / 255.0)]


def sdk100_to_radians(sdk100) -> np.ndarray:
    s = np.asarray(sdk100, dtype=np.float64).reshape(-1)
    return sdk255_to_radians(s * (255.0 / 100.0))


def clamp_radians(radians6) -> np.ndarray:
    r = np.asarray(radians6, dtype=np.float32).reshape(-1)
    if r.size != 6:
        raise ValueError(f"need 6 hand radians, got {r.size}")
    out = np.empty(6, dtype=np.float32)
    for i, spec in enumerate(O6_SPECS):
        out[i] = np.float32(np.clip(r[i], spec.lower, spec.upper))
    return out
