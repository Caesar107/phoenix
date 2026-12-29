"""Clean one rokae dual-arm episode onto a shared camera timeline.

Both arms are 7-dof and those joints are kept. Each O6 hand is reduced to one
bit, the same way as the single-arm pipeline: 0 is open, 1 is closed. The 12
finger joints are not returned and must not be trained on.
A frame is static only when both arms and both hands are still.
"""
import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter1d, label

CFG = dict(
    arm_sigma_s=0.04,
    hand_sigma_s=0.02,
    arm_speed_thr=0.03,
    hand_speed_thr=0.05,
    motion_margin=5,
    min_static_frames=6,
    open_tol=0.05,
    sync_max_s=0.05,
)
LEFT_HAND = slice(0, 6)
RIGHT_HAND = slice(6, 12)
LEFT_ARM = slice(12, 19)
RIGHT_ARM = slice(19, 26)


class Reject(Exception):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def smooth(values, sigma_s, rate):
    dt = np.diff(np.asarray(rate))
    step = float(np.median(dt)) if len(dt) else 0.01
    step = min(max(step, 1e-3), 0.05)
    return gaussian_filter1d(values, sigma_s / step, axis=0, mode="nearest")


def interp(t_src, values, t_dst):
    values = np.asarray(values)
    if values.ndim == 1:
        return np.interp(t_dst, t_src, values)
    return np.stack([np.interp(t_dst, t_src, values[:, i]) for i in range(values.shape[1])], axis=1)


def _nearest(times, query, limit):
    idx = np.searchsorted(times, query, side="right") - 1
    idx = np.clip(idx, 0, len(times) - 1)
    nxt = np.clip(idx + 1, 0, len(times) - 1)
    pick_next = np.abs(times[nxt] - query) < np.abs(times[idx] - query)
    idx = np.where(pick_next, nxt, idx)
    ok = np.abs(times[idx] - query) <= limit
    return idx, ok


def sync_cameras(streams, limit):
    """Use the waist clock. Drop ticks the wrist cameras cannot match."""
    waist_t = streams["waist"]
    left_i, left_ok = _nearest(streams["left"], waist_t, limit)
    right_i, right_ok = _nearest(streams["right"], waist_t, limit)
    keep = left_ok & right_ok
    if int(keep.sum()) < 2:
        raise Reject("camera_sync")
    return {
        "waist": np.flatnonzero(keep),
        "left": left_i[keep],
        "right": right_i[keep],
        "t": waist_t[keep],
    }


def _progress(text):
    key = "progress="
    i = text.find(key)
    if i < 0:
        return None
    try:
        return float(text[i + len(key):].split("|", 1)[0])
    except ValueError:
        return None


def _gripper(hand_on_video, hand_native):
    """Collapse the hand to one bit from the index finger. 0 = open, 1 = closed.

    Thumb yaw moves while the grasp stays open, so a whole-hand distance
    never reads as open. This Rokae O6 index opens near 1.09 and closes
    near 1.6. The other five joints are not part of the label.
    """
    finger_native = np.asarray(hand_native)[:, 2]
    lo_f, hi_f = np.percentile(finger_native, [5, 95])
    if hi_f - lo_f < 0.2:
        raise Reject("hand_span")
    finger = np.asarray(hand_on_video)[:, 2]
    closed = (np.abs(finger - lo_f) > CFG["open_tol"]).astype(np.float32)
    return closed


def polarity_reason(hand_q, hand_t, statuses):
    """Check that a closing gesture moves the finger from low (open) to high."""
    if not statuses:
        return None
    finger = np.asarray(hand_q)[:, 2]
    lo, hi = np.percentile(finger, [5, 95])
    if hi - lo < 0.2:
        return "hand_span"
    mid = 0.5 * (lo + hi)
    st_t = np.asarray([t for t, _s in statuses], dtype=np.float64)
    st_s = [s for _t, s in statuses]
    which = np.searchsorted(st_t, hand_t, side="right") - 1
    holding, ready = [], []
    close_early, close_late = [], []
    for i, k in enumerate(which):
        if k < 0:
            continue
        text = st_s[k]
        if "grasp=holding" in text or "grasp=closing" in text:
            holding.append(finger[i])
        if "grasp=ready" in text or "grasp=approaching" in text:
            ready.append(finger[i])
        if "named_pose:close" in text:
            prog = _progress(text)
            if prog is None:
                continue
            if prog <= 0.25:
                close_early.append(finger[i])
            elif prog >= 0.75:
                close_late.append(finger[i])
    if holding and float(np.median(holding)) < mid:
        return "polarity_holding_on_low"
    if ready and float(np.median(ready)) > mid:
        return "polarity_ready_on_high"
    if close_early and float(np.median(close_early)) > mid:
        return "polarity_close_start_high"
    if close_late and float(np.median(close_late)) < mid:
        return "polarity_close_end_low"
    return None


def process(joint_t, joint_q, t_vid, cfg):
    joint_t = np.asarray(joint_t, dtype=np.float64)
    joint_q = np.asarray(joint_q, dtype=np.float64)
    t_vid = np.asarray(t_vid, dtype=np.float64)
    if joint_q.ndim != 2 or joint_q.shape[1] != 26 or len(joint_t) < 2 or len(t_vid) < 2:
        raise Reject("joint_width")
    if not np.isfinite(joint_q).all():
        raise Reject("nonfinite")
    order = np.argsort(joint_t)
    joint_t = joint_t[order]
    joint_q = joint_q[order]
    arm = np.concatenate([joint_q[:, LEFT_ARM], joint_q[:, RIGHT_ARM]], axis=1)
    hands = {
        "left": joint_q[:, LEFT_HAND],
        "right": joint_q[:, RIGHT_HAND],
    }
    arm_s = smooth(arm, cfg["arm_sigma_s"], joint_t)
    arm_v = interp(joint_t, arm_s, t_vid)
    closed = []
    speeds = []
    arm_speed = np.linalg.norm(np.gradient(arm_s, joint_t, axis=0), axis=1)
    speeds.append(interp(joint_t, arm_speed, t_vid) > cfg["arm_speed_thr"])
    for hand in hands.values():
        hand_s = smooth(hand, cfg["hand_sigma_s"], joint_t)
        hand_v = interp(joint_t, hand, t_vid)
        closed.append(_gripper(hand_v, hand))
        hand_speed = np.linalg.norm(np.gradient(hand_s, joint_t, axis=0), axis=1)
        speeds.append(interp(joint_t, hand_speed, t_vid) > cfg["hand_speed_thr"])
    grip = np.stack(closed, axis=1)
    moving = np.logical_or.reduce(speeds)
    near = binary_dilation(moving, structure=np.ones(2 * cfg["motion_margin"] + 1, bool))
    keep = near.copy()
    lab, n = label(~near)
    removed = []
    for i in range(1, n + 1):
        idx = np.flatnonzero(lab == i)
        if len(idx) >= cfg["min_static_frames"]:
            keep[idx] = False
            removed.append((int(idx[0]), int(idx[-1])))
    kept = np.flatnonzero(keep)
    open_kept = np.flatnonzero((grip[kept, 0] < 0.5) & (grip[kept, 1] < 0.5))
    if len(open_kept) == 0:
        raise Reject("never_opens")
    kept = kept[open_kept[0]:]
    return {
        "K": kept,
        "q": arm_v[kept].astype(np.float32),
        "grip": grip[kept].astype(np.float32),
        "dropped_leading_closed": int(open_kept[0]),
        "removed_runs": removed,
    }
