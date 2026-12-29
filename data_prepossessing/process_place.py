"""Process one meituan_place episode for the same Joint96 package as meituan pick.

Shared with pick: Gaussian smoothing, video-time interpolation, O6 hand
binarization (low finger value is open), and static-run removal.

Place-specific, and different from pick:
  - a leading closed grasp is the object being placed, so it is kept
  - drop the prefix until the wrist has finished the ~90 deg roll and the
    camera is upright. An empty-hand grasp during that rolled prefix is cut
  - after release, keep the open hand until it is clear of the bag, and stop
    before the wrist flips the camera off the shelf
"""
import numpy as np
from scipy.ndimage import binary_dilation, label, median_filter

from process_episode import CFG, Reject, continuous_quat, interp, smooth

ROLL_J6 = 0.48          # wrist joint below this is the sideways recording pose
FACE_J6 = 1.00          # upright place pose is above this
SETTLE_SPEED = 0.40     # rad/s, initial roll is finished once slower than this
SETTLE_FRAMES = 8
# 2.0 s after release. The label flips at release, but the wrist camera still
# looks like a grasp for about 15 frames. By ~45 frames the hand is open and
# the bag is standing. 60 frames is longer than the 32-frame action chunk, so
# training sees a full open-hand window. The long retreat after that is dropped.
OPEN_TAIL = 60
FLIP_HOLD = 8           # wrist has left the upright place pose
MIN_HOLD_FRAMES = 8
MIN_OPEN_FRAMES = 4


def _runs(mask):
    lab, n = label(mask)
    out = []
    for i in range(1, n + 1):
        idx = np.where(lab == i)[0]
        out.append((int(idx[0]), int(idx[-1])))
    return out


def release_flip(j6, release):
    """First frame after release where the wrist stays off the upright pose."""
    n = len(j6)
    last = n - FLIP_HOLD
    for i in range(release + 1, last + 1):
        if np.all(j6[i:i + FLIP_HOLD] < FACE_J6):
            return i
    return None


def place_window(j6, closed, fps):
    """Return inclusive video-frame bounds [start, end] for the place itself."""
    n = len(j6)
    speed = np.abs(np.gradient(j6, 1.0 / fps))
    release = None
    for a, b in _runs(closed):
        if b - a + 1 < MIN_HOLD_FRAMES:
            continue
        open_start = b + 1
        if open_start >= n:
            break
        open_end = open_start
        while open_end + 1 < n and not closed[open_end + 1]:
            open_end += 1
        if open_end - open_start + 1 >= MIN_OPEN_FRAMES or open_end == n - 1:
            release = open_start
            break
    if release is None:
        raise Reject("no_release")

    rolled = np.zeros(n, bool)
    rolled[:release] = j6[:release] < ROLL_J6
    start = 0
    rolled_prefix = False
    if rolled.any() and _runs(rolled)[0][1] - _runs(rolled)[0][0] + 1 >= 6:
        rolled_prefix = True
        last_roll = int(np.where(rolled)[0][-1])
        start = None
        for i in range(last_roll + 1, release):
            if j6[i] < FACE_J6:
                continue
            tail = speed[i:min(release, i + SETTLE_FRAMES)]
            if len(tail) < SETTLE_FRAMES or np.any(tail > SETTLE_SPEED):
                continue
            start = i
            break
        if start is None:
            raise Reject("roll_not_settled")
    elif not closed[0]:
        # Open hand at an already upright start is the same mistaken grasp.
        held = np.where(closed[:release])[0]
        if len(held) == 0:
            raise Reject("never_holds")
        start = int(held[0])

    if not closed[start]:
        held = np.where(closed[start:release])[0]
        if len(held) == 0:
            raise Reject("open_at_place_start")
        start = start + int(held[0])
    end = min(n - 1, release + OPEN_TAIL)
    flip = release_flip(j6, release)
    if flip is not None:
        end = min(end, flip - 1)
    if end < release + MIN_OPEN_FRAMES - 1:
        raise Reject("open_tail_too_short")
    if end - start + 1 < 2:
        raise Reject("empty_place_window")
    return start, end, release, rolled_prefix, flip


def process_place(raw_npz, cfg=CFG):
    d = np.load(raw_npz, allow_pickle=True)
    for key in ("vid_t", "arm_t", "arm_q", "hand_t", "hand_q", "ee_t", "ee_p"):
        if key not in d.files or len(d[key]) < 2:
            raise Reject(f"missing_{key}")
    if d["arm_q"].ndim != 2 or d["arm_q"].shape[1] != 6 or d["hand_q"].ndim != 2 or d["hand_q"].shape[1] != 6:
        raise Reject("joint_width")
    if not (np.isfinite(d["arm_q"]).all() and np.isfinite(d["hand_q"]).all() and np.isfinite(d["ee_p"]).all()):
        raise Reject("nonfinite")
    tv = d["vid_t"]
    ta, th = d["arm_t"], d["hand_t"]

    q_s100 = smooth(d["arm_q"], cfg["arm_sigma_s"])
    q_v = interp(ta, q_s100, tv)

    hand_raw_v = interp(th, d["hand_q"], tv)
    finger = np.asarray(d["hand_q"])[:, 2]
    lo_f, hi_f = np.percentile(finger, [5, 95])
    if hi_f - lo_f < 0.2:
        raise Reject("hand_span")
    if lo_f > 0.55:
        raise Reject("open_pose_not_low")
    lo = np.percentile(d["hand_q"], 5.0, axis=0)
    dist = np.abs(hand_raw_v - lo).max(1)
    closed_raw = dist > cfg["open_tol"]
    # A finger resting on the open threshold can chatter for a few frames at release.
    closed = median_filter(closed_raw.astype(np.float32), size=5, mode="nearest") >= 0.5

    arm_speed = np.linalg.norm(np.gradient(q_s100, 0.01, axis=0), axis=1)
    hand_s100 = smooth(d["hand_q"], cfg["hand_sigma_s"])
    hand_speed = np.linalg.norm(np.gradient(hand_s100, 0.01, axis=0), axis=1)
    sa = interp(ta, arm_speed, tv)
    sh = interp(th, hand_speed, tv)
    moving = (sa > cfg["arm_speed_thr"]) | (sh > cfg["hand_speed_thr"])
    near = binary_dilation(moving, structure=np.ones(2 * cfg["motion_margin"] + 1, bool))
    keep = near.copy()
    lab, nlab = label(~near)
    removed_runs = []
    for i in range(1, nlab + 1):
        idx = np.where(lab == i)[0]
        if len(idx) >= cfg["min_static_frames"]:
            keep[idx] = False
            removed_runs.append((int(idx[0]), int(idx[-1])))

    start, end, release, rolled_prefix, flip = place_window(q_v[:, 5], closed, cfg["fps"])
    # After the release the task does not re-grasp. One episode's pinky rests
    # exactly on the 0.05 open threshold, so the median filter labels the open
    # hand closed. Keep the label open through the retained tail.
    closed = closed.copy()
    closed[release:] = False
    in_window = np.zeros(len(tv), bool)
    in_window[start:end + 1] = True
    K = np.where(keep & in_window)[0]
    # A still open hand after release is the release demonstration. Static
    # removal would otherwise delete it and leave the clip looking like a grasp.
    tail = np.arange(release, end + 1)
    K = np.unique(np.concatenate([K, tail])) if len(K) else tail
    K = K[(K >= start) & (K <= end)]
    if len(K) == 0:
        raise Reject("empty_after_static")

    qk = q_v[K]
    g = closed[K].astype(np.float32)
    return dict(
        K=K, qk=qk, g=g, q_v=q_v, closed=closed, start=int(start), end=int(end),
        release=int(release), rolled_prefix=bool(rolled_prefix),
        flip=None if flip is None else int(flip),
        removed_runs=removed_runs, open_pose=lo,
    )
