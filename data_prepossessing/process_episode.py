"""Process one meituan_pick/office episode (single wrist camera, RM65 + O6 hand) for Phoenix-style use.

Pipeline (all on the video timeline, 30 fps):
  1. smooth 100 Hz arm joints / EE pose (Gaussian), then interpolate onto video frame timestamps
  2. binarize O6 hand -> gripper_closed01 (0 = open, 1 = anything that is not open)
  3. remove static segments (arm + hand both still) with a small margin around motion
  4. derive Phoenix-style state/action (world delta xyz + local rotvec + gripper) on the kept frames
  5. write processed video (with an info bar), action chart, overview chart, npz
"""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter1d, label
from scipy.spatial.transform import Rotation as Rot

CFG = dict(
    fps=30.0,
    arm_sigma_s=0.04,        # Gaussian smoothing on the 100 Hz joint / EE signals
    hand_sigma_s=0.02,       # light smoothing only for hand speed (static detection)
    arm_speed_thr=0.03,      # rad/s (norm over 6 joints) below this = arm still
    hand_speed_thr=0.05,     # 1/s (norm over hand joints) below this = hand still
    motion_margin=5,         # frames kept around motion so starts/stops are not clipped
    min_static_frames=6,     # a still run shorter than this (0.2 s) is kept
    open_pctl=1.0,           # per-joint low percentile of the hand = the "open" pose
    open_tol=0.05,           # farther than this from the open pose on any joint => closed
)
HAND_NAMES = ["thumb_pitch", "thumb_yaw", "index", "middle", "ring", "pinky"]


class Reject(Exception):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def smooth(x, sigma_s, rate=100.0):
    return gaussian_filter1d(x, sigma_s * rate, axis=0, mode="nearest")


def interp(t_src, x, t_dst):
    x = np.asarray(x)
    if x.ndim == 1:
        return np.interp(t_dst, t_src, x)
    return np.stack([np.interp(t_dst, t_src, x[:, i]) for i in range(x.shape[1])], axis=1)


def continuous_quat(q):
    q = q.copy()
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    return q


def rot6d_cols(R):
    return R[..., :, :2].swapaxes(-1, -2).reshape(*R.shape[:-2], 6)


def jerk_rms(x, fps):
    return float(np.sqrt(np.mean(np.diff(x, n=3, axis=0) ** 2)) * fps ** 3)


def process(raw_npz, cfg):
    d = np.load(raw_npz, allow_pickle=True)
    for key in ("vid_t", "arm_t", "arm_q", "hand_t", "hand_q", "ee_t", "ee_p"):
        if key not in d.files or len(d[key]) < 2:
            raise Reject(f"missing_{key}")
    if d["arm_q"].ndim != 2 or d["arm_q"].shape[1] != 6 or d["hand_q"].ndim != 2 or d["hand_q"].shape[1] != 6:
        raise Reject("joint_width")
    if not (np.isfinite(d["arm_q"]).all() and np.isfinite(d["hand_q"]).all() and np.isfinite(d["ee_p"]).all()):
        raise Reject("nonfinite")
    tv = d["vid_t"]
    ta, th, te = d["arm_t"], d["hand_t"], d["ee_t"]
    t0 = ta[0]

    # ---- 1. smooth @100Hz then interpolate to video times
    q_raw = d["arm_q"]
    q_s100 = smooth(q_raw, cfg["arm_sigma_s"])
    q_raw_v = interp(ta, q_raw, tv)
    q_v = interp(ta, q_s100, tv)

    pos_s = smooth(d["ee_p"][:, :3], cfg["arm_sigma_s"])
    quat = continuous_quat(d["ee_p"][:, 3:])
    quat_s = smooth(quat, cfg["arm_sigma_s"])
    quat_s /= np.linalg.norm(quat_s, axis=1, keepdims=True)
    pos_v = interp(te, pos_s, tv)
    quat_v = interp(te, quat_s, tv)
    quat_v /= np.linalg.norm(quat_v, axis=1, keepdims=True)
    pos_raw_v = interp(te, d["ee_p"][:, :3], tv)

    # Low finger value (~0.35) is open. Anything farther than open_tol is closed.
    hand_raw_v = interp(th, d["hand_q"], tv)
    finger = np.asarray(d["hand_q"])[:, 2]
    lo_f, hi_f = np.percentile(finger, [5, 95])
    if hi_f - lo_f < 0.2:
        raise Reject("hand_span")
    if lo_f > 0.55:
        raise Reject("open_pose_not_low")
    lo = np.percentile(d["hand_q"], 5.0, axis=0)
    dist = np.abs(hand_raw_v - lo).max(1)
    closed = (dist > cfg["open_tol"]).astype(np.float32)  # 0 open / 1 closed
    span = float(hi_f - lo_f)
    hand_flag = "ok"
    toggles = int(np.abs(np.diff(closed)).sum())

    # ---- speeds for static detection (computed at 100 Hz, sampled on video times)
    arm_speed = np.linalg.norm(np.gradient(q_s100, 0.01, axis=0), axis=1)
    hand_s100 = smooth(d["hand_q"], cfg["hand_sigma_s"])
    hand_speed = np.linalg.norm(np.gradient(hand_s100, 0.01, axis=0), axis=1)
    sa = interp(ta, arm_speed, tv)
    sh = interp(th, hand_speed, tv)
    moving = (sa > cfg["arm_speed_thr"]) | (sh > cfg["hand_speed_thr"])
    near = binary_dilation(moving, structure=np.ones(2 * cfg["motion_margin"] + 1, bool))
    keep = near.copy()
    lab, n = label(~near)
    removed_runs = []
    for i in range(1, n + 1):
        idx = np.where(lab == i)[0]
        if len(idx) >= cfg["min_static_frames"]:
            keep[idx] = False
            removed_runs.append((int(idx[0]), int(idx[-1])))
        # shorter still runs stay (they are inside normal motion)
    K = np.where(keep)[0]
    # A leading closed grasp is the previous task's leftover. Start at the first open frame.
    open_kept = np.where(closed[K] < 0.5)[0]
    if len(open_kept) == 0:
        raise Reject("never_opens")
    dropped_leading_closed = int(open_kept[0])
    K = K[open_kept[0]:]

    # ---- 4. state / action on kept frames
    R = Rot.from_quat(quat_v[K])
    mat = R.as_matrix()
    p = pos_v[K]
    g = closed[K]
    qk = q_v[K]
    n_k = len(K)
    dpos = np.zeros((n_k, 3)); drot = np.zeros((n_k, 3)); gact = g.copy(); dq = np.zeros((n_k, 6))
    dpos[:-1] = p[1:] - p[:-1]
    drot[:-1] = (R[:-1].inv() * R[1:]).as_rotvec()   # local (EE-frame) rotation delta
    gact[:-1] = g[1:]
    dq[:-1] = qk[1:] - qk[:-1]
    action_is_pad = np.zeros(n_k, bool); action_is_pad[-1] = True

    # ---- draft Phoenix 80D layout (right arm slot): joint[40:47) ee[47:56) gripper[56]
    state80 = np.zeros((n_k, 80), np.float32); sv = np.zeros(80, bool)
    state80[:, 40:46] = qk; sv[40:46] = True                       # RM65 has 6 joints, 7th stays pad
    state80[:, 47:50] = p; state80[:, 50:56] = rot6d_cols(mat); sv[47:56] = True
    state80[:, 56] = g; sv[56] = True
    # Next measured joint is the action (absolute), same definition as the real-robot recipes.
    action80 = np.zeros((n_k, 80), np.float32); av = np.zeros(80, bool)
    action80[:-1, 40:46] = qk[1:]
    action80[:-1, 56] = g[1:]
    av[40:46] = True
    av[56] = True

    # command-vs-measured lag (diagnostic only)
    cmd = interp(d["act_t"], d["act_p"][:, :3], tv)
    best = (0, 1e9)
    for lag in range(0, 31):
        e = np.abs(cmd[: len(tv) - lag] - pos_raw_v[lag:]).mean()
        if e < best[1]:
            best = (lag, e)

    res = dict(
        tv=tv, t_rel=tv - t0, K=K, q_raw_v=q_raw_v, q_v=q_v, pos_v=pos_v, pos_raw_v=pos_raw_v, quat_v=quat_v,
        hand_raw_v=hand_raw_v, closed=closed, dist=dist, sa=sa, sh=sh, moving=moving, keep=keep,
        removed_runs=removed_runs, open_pose=lo, state80=state80, state_valid80=sv, action80=action80,
        action_valid80=av, dpos=dpos, drot=drot, dq=dq, gact=gact, g=g, qk=qk, p=p, rot6d=rot6d_cols(mat),
        action_is_pad=action_is_pad, cmd_lag_frames=best[0], cmd_lag_err=best[1], hand_flag=hand_flag,
        dropped_leading_closed=dropped_leading_closed,
        toggles=toggles, jerk_raw=jerk_rms(q_raw_v, cfg["fps"]), jerk_smooth=jerk_rms(q_v, cfg["fps"]),
    )
    return res


def make_video(h265, res, out_mp4, fps):
    K = res["K"]
    keep = set(K.tolist())
    pipe = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "hevc", "-r", str(fps), "-i", str(h265),
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    W, H = 640, 480
    enc = subprocess.Popen(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{W}x{H + 56}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-crf", "20", "-preset", "veryfast", "-movflags", "+faststart", str(out_mp4)], stdin=subprocess.PIPE)
    k_of = {int(i): j for j, i in enumerate(K)}
    i = 0
    decoded = 0
    while True:
        buf = pipe.stdout.read(W * H * 3)
        if len(buf) < W * H * 3:
            break
        decoded += 1
        if i in keep:
            j = k_of[i]
            fr = np.frombuffer(buf, np.uint8).reshape(H, W, 3).copy()
            bar = np.zeros((56, W, 3), np.uint8)
            gcl = res["g"][j] > 0.5
            txt1 = f"orig t={res['t_rel'][i]:6.2f}s  frame {i:4d}   kept {j + 1}/{len(K)}"
            txt2 = f"gripper={'CLOSED' if gcl else 'OPEN'} ({int(res['g'][j])})   dxyz[mm]=" + \
                   "/".join(f"{v * 1000:5.1f}" for v in res["dpos"][j])
            cv2.putText(bar, txt1, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(bar, txt2, (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (80, 80, 255) if gcl else (80, 255, 80), 1, cv2.LINE_AA)
            enc.stdin.write(np.vstack([fr, bar]).tobytes())
        i += 1
    enc.stdin.close(); enc.wait(); pipe.wait()
    return decoded


def shade_removed(ax, res):
    t = res["t_rel"]
    for a, b in res["removed_runs"]:
        ax.axvspan(t[a], t[min(b + 1, len(t) - 1)], color="grey", alpha=0.25, lw=0)


def overview_chart(res, cfg, out_png, title):
    t = res["t_rel"]
    fig, ax = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    for i in range(6):
        ax[0].plot(t, res["q_raw_v"][:, i], color=f"C{i}", alpha=0.35, lw=0.8)
        ax[0].plot(t, res["q_v"][:, i], color=f"C{i}", lw=1.6, label=f"j{i + 1}")
    ax[0].set_title(f"arm joints: thin=raw (interp), bold=smoothed  |  jerk RMS {res['jerk_raw']:.0f} -> {res['jerk_smooth']:.0f} rad/s^3")
    ax[0].legend(ncol=6, loc="upper right")
    ax[1].plot(t, res["sa"], label="arm joint speed (rad/s)")
    ax[1].plot(t, res["sh"], label="hand speed (1/s)", alpha=0.8)
    ax[1].axhline(cfg["arm_speed_thr"], color="C0", ls=":", lw=1); ax[1].axhline(cfg["hand_speed_thr"], color="C1", ls=":", lw=1)
    ax[1].set_ylim(0, 1.2); ax[1].legend(loc="upper right"); ax[1].set_title("motion measures -> static detection (dotted = thresholds, grey = removed)")
    for i in range(6):
        ax[2].plot(t, res["hand_raw_v"][:, i], label=HAND_NAMES[i], lw=1.2)
    ax[2].set_title("hand joints (measured)"); ax[2].legend(ncol=6, loc="center right")
    ax[3].plot(t, res["dist"], color="k", lw=1, label="max |q - open pose|")
    ax[3].axhline(cfg["open_tol"], color="r", ls=":", lw=1)
    ax3 = ax[3].twinx(); ax3.step(t, res["closed"], color="C3", where="post", label="gripper (1=closed)"); ax3.set_ylim(-0.1, 1.2)
    ax[3].set_title("hand -> gripper (0 open / 1 closed)"); ax[3].set_xlabel("original time (s)")
    ax[3].legend(loc="upper left"); ax3.legend(loc="upper right")
    for a in ax:
        shade_removed(a, res)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(out_png, dpi=75); plt.close(fig)


def action_chart(res, cfg, out_png, title):
    n = len(res["K"])
    x = np.arange(n) / cfg["fps"]
    cuts = np.where(np.diff(res["K"]) > 1)[0]
    fig, ax = plt.subplots(5, 1, figsize=(14, 14), sharex=True)
    for i in range(6):
        ax[0].plot(x, res["qk"][:, i], label=f"j{i + 1}")
    ax[0].set_title("joint positions (smoothed, rad)  [state; next-frame value = joint target]"); ax[0].legend(ncol=6, loc="upper right")
    ax[1].step(x, res["g"], where="post", color="C3", lw=2, label="gripper state (1=closed)")
    ax[1].step(x, res["gact"], where="post", color="k", lw=1, ls="--", label="gripper action (next frame)")
    ax[1].set_ylim(-0.1, 1.2); ax[1].legend(loc="upper right"); ax[1].set_title("gripper 0=open / 1=closed")
    for i, nm in enumerate("xyz"):
        ax[2].plot(x, res["dpos"][:, i] * 1000, label=f"d{nm}")
    ax[2].set_title("action: world-frame delta xyz (mm / step @30Hz)"); ax[2].legend(ncol=3, loc="upper right")
    for i, nm in enumerate(["rx", "ry", "rz"]):
        ax[3].plot(x, res["drot"][:, i] * 1000, label=nm)
    ax[3].set_title("action: local rotvec delta (mrad / step)"); ax[3].legend(ncol=3, loc="upper right")
    for i, nm in enumerate("xyz"):
        ax[4].plot(x, res["p"][:, i], label=nm)
    ax[4].set_title("EE position (world, m)"); ax[4].legend(ncol=3, loc="upper right"); ax[4].set_xlabel("processed time (s) = kept frames / 30")
    for a in ax:
        for c in cuts:
            a.axvline((c + 0.5) / cfg["fps"], color="grey", ls=":", lw=0.8)
    fig.suptitle(title + "  (dotted = spliced static cuts)"); fig.tight_layout(); fig.savefig(out_png, dpi=75); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tag"); ap.add_argument("--work", default="/mnt/workspace/zml/tmp/meituan_office_samples/work")
    ap.add_argument("--out", default="/mnt/workspace/zml/tmp/meituan_office_samples/processed")
    a = ap.parse_args()
    work, out = Path(a.work), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = process(work / f"{a.tag}_raw.npz", CFG)
    title = f"{a.tag}  kept {len(res['K'])}/{len(res['tv'])} frames"
    overview_chart(res, CFG, out / f"{a.tag}_overview.png", title)
    action_chart(res, CFG, out / f"{a.tag}_action_chart.png", title)
    nd = make_video(work / f"{a.tag}.h265", res, out / f"{a.tag}_processed.mp4", CFG["fps"])
    save = {k: v for k, v in res.items() if isinstance(v, (np.ndarray, int, float, np.integer, np.floating))}
    save["removed_runs"] = np.asarray(res["removed_runs"])
    np.savez(out / f"{a.tag}_processed.npz", **save)
    summary = dict(tag=a.tag, decoded_frames=nd, total_frames=len(res["tv"]), kept=len(res["K"]),
                   removed_runs=res["removed_runs"], dropped_leading_closed=res["dropped_leading_closed"],
                   toggles=res["toggles"], hand_flag=res["hand_flag"],
                   open_pose=res["open_pose"].round(3).tolist(), jerk_raw=res["jerk_raw"], jerk_smooth=res["jerk_smooth"],
                   cmd_lag_frames=res["cmd_lag_frames"], cfg=CFG)
    (out / f"{a.tag}_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "cfg"}, indent=1))
