"""Clean the clean_table dual-arm episodes with the tea bimanual package layout.

Same cameras, letterbox, 16-dim state, QC and static trim as tea. This task is
one-handed: the idle hand stays still, so a still hand is labeled from its
rest pose instead of being rejected, and the leading trim waits only for the
hand that actually opens and closes.
"""
import json
import os
import shutil
import subprocess
import traceback
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, label

from extract_bimanual import CAMERAS, collect
from process_bimanual import (
    CFG,
    LEFT_ARM,
    LEFT_HAND,
    RIGHT_ARM,
    RIGHT_HAND,
    Reject,
    interp,
    polarity_reason,
    smooth,
    sync_cameras,
)

ROOT = Path("/mnt/oss/data/rokae_dual_arm/clean_table/clean_table/office")
OUT = Path("/mnt/workspace/zml/tmp/clean_table_joint96")
OSS = Path("/mnt/oss/zml/datasets/clean_table_joint96_fullframe")
WORK = Path("/tmp/clean_table_bimanual_work")
MIN_FRAMES = 40
TASK = "clean table"
FRAME_BYTES = 256 * 256 * 3
# Idle open index sits near 0.35; idle hold sits near 0.97.
IDLE_OPEN_MAX = 0.6
MOVE_SPAN = 0.2


def episodes():
    for day in sorted(p for p in ROOT.iterdir() if p.is_dir()):
        for ep in sorted(p for p in day.iterdir() if p.is_dir()):
            yield day.name, ep


def qc_reason(ep_dir):
    meta_path = ep_dir / "metadata" / "episode.json"
    if not meta_path.is_file():
        return "no_episode_json"
    meta = json.loads(meta_path.read_text())
    if meta.get("status") not in (None, "accepted"):
        return f"status={meta.get('status')}"
    qc = (meta.get("qc") or {}).get("status")
    if qc not in (None, "passed"):
        return f"qc={qc}"
    return None


def mcap_path(ep_dir):
    files = sorted((ep_dir / "mcap").glob("*.mcap"))
    if len(files) != 1:
        return None
    return files[0]


def _decode(tag, name, meta):
    src = WORK / f"{tag}_{name}.h265"
    raw = WORK / f"{tag}_{name}.bgr"
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "hevc", "-i", str(src),
         "-vf", "scale=256:256:force_original_aspect_ratio=decrease,pad=256:256:(ow-iw)/2:(oh-ih)/2:black",
         "-f", "rawvideo", "-pix_fmt", "bgr24", str(raw)],
        check=True,
    )
    stamps = np.load(WORK / f"{tag}_{name}_t.npy")
    frames = raw.stat().st_size // FRAME_BYTES
    key = int(meta["key"])
    if abs(frames - len(stamps)) <= 2:
        start = 0
        usable = min(frames, len(stamps))
    elif abs(frames - (len(stamps) - key)) <= 2:
        start = key
        usable = min(frames, len(stamps) - key)
    else:
        raise Reject(f"video_decode_{name}_{frames}_of_{len(stamps)}_key_{key}")
    if usable < 2:
        raise Reject(f"video_decode_{name}_short")
    return stamps[start:start + usable], raw, usable


def _write_video(raw_path, indices, out_mp4):
    frames = np.memmap(raw_path, dtype=np.uint8, mode="r", shape=(raw_path.stat().st_size // FRAME_BYTES, 256, 256, 3))
    enc = subprocess.Popen(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", "256x256", "-r", "30", "-i", "-", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-crf", "18", "-preset", "veryfast", "-movflags", "+faststart", str(out_mp4)],
        stdin=subprocess.PIPE,
    )
    for idx in indices:
        enc.stdin.write(np.ascontiguousarray(frames[int(idx)]).tobytes())
    enc.stdin.close()
    if enc.wait() != 0:
        raise Reject("video_write")


def _hand_moves(hand_native):
    finger = np.asarray(hand_native)[:, 2]
    return float(finger.max() - finger.min()) >= MOVE_SPAN


def _gripper(hand_on_video, hand_native):
    """Index-finger bit. A still hand keeps its rest pose: 0 open, 1 closed."""
    finger_native = np.asarray(hand_native)[:, 2]
    finger = np.asarray(hand_on_video)[:, 2]
    if not _hand_moves(hand_native):
        bit = 0.0 if float(np.median(finger_native)) < IDLE_OPEN_MAX else 1.0
        return np.full(len(finger), bit, dtype=np.float32)
    lo = float(np.min(finger_native))
    return (np.abs(finger - lo) > CFG["open_tol"]).astype(np.float32)


def process_clean_table(joint_t, joint_q, t_vid, cfg):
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
    moving_hands = [name for name, hand in hands.items() if _hand_moves(hand)]
    if not moving_hands:
        raise Reject("hands_still")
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
    active = [0 if name == "left" else 1 for name in moving_hands]
    open_kept = np.flatnonzero(np.all(grip[kept][:, active] < 0.5, axis=1))
    if len(open_kept) == 0:
        raise Reject("never_opens")
    kept = kept[open_kept[0]:]
    return {
        "K": kept,
        "q": arm_v[kept].astype(np.float32),
        "grip": grip[kept].astype(np.float32),
        "dropped_leading_closed": int(open_kept[0]),
        "removed_runs": removed,
        "moving_hands": moving_hands,
    }


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    for folder in ("videos", "data", "meta"):
        (OUT / folder).mkdir(parents=True)
    WORK.mkdir(parents=True, exist_ok=True)
    reject_path = OUT / "meta" / "rejects.jsonl"
    rows = []
    sum_ = np.zeros(16, np.float64)
    sumsq = np.zeros(16, np.float64)
    count = 0
    found = list(episodes())
    limit = int(os.environ.get("CLEAN_TABLE_LIMIT", "0"))
    if limit:
        found = found[:limit]
    print(f"found {len(found)} episodes", flush=True)
    for n, (day, ep) in enumerate(found):
        tag = f"{day}_{ep.name}"
        reason = qc_reason(ep)
        src = mcap_path(ep) if reason is None else None
        if reason is None and src is None:
            reason = "mcap_count"
        if reason is not None:
            reject_path.open("a").write(json.dumps({"tag": tag, "reason": reason}) + "\n")
            print(f"[{n + 1}/{len(found)}] drop {tag} {reason}", flush=True)
            continue
        try:
            for stale in WORK.glob(f"{tag}*"):
                stale.unlink()
            collect(src, WORK, tag)
            events = json.loads((WORK / f"{tag}_events.json").read_text())
            raw = np.load(WORK / f"{tag}_raw.npz")
            for side, sl in (("left", slice(0, 6)), ("right", slice(6, 12))):
                finger = raw["joint_q"][:, sl][:, 2]
                if float(np.percentile(finger, 95) - np.percentile(finger, 5)) < MOVE_SPAN:
                    continue
                reason = polarity_reason(raw["joint_q"][:, sl], raw["joint_t"], events["gesture_status"].get(side) or [])
                if reason:
                    raise Reject(f"{side}_{reason}")
            decoded = {name: _decode(tag, name, events["cameras"][name]) for name in CAMERAS}
            synced = sync_cameras({name: item[0] for name, item in decoded.items()}, CFG["sync_max_s"])
            res = process_clean_table(raw["joint_t"], raw["joint_q"], synced["t"], CFG)
            raw.close()
            if len(res["K"]) < MIN_FRAMES:
                raise Reject(f"short_{len(res['K'])}")
            q = np.asarray(res["q"], dtype=np.float32)
            grip = np.asarray(res["grip"], dtype=np.float32)
            if q.shape != (len(res["K"]), 14) or grip.shape != (len(res["K"]), 2):
                raise Reject("bad_traj")
            if not (np.isfinite(q).all() and np.isin(grip, (0.0, 1.0)).all()):
                raise Reject("bad_traj")
            ep_index = len(rows)
            chosen = res["K"]
            for name in CAMERAS:
                src_index = synced[name][chosen]
                _write_video(decoded[name][1], src_index, OUT / "videos" / f"episode_{ep_index:06d}_{name}.mp4")
            np.savez(OUT / "data" / f"episode_{ep_index:06d}.npz", q=q, grip=grip)
            feat = np.concatenate([q[:, :7], grip[:, :1], q[:, 7:], grip[:, 1:]], axis=1).astype(np.float64)
            sum_ += feat.sum(0)
            sumsq += np.square(feat).sum(0)
            count += len(feat)
            rows.append({
                "episode_index": ep_index,
                "tag": tag,
                "day": day,
                "source": str(ep),
                "instruction": TASK,
                "length": int(len(q)),
                "dropped_leading_closed": int(res["dropped_leading_closed"]),
                "removed_static_runs": len(res["removed_runs"]),
                "moving_hands": res["moving_hands"],
            })
            print(
                f"[{n + 1}/{len(found)}] keep {ep_index:03d} {tag} frames={len(q)} hands={','.join(res['moving_hands'])}",
                flush=True,
            )
        except Reject as exc:
            reject_path.open("a").write(json.dumps({"tag": tag, "reason": exc.reason}) + "\n")
            print(f"[{n + 1}/{len(found)}] drop {tag} {exc.reason}", flush=True)
        except Exception as exc:
            reject_path.open("a").write(json.dumps({"tag": tag, "reason": f"error:{type(exc).__name__}:{exc}"}) + "\n")
            traceback.print_exc()
            print(f"[{n + 1}/{len(found)}] drop {tag} error {exc}", flush=True)
        finally:
            for stale in WORK.glob(f"{tag}*"):
                stale.unlink()
    if not rows:
        raise SystemExit("no episodes kept")
    mean = sum_ / count
    std = np.sqrt(np.maximum(sumsq / count - np.square(mean), 1e-6))
    if not (0.0 <= mean[7] <= 1.0 and 0.0 <= mean[15] <= 1.0):
        raise SystemExit(
            f"gripper stats left={mean[7]} right={mean[15]} are outside 0..1; "
            "the 16-d order is not L7, lg, R7, rg"
        )
    (OUT / "meta" / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (OUT / "meta" / "stats.json").write_text(json.dumps({
        "mean": mean.tolist(),
        "std": std.tolist(),
        "count": int(count),
        "dims": ["l1", "l2", "l3", "l4", "l5", "l6", "l7", "lg",
                 "r1", "r2", "r3", "r4", "r5", "r6", "r7", "rg"],
    }, indent=1))
    (OUT / "meta" / "info.json").write_text(json.dumps({
        "contract": "tea.rokae7_o6.dual16.joint96.v1",
        "fps": 30,
        "episodes": len(rows),
        "frames": int(count),
        "instruction_default": TASK,
        "state_action": "16-dim dual arm: left 7 joints, left gripper 0/1, right 7 joints, right gripper 0/1. Dexterous finger joints are not stored. action[t] = state[t+1]",
        "camera": "waist slot 0, left wrist slot 1, right wrist slot 2. Full frame letterboxed into 256x256 with black bars, nothing cropped. Timestamp-aligned.",
        "embodiment_id": 11,
        "embodiment_name": "realman_rmc_aida_l",
        "source": str(ROOT),
        "note": "Same dual16 package as tea. One-handed clean_table: a still hand keeps its rest pose; leading trim waits for the moving hand to open.",
        "days": sorted({r["day"] for r in rows}),
    }, indent=1))
    print(f"kept {len(rows)} / {len(found)} episodes, {count} frames -> {OUT}", flush=True)
    if limit:
        print("CLEAN_TABLE_LIMIT set, skipping OSS copy", flush=True)
        return
    if OSS.exists():
        shutil.rmtree(OSS)
    print(f"copying package to {OSS}", flush=True)
    shutil.copytree(OUT, OSS)
    print(f"copied to {OSS}", flush=True)


if __name__ == "__main__":
    main()
