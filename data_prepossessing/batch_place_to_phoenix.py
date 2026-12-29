"""Clean every meituan_place/office episode into a single-arm Joint96 package.

Same contract as the meituan pick package that trained well: right arm
6 RM65 joints + a binary gripper (0 open, 1 closed), wrist camera 256x256,
training slot 2, embodiment_id 11, action[t] = state[t+1].

Differences from pick, requested for this recording:
  - drop the sideways camera prefix, including an empty-hand grasp before the
    wrist turns to face the shelf
  - after release, keep about 2 s of the open hand, and stop before the wrist
    flips the camera off the shelf. The long retreat after that is dropped.
  - letterbox the 640x480 frame into 256x256. The whole image is kept.
"""
import json
import shutil
import subprocess
import traceback
from pathlib import Path

import cv2
import numpy as np

from extract_episode import collect
from process_episode import Reject
from process_place import process_place

ROOT = Path("/mnt/oss/data/rm65_b/meituan_place/meituan_place/office")
# The earlier package stops 5 frames after release and is left in place.
# ossfs rejects the seeks used by ffmpeg and np.savez, so the package is built
# on NAS and copied to OSS only after each file is complete.
OUT = Path("/mnt/workspace/zml/tmp/meituan_place_joint96_open")
OSS = Path("/mnt/oss/zml/datasets/meituan_place_joint96_open")
WORK = Path("/mnt/workspace/zml/tmp/meituan_place_work_open")
TEXT_SRC = Path("/mnt/oss/zml/datasets/meituan_place_joint96/text")
MIN_FRAMES = 40
TASK_FALLBACK = "place the takeout bag on an empty spot on the shelf"
# Bag tipped, lay flat, or collapsed after release. Checked on the raw wrist
# camera after release.
FALLEN_EPISODES = {
    "000375", "000385", "000387", "000394", "000395", "000400", "000408",
    "000409", "000410", "000412", "000413", "000414", "000416", "000417",
    "000426", "000428", "000429", "000430", "000441", "000471",
}
# HEVC lead-in frames are flat gray. Full-frame std is a bad test after
# letterboxing, because the black bars and decode speckles inflate it.
FLAT_FRAC = 0.80


def episodes():
    for day in sorted(p for p in ROOT.iterdir() if p.is_dir()):
        for ep in sorted(p for p in day.iterdir() if p.is_dir()):
            yield day.name, ep


def qc_reason(ep_dir):
    meta_path = ep_dir / "metadata" / "episode.json"
    if not meta_path.is_file():
        return "no_episode_json", TASK_FALLBACK
    meta = json.loads(meta_path.read_text())
    # The recorder stores the task id "meituan_place". Training uses this English instruction.
    task = TASK_FALLBACK
    if meta.get("status") not in (None, "accepted"):
        return f"status={meta.get('status')}", task
    qc = (meta.get("qc") or {}).get("status")
    if qc not in (None, "passed"):
        return f"qc={qc}", task
    return None, task or TASK_FALLBACK


def polarity_reason(hand_q, hand_t, events):
    """Low finger value is open. Holding must sit on the high side."""
    statuses = events.get("gesture_status") or []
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
    for i, k in enumerate(which):
        if k < 0:
            continue
        text = st_s[k]
        if "grasp=holding" in text or "grasp=closing" in text:
            holding.append(finger[i])
        if "grasp=ready" in text or "grasp=approaching" in text:
            ready.append(finger[i])
    if holding and float(np.median(holding)) < mid:
        return "polarity_holding_on_low"
    if ready and float(np.median(ready)) > mid:
        return "polarity_ready_on_high"
    return None


def is_decode_garbage(bgr):
    """True for the flat gray frames emitted before the first HEVC keyframe."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    med = float(np.median(gray))
    flat = float(np.mean(np.abs(gray.astype(np.int16) - med) < 12))
    return flat > FLAT_FRAC or float(gray.std()) < 15.0


def letterbox256(bgr):
    """Fit the whole frame inside 256x256 and pad the rest with black."""
    h, w = bgr.shape[:2]
    scale = min(256.0 / h, 256.0 / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    img = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((256, 256, 3), np.uint8)
    y = (256 - nh) // 2
    x = (256 - nw) // 2
    canvas[y:y + nh, x:x + nw] = img
    return canvas


def mcap_path(ep_dir):
    files = sorted((ep_dir / "mcap").glob("*.mcap"))
    if len(files) != 1:
        return None
    return files[0]


def write_video(h265, keep_idx, out_mp4):
    """Write letterboxed kept frames. Returns the source indices actually written.

    The first decoded frames of these HEVC streams are flat gray until the
    first keyframe. Those frames are dropped rather than stored.
    """
    keep = [int(i) for i in keep_idx]
    want = set(keep)
    pipe = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "hevc", "-r", "30", "-i", str(h265),
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        stdout=subprocess.PIPE,
    )
    w, h = 640, 480
    enc = subprocess.Popen(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", "256x256", "-r", "30", "-i", "-", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-crf", "18", "-preset", "veryfast", "-movflags", "+faststart", str(out_mp4)],
        stdin=subprocess.PIPE,
    )
    i = 0
    written = []
    dropped_gray = []
    while True:
        buf = pipe.stdout.read(w * h * 3)
        if len(buf) < w * h * 3:
            break
        if i in want:
            fr = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            if is_decode_garbage(fr):
                dropped_gray.append(i)
            else:
                enc.stdin.write(np.ascontiguousarray(letterbox256(fr)).tobytes())
                written.append(i)
        i += 1
    enc.stdin.close()
    enc.wait()
    pipe.wait()
    if enc.returncode != 0:
        raise Reject("video_encode")
    missing = [k for k in keep if k not in set(written) and k not in set(dropped_gray)]
    if missing:
        raise Reject(f"video_short_missing_{len(missing)}")
    if len(written) < MIN_FRAMES:
        raise Reject(f"short_{len(written)}")
    return written, dropped_gray, i


def main():
    if OSS.exists():
        raise SystemExit(f"refusing to overwrite {OSS}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "videos").mkdir(exist_ok=True)
    (OUT / "data").mkdir(exist_ok=True)
    (OUT / "meta").mkdir(exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    reject_path = OUT / "meta" / "rejects.jsonl"
    episode_path = OUT / "meta" / "episodes.jsonl"
    reject_path.write_text("")
    rows = []
    sum_ = np.zeros(7, np.float64)
    sumsq = np.zeros(7, np.float64)
    count = 0
    all_eps = list(episodes())
    print(f"found {len(all_eps)} episodes", flush=True)
    for n, (day, ep) in enumerate(all_eps):
        tag = f"{day}_{ep.name}"
        reason, task = qc_reason(ep)
        if reason is None and ep.name.rsplit("_", 1)[-1] in FALLEN_EPISODES:
            reason = "bag_fell"
        if reason is None:
            src = mcap_path(ep)
            if src is None:
                reason = "mcap_count"
        if reason is not None:
            reject_path.open("a").write(json.dumps({"tag": tag, "reason": reason}) + "\n")
            print(f"[{n + 1}/{len(all_eps)}] drop {tag} {reason}", flush=True)
            continue
        try:
            for stale in WORK.glob(f"{tag}*"):
                stale.unlink()
            collect(src, WORK, tag)
            events = json.loads((WORK / f"{tag}_events.json").read_text())
            raw = np.load(WORK / f"{tag}_raw.npz")
            n_vid = len(raw["vid_t"])
            reason = polarity_reason(raw["hand_q"], raw["hand_t"], events)
            raw.close()
            if reason:
                raise Reject(reason)
            res = process_place(WORK / f"{tag}_raw.npz")
            if len(res["K"]) < MIN_FRAMES:
                raise Reject(f"short_{len(res['K'])}")
            ep_index = len(rows)
            video = OUT / "videos" / f"episode_{ep_index:06d}.mp4"
            written, dropped_gray, decoded = write_video(WORK / f"{tag}.h265", res["K"], video)
            if decoded != n_vid:
                video.unlink(missing_ok=True)
                raise Reject(f"frame_mismatch_{decoded}_of_{n_vid}")
            keep_set = set(written)
            sel = np.array([int(k) in keep_set for k in res["K"]])
            q = np.asarray(res["qk"][sel], dtype=np.float32)
            grip = np.asarray(res["g"][sel], dtype=np.float32)
            if len(q) != len(written) or q.shape[0] != grip.shape[0] or not np.isfinite(q).all() or not np.isfinite(grip).all():
                video.unlink(missing_ok=True)
                raise Reject("bad_traj")
            if grip.max() < 0.5 or grip.min() > 0.5:
                video.unlink(missing_ok=True)
                raise Reject("grip_no_release" if grip.min() > 0.5 else "grip_never_closed")
            np.savez(OUT / "data" / f"episode_{ep_index:06d}.npz", q=q, grip=grip)
            feat = np.concatenate([q, grip[:, None]], axis=1).astype(np.float64)
            sum_ += feat.sum(0)
            sumsq += np.square(feat).sum(0)
            count += len(feat)
            rows.append({
                "episode_index": ep_index,
                "tag": tag,
                "day": day,
                "source": str(ep),
                "instruction": task,
                "length": int(len(q)),
                "trim_start": res["start"],
                "trim_end": res["end"],
                "release_frame": res["release"],
                "flip_frame": res["flip"],
                "open_frames": int((grip < 0.5).sum()),
                "rolled_prefix": res["rolled_prefix"],
                "dropped_gray": dropped_gray,
                "removed_static_runs": len(res["removed_runs"]),
            })
            print(
                f"[{n + 1}/{len(all_eps)}] keep {ep_index:03d} {tag} frames={len(q)} "
                f"trim={res['start']}:{res['end']} release={res['release']} "
                f"flip={res['flip']} open={int((grip < 0.5).sum())} roll={int(res['rolled_prefix'])}",
                flush=True,
            )
        except Reject as exc:
            reject_path.open("a").write(json.dumps({"tag": tag, "reason": exc.reason}) + "\n")
            print(f"[{n + 1}/{len(all_eps)}] drop {tag} {exc.reason}", flush=True)
        except Exception as exc:
            reject_path.open("a").write(json.dumps({"tag": tag, "reason": f"error:{type(exc).__name__}:{exc}"}) + "\n")
            traceback.print_exc()
            print(f"[{n + 1}/{len(all_eps)}] drop {tag} error {exc}", flush=True)
        finally:
            for stale in WORK.glob(f"{tag}*"):
                stale.unlink()
    if not rows:
        raise SystemExit("no episodes kept")
    mean = sum_ / count
    var = np.maximum(sumsq / count - np.square(mean), 1e-6)
    std = np.sqrt(var)
    episode_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    (OUT / "meta" / "stats.json").write_text(json.dumps({
        "mean": mean.tolist(),
        "std": std.tolist(),
        "count": int(count),
        "dims": ["j1", "j2", "j3", "j4", "j5", "j6", "gripper"],
    }, indent=1))
    (OUT / "meta" / "info.json").write_text(json.dumps({
        "contract": "meituan.rm65_o6.right7.joint96.v1",
        "fps": 30,
        "episodes": len(rows),
        "frames": int(count),
        "instruction_default": TASK_FALLBACK,
        "state_action": "7-dim right arm: 6 joints (rad) + gripper (0 open, 1 closed). action[t] = state[t+1]",
        "camera": "right wrist only, 256x256 letterbox of the full 640x480 frame, black bars, nothing cropped; training slot 2; slots 0 and 1 padded",
        "embodiment_id": 11,
        "embodiment_name": "realman_rmc_aida_l",
        "trim": "drop sideways-camera prefix and any empty-hand grasp before the wrist faces the shelf; after release keep up to 60 frames of the open hand, and stop before the wrist flips the camera off the shelf",
        "dropped_bag_fell": sorted(FALLEN_EPISODES),
    }, indent=1))
    (OUT / "text").mkdir(exist_ok=True)
    for src in sorted(TEXT_SRC.glob("*.pt")):
        shutil.copy2(src, OUT / "text" / src.name)
    print(f"kept {len(rows)} / {len(all_eps)} episodes, {count} frames -> {OUT}", flush=True)
    print(f"copying package to {OSS}", flush=True)
    shutil.copytree(OUT, OSS)
    print(f"copied to {OSS}", flush=True)


if __name__ == "__main__":
    main()
