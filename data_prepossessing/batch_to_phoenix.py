"""Clean every meituan_pick/office episode into a single-arm Joint96 package.

Right arm only: 6 RM65 joints + a binary gripper (0 open, 1 closed).
The wrist camera is stored at 256x256. Missing cameras and the left arm are
not written; the training reader pads them.

Rejected episodes are listed in meta/rejects.jsonl and are not in the package.
"""
import json
import shutil
import subprocess
import traceback
from pathlib import Path

import cv2
import numpy as np

from extract_episode import collect
from process_episode import CFG, Reject, process

ROOT = Path("/mnt/oss/data/meituan_project/meituan_pick/office")
# ossfs rejects the seeks used by ffmpeg and np.savez, so the package is built
# on NAS and copied to OSS only after each file is complete.
OUT = Path("/mnt/workspace/zml/tmp/meituan_office_joint96")
OSS = Path("/mnt/oss/zml/datasets/meituan_office_joint96")
WORK = Path("/mnt/workspace/zml/tmp/meituan_office_samples/batch_work")
MIN_FRAMES = 40
TASK_FALLBACK = "meituan pick"


def episodes():
    for day in sorted(p for p in ROOT.iterdir() if p.is_dir()):
        for ep in sorted(p for p in day.iterdir() if p.is_dir()):
            yield day.name, ep


def qc_reason(ep_dir):
    meta_path = ep_dir / "metadata" / "episode.json"
    if not meta_path.is_file():
        return "no_episode_json", TASK_FALLBACK
    meta = json.loads(meta_path.read_text())
    task = ((meta.get("task_snapshot") or {}).get("collection_instruction") or TASK_FALLBACK).strip()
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


def crop256(bgr):
    h, w = bgr.shape[:2]
    scale = 256.0 / min(h, w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    img = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    y = max(0, (img.shape[0] - 256) // 2)
    x = max(0, (img.shape[1] - 256) // 2)
    out = img[y:y + 256, x:x + 256]
    if out.shape[0] != 256 or out.shape[1] != 256:
        out = cv2.resize(out, (256, 256), interpolation=cv2.INTER_AREA)
    return out


def write_video(h265, keep_idx, out_mp4):
    keep = {int(i) for i in keep_idx}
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
    written = 0
    while True:
        buf = pipe.stdout.read(w * h * 3)
        if len(buf) < w * h * 3:
            break
        if i in keep:
            fr = crop256(np.frombuffer(buf, np.uint8).reshape(h, w, 3))
            enc.stdin.write(np.ascontiguousarray(fr).tobytes())
            written += 1
        i += 1
    enc.stdin.close()
    enc.wait()
    pipe.wait()
    if enc.returncode != 0 or written != len(keep_idx):
        raise Reject(f"video_write_{written}_of_{len(keep_idx)}")
    return written


def mcap_path(ep_dir):
    files = sorted((ep_dir / "mcap").glob("*.mcap"))
    if len(files) != 1:
        return None
    return files[0]


def main():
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
            reason = polarity_reason(raw["hand_q"], raw["hand_t"], events)
            raw.close()
            if reason:
                raise Reject(reason)
            res = process(WORK / f"{tag}_raw.npz", CFG)
            if len(res["K"]) < MIN_FRAMES:
                raise Reject(f"short_{len(res['K'])}")
            q = np.asarray(res["qk"], dtype=np.float32)
            grip = np.asarray(res["g"], dtype=np.float32)
            if q.shape[0] != grip.shape[0] or not np.isfinite(q).all() or not np.isfinite(grip).all():
                raise Reject("bad_traj")
            ep_index = len(rows)
            video = OUT / "videos" / f"episode_{ep_index:06d}.mp4"
            write_video(WORK / f"{tag}.h265", res["K"], video)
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
                "dropped_leading_closed": int(res["dropped_leading_closed"]),
                "removed_static_runs": len(res["removed_runs"]),
            })
            print(f"[{n + 1}/{len(all_eps)}] keep {ep_index:03d} {tag} frames={len(q)}", flush=True)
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
        "camera": "right wrist only, 256x256, training slot 2; slots 0 and 1 padded",
        "embodiment_id": 12,
        "embodiment_name": "realman_rmc_aida_l",
    }, indent=1))
    print(f"kept {len(rows)} / {len(all_eps)} episodes, {count} frames -> {OUT}", flush=True)
    if OSS.exists():
        shutil.rmtree(OSS)
    print(f"copying package to {OSS}", flush=True)
    shutil.copytree(OUT, OSS)
    print(f"copied to {OSS}", flush=True)


if __name__ == "__main__":
    main()
