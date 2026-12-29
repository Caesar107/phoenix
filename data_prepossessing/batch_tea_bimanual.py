"""Clean the 2026-11-12 and 2026-11-13 tea-snack episodes into a dual-arm package.

Each episode stores 14 arm joints and 2 binary grippers, plus three 256x256
videos (waist, left wrist, right wrist) on one timestamp-aligned clock.
The whole frame is kept: it is scaled down to fit inside 256x256 and the
empty margin is black. Nothing is cropped.
"""
import json
import os
import shutil
import subprocess
import traceback
from pathlib import Path

import numpy as np

from extract_bimanual import CAMERAS, collect
from process_bimanual import CFG, Reject, polarity_reason, process, sync_cameras

ROOT = Path("/mnt/oss/data/rokae_dual_arm/tea_snack/demo_data/office")
DAYS = ("LB-01-000008_TASK-000001_20261112", "LB-01-000008_TASK-000001_20261113")
OUT = Path("/mnt/workspace/zml/tmp/tea_bimanual_joint96")
OSS = Path("/mnt/oss/zml/datasets/tea_bimanual_joint96_fullframe")
WORK = Path("/tmp/tea_bimanual_work")
MIN_FRAMES = 40
TASK = "prepare tea and a snack"
FRAME_BYTES = 256 * 256 * 3


def episodes():
    for day in DAYS:
        folder = ROOT / day
        for ep in sorted(p for p in folder.iterdir() if p.is_dir()):
            yield day, ep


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
    # ffmpeg usually emits one frame per packet, including packets before the
    # first keyframe. Fall back to the post-key span when those are dropped.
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
    limit = int(os.environ.get("TEA_LIMIT", "0"))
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
                reason = polarity_reason(raw["joint_q"][:, sl], raw["joint_t"], events["gesture_status"].get(side) or [])
                if reason:
                    raise Reject(f"{side}_{reason}")
            decoded = {name: _decode(tag, name, events["cameras"][name]) for name in CAMERAS}
            synced = sync_cameras({name: item[0] for name, item in decoded.items()}, CFG["sync_max_s"])
            res = process(raw["joint_t"], raw["joint_q"], synced["t"], CFG)
            raw.close()
            if len(res["K"]) < MIN_FRAMES:
                raise Reject(f"short_{len(res['K'])}")
            q = np.asarray(res["q"], dtype=np.float32)
            grip = np.asarray(res["grip"], dtype=np.float32)
            if q.shape != (len(res["K"]), 14) or grip.shape != (len(res["K"]), 2):
                raise Reject("bad_traj")
            # Arm joints only. Each hand is one bit: 0 open, 1 closed.
            if not (np.isfinite(q).all() and np.isin(grip, (0.0, 1.0)).all()):
                raise Reject("bad_traj")
            ep_index = len(rows)
            chosen = res["K"]
            for name in CAMERAS:
                src_index = synced[name][chosen]
                _write_video(decoded[name][1], src_index, OUT / "videos" / f"episode_{ep_index:06d}_{name}.mp4")
            np.savez(OUT / "data" / f"episode_{ep_index:06d}.npz", q=q, grip=grip)
            # Same order as TeaBimanualJoint96Dataset._traj: L7, left gripper, R7, right gripper.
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
            })
            print(f"[{n + 1}/{len(found)}] keep {ep_index:03d} {tag} frames={len(q)}", flush=True)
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
        "days": list(DAYS),
    }, indent=1))
    print(f"kept {len(rows)} / {len(found)} episodes, {count} frames -> {OUT}", flush=True)
    if limit:
        print("TEA_LIMIT set, skipping OSS copy", flush=True)
        return
    if OSS.exists():
        shutil.rmtree(OSS)
    print(f"copying package to {OSS}", flush=True)
    shutil.copytree(OUT, OSS)
    print(f"copied to {OSS}", flush=True)


if __name__ == "__main__":
    main()
