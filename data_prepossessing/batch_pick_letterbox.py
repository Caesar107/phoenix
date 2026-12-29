"""Rebuild the successful meituan pick package with letterboxed wrist frames.

The kept episodes, QC, polarity check, static trim, leading-closed trim and
the seven v3 correction cuts stay the same as meituan_office_joint96_v3.
Only the image changes: the 640x480 wrist frame is letterboxed into 256x256
instead of being center-cropped.
"""
import json
import os
import shutil
import subprocess
import traceback
from pathlib import Path

import cv2
import numpy as np

from batch_to_phoenix import MIN_FRAMES, TASK_FALLBACK, mcap_path, polarity_reason, qc_reason
from extract_episode import collect
from process_episode import CFG, Reject, process

ROOT = Path("/mnt/oss/data/rm65_b/meituan_project/meituan_pick/office")
OLD_ROOT = Path("/mnt/oss/data/meituan_project/meituan_pick/office")
V3 = Path("/mnt/oss/zml/datasets/meituan_office_joint96_v3")
TRIM_LOG = Path("/mnt/workspace/zml/tmp/meituan_office_joint96_v3_stage/meta/trim_log.json")
OUT = Path("/mnt/workspace/zml/tmp/meituan_office_joint96_v3_letterbox")
OSS = Path("/mnt/oss/zml/datasets/meituan_office_joint96_v3_letterbox")
WORK = Path("/tmp/meituan_pick_letterbox_work")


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
            fr = letterbox256(np.frombuffer(buf, np.uint8).reshape(h, w, 3))
            enc.stdin.write(np.ascontiguousarray(fr).tobytes())
            written += 1
        i += 1
    enc.stdin.close()
    enc.wait()
    pipe.wait()
    if enc.returncode != 0 or written != len(keep_idx):
        raise Reject(f"video_write_{written}_of_{len(keep_idx)}")
    return written


def remap_source(source):
    path = Path(source)
    if path.is_dir():
        return path
    text = str(path)
    old = str(OLD_ROOT)
    if text.startswith(old):
        return ROOT / text[len(old) + 1:]
    return ROOT / path.parent.name / path.name


def v3_rows():
    rows = [json.loads(line) for line in (V3 / "meta/episodes.jsonl").read_text().splitlines() if line.strip()]
    if not rows:
        raise SystemExit(f"empty v3 package: {V3}")
    return rows


def trim_table():
    items = json.loads(TRIM_LOG.read_text())
    return {item["src"]: item for item in items}


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    for folder in ("videos", "data", "meta"):
        (OUT / folder).mkdir(parents=True)
    WORK.mkdir(parents=True, exist_ok=True)
    reject_path = OUT / "meta" / "rejects.jsonl"
    rows = []
    sum_ = np.zeros(7, np.float64)
    sumsq = np.zeros(7, np.float64)
    count = 0
    wanted = v3_rows()
    limit = int(os.environ.get("PICK_LIMIT", "0"))
    if limit:
        wanted = wanted[:limit]
    trims = trim_table()
    print(f"found {len(wanted)} v3 pick episodes", flush=True)
    for n, old in enumerate(wanted):
        ep = remap_source(old["source"])
        day = old["day"]
        tag = old["tag"]
        reason, task = qc_reason(ep) if ep.is_dir() else ("missing_source", TASK_FALLBACK)
        src = mcap_path(ep) if reason is None else None
        if reason is None and src is None:
            reason = "mcap_count"
        if reason is not None:
            reject_path.open("a").write(json.dumps({"tag": tag, "reason": reason}) + "\n")
            print(f"[{n + 1}/{len(wanted)}] drop {tag} {reason}", flush=True)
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
            keep = [int(i) for i in res["K"]]
            q = np.asarray(res["qk"], dtype=np.float32)
            grip = np.asarray(res["g"], dtype=np.float32)
            episode_no = tag.rsplit("_", 1)[-1]
            trim = trims.get(episode_no)
            if trim is not None:
                if len(q) != int(trim["orig"]):
                    raise Reject(f"trim_orig_{len(q)}_of_{trim['orig']}")
                cut = int(trim["cut"])
                keep = keep[cut:]
                q = q[cut:]
                grip = grip[cut:]
                if len(q) != int(trim["kept"]):
                    raise Reject(f"trim_kept_{len(q)}_of_{trim['kept']}")
            if len(keep) < MIN_FRAMES:
                raise Reject(f"short_{len(keep)}")
            if q.shape[0] != grip.shape[0] or not np.isfinite(q).all() or not np.isfinite(grip).all():
                raise Reject("bad_traj")
            if len(q) != int(old["length"]):
                raise Reject(f"length_{len(q)}_of_v3_{old['length']}")
            ep_index = len(rows)
            write_video(WORK / f"{tag}.h265", keep, OUT / "videos" / f"episode_{ep_index:06d}.mp4")
            np.savez(OUT / "data" / f"episode_{ep_index:06d}.npz", q=q, grip=grip)
            feat = np.concatenate([q, grip[:, None]], axis=1).astype(np.float64)
            sum_ += feat.sum(0)
            sumsq += np.square(feat).sum(0)
            count += len(feat)
            row = {
                "episode_index": ep_index,
                "tag": tag,
                "day": day,
                "source": str(ep),
                "instruction": task or TASK_FALLBACK,
                "length": int(len(q)),
                "dropped_leading_closed": int(res["dropped_leading_closed"]),
                "removed_static_runs": len(res["removed_runs"]),
                "task": "pick",
            }
            if trim is not None:
                row["correction_trim"] = trim
            rows.append(row)
            print(f"[{n + 1}/{len(wanted)}] keep {ep_index:03d} {tag} frames={len(q)}", flush=True)
        except Reject as exc:
            reject_path.open("a").write(json.dumps({"tag": tag, "reason": exc.reason}) + "\n")
            print(f"[{n + 1}/{len(wanted)}] drop {tag} {exc.reason}", flush=True)
        except Exception as exc:
            reject_path.open("a").write(json.dumps({"tag": tag, "reason": f"error:{type(exc).__name__}:{exc}"}) + "\n")
            traceback.print_exc()
            print(f"[{n + 1}/{len(wanted)}] drop {tag} error {exc}", flush=True)
        finally:
            for stale in WORK.glob(f"{tag}*"):
                stale.unlink()
    if not rows:
        raise SystemExit("no episodes kept")
    if not limit and len(rows) != len(wanted):
        raise SystemExit(f"kept {len(rows)} / {len(wanted)}; letterbox pick must keep the same v3 episodes")
    mean = sum_ / count
    std = np.sqrt(np.maximum(sumsq / count - np.square(mean), 1e-6))
    (OUT / "meta" / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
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
        "source_package": str(V3),
        "note": "Same 140 pick episodes and correction trims as meituan_office_joint96_v3. Wrist frames are letterboxed, not center-cropped.",
    }, indent=1))
    print(f"kept {len(rows)} / {len(wanted)} episodes, {count} frames -> {OUT}", flush=True)
    if limit:
        print("PICK_LIMIT set, skipping OSS copy", flush=True)
        return
    if OSS.exists():
        shutil.rmtree(OSS)
    print(f"copying package to {OSS}", flush=True)
    shutil.copytree(OUT, OSS)
    print(f"copied to {OSS}", flush=True)


if __name__ == "__main__":
    main()
