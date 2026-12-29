"""Append selected office episodes to an existing single-arm Joint96 package (same rules as batch_to_phoenix.py).

Does NOT touch the source package. It builds a new package:
    new = old episodes (copied) + newly cleaned episodes (appended with continuing indices)
and recomputes meta/stats.json over ALL kept frames of the merged package.

Cleaning rules are the ones batch_to_phoenix.py uses: qc/status accepted, exactly one mcap, hand polarity check
(holding must sit on the high finger side), process_episode static-run removal + leading-closed trimming,
>= 40 kept frames, finite trajectories, 256x256 centre-cropped wrist video.

    python add_episodes.py --day 20261204 --after 161 --until 188 \
        --old /mnt/oss/zml/datasets/meituan_office_joint96 \
        --new /mnt/oss/zml/datasets/meituan_office_joint96_v2
"""
import argparse
import json
import re
import shutil
import traceback
from pathlib import Path

import numpy as np

from batch_to_phoenix import (MIN_FRAMES, ROOT, TASK_FALLBACK, mcap_path, polarity_reason, qc_reason,
                              write_video)
from extract_episode import collect
from process_episode import CFG, Reject, process

STAGE = Path("/mnt/workspace/zml/tmp/meituan_office_joint96_v2_stage")
WORK = Path("/mnt/workspace/zml/tmp/meituan_office_samples/add_work")


def selected(day, after, until):
    out = []
    for ep in sorted(p for p in (ROOT / day).iterdir() if p.is_dir()):
        match = re.search(r"episode_(\d+)$", ep.name)
        if match and after < int(match.group(1)) <= until:
            out.append(ep)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--day", required=True)
    parser.add_argument("--after", type=int, required=True, help="first episode number to take is after+1")
    parser.add_argument("--until", type=int, required=True, help="last episode number (inclusive)")
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    args = parser.parse_args()
    if args.new.exists():
        raise SystemExit(f"refusing to overwrite {args.new}")

    old_rows = [json.loads(line) for line in (args.old / "meta/episodes.jsonl").read_text().splitlines() if line]
    known = {row["tag"] for row in old_rows}
    shutil.rmtree(STAGE, ignore_errors=True)
    for sub in ("videos", "data", "meta"):
        (STAGE / sub).mkdir(parents=True)
    WORK.mkdir(parents=True, exist_ok=True)

    rows, rejects = [], []
    eps = selected(args.day, args.after, args.until)
    print(f"{len(eps)} candidate episodes in {args.day} ({args.after}, {args.until}]", flush=True)
    for n, ep in enumerate(eps):
        tag = f"{args.day}_{ep.name}"
        if tag in known:
            print(f"[{n + 1}/{len(eps)}] skip {tag} already in the old package", flush=True)
            continue
        reason, task = qc_reason(ep)
        src = None
        if reason is None:
            src = mcap_path(ep)
            if src is None:
                reason = "mcap_count"
        if reason is not None:
            rejects.append({"tag": tag, "reason": reason})
            print(f"[{n + 1}/{len(eps)}] drop {tag} {reason}", flush=True)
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
            ep_index = len(old_rows) + len(rows)
            write_video(WORK / f"{tag}.h265", res["K"], STAGE / "videos" / f"episode_{ep_index:06d}.mp4")
            np.savez(STAGE / "data" / f"episode_{ep_index:06d}.npz", q=q, grip=grip)
            rows.append({
                "episode_index": ep_index, "tag": tag, "day": args.day, "source": str(ep),
                "instruction": task or TASK_FALLBACK, "length": int(len(q)),
                "dropped_leading_closed": int(res["dropped_leading_closed"]),
                "removed_static_runs": len(res["removed_runs"]),
            })
            print(f"[{n + 1}/{len(eps)}] keep {ep_index:03d} {tag} frames={len(q)}", flush=True)
        except Reject as exc:
            rejects.append({"tag": tag, "reason": exc.reason})
            print(f"[{n + 1}/{len(eps)}] drop {tag} {exc.reason}", flush=True)
        except Exception as exc:
            rejects.append({"tag": tag, "reason": f"error:{type(exc).__name__}:{exc}"})
            traceback.print_exc()
            print(f"[{n + 1}/{len(eps)}] drop {tag} error {exc}", flush=True)
        finally:
            for stale in WORK.glob(f"{tag}*"):
                stale.unlink()
    if not rows:
        raise SystemExit("no new episodes kept")

    # merged package = old files + staged files. OSS rejects seeks, so everything is plain copies.
    print(f"copying old package {args.old} -> {args.new}", flush=True)
    shutil.copytree(args.old, args.new)
    for sub in ("videos", "data"):
        for path in sorted((STAGE / sub).iterdir()):
            shutil.copyfile(path, args.new / sub / path.name)
    all_rows = old_rows + rows
    (args.new / "meta/episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in all_rows))
    old_rejects = (args.old / "meta/rejects.jsonl").read_text() if (args.old / "meta/rejects.jsonl").exists() else ""
    (args.new / "meta/rejects.jsonl").write_text(old_rejects + "".join(json.dumps(r) + "\n" for r in rejects))

    # stats over every kept frame of the merged package (identical formula to batch_to_phoenix.py)
    sum_ = np.zeros(7, np.float64)
    sumsq = np.zeros(7, np.float64)
    count = 0
    for row in all_rows:
        blob = np.load(args.new / "data" / f"episode_{row['episode_index']:06d}.npz")
        feat = np.concatenate([blob["q"], blob["grip"][:, None]], axis=1).astype(np.float64)
        sum_ += feat.sum(0)
        sumsq += np.square(feat).sum(0)
        count += len(feat)
    mean = sum_ / count
    std = np.sqrt(np.maximum(sumsq / count - np.square(mean), 1e-6))
    (args.new / "meta/stats.json").write_text(json.dumps({
        "mean": mean.tolist(), "std": std.tolist(), "count": int(count),
        "dims": ["j1", "j2", "j3", "j4", "j5", "j6", "gripper"]}, indent=1))
    info = json.loads((args.old / "meta/info.json").read_text())
    info.update({"episodes": len(all_rows), "frames": int(count),
                 "extra_days": sorted({r["day"] for r in all_rows})})
    (args.new / "meta/info.json").write_text(json.dumps(info, indent=1))
    print(f"kept {len(rows)} new / {len(eps)} candidates; merged {len(all_rows)} episodes, {count} frames -> {args.new}",
          flush=True)
    print("rejects:", rejects, flush=True)


if __name__ == "__main__":
    main()
