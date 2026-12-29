"""Merge letterboxed meituan pick and place packages into one two-prompt set.

Pick episodes keep instruction "meituan pick". Place episodes keep
"place the takeout bag on an empty spot on the shelf". Stats are recomputed
over every kept frame. Training can then sample the two instructions evenly.
"""
import json
import shutil
from pathlib import Path

import numpy as np

PICK = Path("/mnt/oss/zml/datasets/meituan_office_joint96_v3_letterbox")
PLACE = Path("/mnt/oss/zml/datasets/meituan_place_joint96_open")
OUT = Path("/mnt/workspace/zml/tmp/meituan_pick_place_letterbox")
OSS = Path("/mnt/oss/zml/datasets/meituan_pick_place_letterbox")
PICK_TEXT = Path("/mnt/oss/zml/datasets/meituan_office_joint96_v3/text")
PLACE_TEXT = Path("/mnt/oss/zml/datasets/meituan_place_joint96_open/text")


def load_rows(root):
    return [json.loads(line) for line in (root / "meta/episodes.jsonl").read_text().splitlines() if line.strip()]


def copy_episode(src_root, src_index, dst_index):
    shutil.copy2(src_root / "data" / f"episode_{src_index:06d}.npz", OUT / "data" / f"episode_{dst_index:06d}.npz")
    shutil.copy2(src_root / "videos" / f"episode_{src_index:06d}.mp4", OUT / "videos" / f"episode_{dst_index:06d}.mp4")


def main():
    for root in (PICK, PLACE, PICK_TEXT, PLACE_TEXT):
        if not root.exists():
            raise SystemExit(f"missing {root}")
    if OUT.exists():
        shutil.rmtree(OUT)
    for folder in ("videos", "data", "meta", "text"):
        (OUT / folder).mkdir(parents=True)

    rows = []
    sum_ = np.zeros(7, np.float64)
    sumsq = np.zeros(7, np.float64)
    count = 0
    for task, root in (("pick", PICK), ("place", PLACE)):
        for src in load_rows(root):
            src_index = int(src["episode_index"])
            dst_index = len(rows)
            copy_episode(root, src_index, dst_index)
            blob = np.load(OUT / "data" / f"episode_{dst_index:06d}.npz")
            q = np.asarray(blob["q"], dtype=np.float32)
            grip = np.asarray(blob["grip"], dtype=np.float32)
            if q.shape != (int(src["length"]), 6) or grip.shape != (int(src["length"]),):
                raise SystemExit(f"bad traj {root} episode {src_index}")
            feat = np.concatenate([q, grip[:, None]], axis=1).astype(np.float64)
            sum_ += feat.sum(0)
            sumsq += np.square(feat).sum(0)
            count += len(feat)
            row = dict(src)
            row["episode_index"] = dst_index
            row["task"] = task
            row["source_package"] = str(root)
            row["source_episode_index"] = src_index
            rows.append(row)
            print(f"merge {dst_index:03d} {task} {src['tag']} frames={src['length']}", flush=True)

    mean = sum_ / count
    std = np.sqrt(np.maximum(sumsq / count - np.square(mean), 1e-6))
    if not 0.0 <= mean[6] <= 1.0:
        raise SystemExit(f"gripper mean {mean[6]} is outside 0..1")
    (OUT / "meta" / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (OUT / "meta" / "stats.json").write_text(json.dumps({
        "mean": mean.tolist(),
        "std": std.tolist(),
        "count": int(count),
        "dims": ["j1", "j2", "j3", "j4", "j5", "j6", "gripper"],
    }, indent=1))
    pick_n = sum(1 for r in rows if r["task"] == "pick")
    place_n = sum(1 for r in rows if r["task"] == "place")
    (OUT / "meta" / "info.json").write_text(json.dumps({
        "contract": "meituan.rm65_o6.right7.joint96.v1",
        "fps": 30,
        "episodes": len(rows),
        "frames": int(count),
        "instruction_default": "meituan pick",
        "instructions": [
            "meituan pick",
            "place the takeout bag on an empty spot on the shelf",
        ],
        "instruction_balance": True,
        "state_action": "7-dim right arm: 6 joints (rad) + gripper (0 open, 1 closed). action[t] = state[t+1]",
        "camera": "right wrist only, 256x256 letterbox of the full 640x480 frame, black bars, nothing cropped; training slot 2; slots 0 and 1 padded",
        "embodiment_id": 11,
        "embodiment_name": "realman_rmc_aida_l",
        "pick_episodes": pick_n,
        "place_episodes": place_n,
        "pick_package": str(PICK),
        "place_package": str(PLACE),
        "note": "Letterboxed pick+place. Two prompts. The hand-designed transit between pick and place is not in this package.",
    }, indent=1))
    for src in list(PICK_TEXT.glob("*.pt")) + list(PLACE_TEXT.glob("*.pt")):
        shutil.copy2(src, OUT / "text" / src.name)
    print(f"merged {pick_n} pick + {place_n} place, {count} frames -> {OUT}", flush=True)
    if OSS.exists():
        shutil.rmtree(OSS)
    print(f"copying package to {OSS}", flush=True)
    shutil.copytree(OUT, OSS)
    print(f"copied to {OSS}", flush=True)


if __name__ == "__main__":
    main()
