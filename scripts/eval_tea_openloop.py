#!/usr/bin/env python3
"""Open-loop episode replay for the Rokae dual-arm tea Joint96 policy.

Same protocol as scripts/eval_meituan_openloop.py: at each replan the policy
sees the recorded observation, predicts one 32-step chunk, and only the first
replan_interval actions are scored as executed. Later replans read the
recording again. Predicted actions never change the observations.

Inference goes to the already-running websocket server (5 denoising steps),
so this does not load a second copy of the checkpoint.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OPENPI_SRC = Path("/mnt/workspace/zml/code/robot_policy_lab/frameworks/openpi/src")
DEPLOY = Path("/mnt/workspace/zml/code/Phoenix-MWA/deploy/deploy_vla_dj_put(1)")
sys.path[:0] = [
    str(ROOT / "src"),
    str(ROOT),
    str(OPENPI_SRC),
    str(DEPLOY),
    str(DEPLOY / "vendor"),
    str(DEPLOY / "joint26"),
]

from client import Client  # noqa: E402
from contract import PROMPT, PROTOCOL  # noqa: E402
from openpi.eval import episode_openloop  # noqa: E402
from wam.datasets.tea_bimanual_joint96 import TeaBimanualJoint96Dataset  # noqa: E402

CHUNK = 32
FPS = 30.0
JOINT_NAMES = [
    "left_j1 (rad)",
    "left_j2 (rad)",
    "left_j3 (rad)",
    "left_j4 (rad)",
    "left_j5 (rad)",
    "left_j6 (rad)",
    "left_j7 (rad)",
    "left_gripper (0=open, 1=closed)",
    "right_j1 (rad)",
    "right_j2 (rad)",
    "right_j3 (rad)",
    "right_j4 (rad)",
    "right_j5 (rad)",
    "right_j6 (rad)",
    "right_j7 (rad)",
    "right_gripper (0=open, 1=closed)",
]
IMAGE_KEYS = (
    "observation/image",
    "observation/wrist_image_left",
    "observation/wrist_image_right",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("/mnt/oss/zml/datasets/tea_bimanual_joint96"))
    parser.add_argument("--text-cache", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episode", type=int, default=10)
    parser.add_argument("--replan-interval", type=int, default=10)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    episode_openloop.validate_replan_interval(args.replan_interval, CHUNK)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    text_cache = args.text_cache or (args.data_root / "text")

    dataset = TeaBimanualJoint96Dataset(args.data_root, text_cache)
    episode_id = int(args.episode)
    meta = dataset.episodes[episode_id]
    length = int(meta["length"])
    print(f"loading episode {episode_id} length={length} tag={meta.get('tag')}", flush=True)
    traj = dataset._traj(episode_id).numpy()
    videos = dataset._videos(episode_id, length)
    print(f"decoded 3 cameras {videos[0].shape}", flush=True)

    client = Client(args.host, args.port, timeout=120)
    print(
        f"server step={client.metadata.get('checkpoint_step')} "
        f"sample_steps={client.metadata.get('sample_steps')} replan={args.replan_interval}",
        flush=True,
    )
    plans = 0

    def ground_truth_chunk(step: int):
        future = traj[step + 1 : step + 1 + CHUNK]
        chunk = np.full((CHUNK, 16), np.nan, dtype=np.float32)
        valid = np.zeros(CHUNK, dtype=bool)
        count = int(future.shape[0])
        if count:
            chunk[:count] = future
            valid[:count] = True
        return chunk, valid

    def infer(observation: dict) -> episode_openloop.InferenceResult:
        nonlocal plans
        step_index = int(observation["step"])
        obs = {
            "protocol": PROTOCOL,
            "prompt": PROMPT,
            "observation/state": np.ascontiguousarray(traj[step_index]),
        }
        for key, video in zip(IMAGE_KEYS, videos):
            obs[key] = np.ascontiguousarray(video[step_index])
        result = client.infer(obs)
        plans += 1
        if plans == 1 or plans % 20 == 0:
            print(f"  plan {plans} frame {step_index} {result['client_roundtrip_ms']:.0f} ms", flush=True)
        actions = np.asarray(result["actions"], dtype=np.float32)
        return episode_openloop.InferenceResult(actions=actions, inference_ms=float(result["client_roundtrip_ms"]))

    def provider(step_index: int):
        return {"step": int(step_index)}, *ground_truth_chunk(step_index)

    try:
        replay = episode_openloop.replay_episode(
            episode_id=episode_id,
            episode_length=length,
            action_dim=16,
            chunk_size=CHUNK,
            replan_interval=args.replan_interval,
            fps=FPS,
            step_provider=provider,
            infer_action_chunk=infer,
        )
    finally:
        client.close()

    plots = args.output_dir / "plots"
    episodes_dir = args.output_dir / "episodes"
    episode_openloop.save_episode_npz(replay, episodes_dir / f"episode_{episode_id:06d}.npz")
    episode_openloop.plot_episode_actions(
        replay, plots / f"episode_{episode_id:06d}_actions.png",
        replan_interval=args.replan_interval, joint_names=JOINT_NAMES,
    )
    episode_openloop.plot_episode_absolute_error(
        replay, plots / f"episode_{episode_id:06d}_abs_error.png", joint_names=JOINT_NAMES,
    )
    report = episode_openloop.aggregate_replays([replay])
    named_joints = [{"joint": name, **row} for row, name in zip(report["per_joint"], JOINT_NAMES)]
    summary = {
        "protocol": "openpi.episode_openloop",
        "action_space": "next absolute joint, left 7 + gripper, right 7 + gripper",
        "chunk_size": CHUNK,
        "replan_interval": args.replan_interval,
        "sample_steps": client.metadata.get("sample_steps"),
        "checkpoint_step": client.metadata.get("checkpoint_step"),
        "fps": FPS,
        "episode_ids": [episode_id],
        "tag": meta.get("tag"),
        "execution": report["execution"],
        "timing": report["timing"],
        "episodes": report["episodes"],
        "per_joint": named_joints,
        "horizon": report["horizon"],
    }
    episode_openloop.write_json(args.output_dir / "summary.json", summary)
    episode_openloop.write_csv_rows(args.output_dir / "episodes.csv", report["episodes"])
    episode_openloop.write_csv_rows(args.output_dir / "joints.csv", named_joints)
    episode_openloop.write_csv_rows(args.output_dir / "horizon.csv", report["horizon"])
    episode_openloop.plot_horizon_summary(
        report["horizon"], report["horizon_joint_mae"], plots / "horizon_error.png", joint_names=JOINT_NAMES,
    )
    metrics = replay.execution_metrics()
    print(
        f"episode {episode_id} mae={metrics['mae']:.4f} rmse={metrics['rmse']:.4f} "
        f"l2={metrics['mean_action_l2']:.4f} infer_ms={float(np.mean(replay.inference_ms)):.0f}",
        flush=True,
    )
    print(f"done output={args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
