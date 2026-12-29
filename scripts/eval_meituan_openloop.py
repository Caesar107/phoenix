#!/usr/bin/env python3
"""Open-loop episode replay for the meituan Joint96 policy.

Matches the OpenPI episode open-loop protocol: at each replan the policy sees
the recorded observation, predicts one action chunk, and only the first N
actions are scored as executed. Later replans read the recorded observation
again. Predicted actions never change the observations.

The checkpoint and dataset are read straight from their paths. ossfs rejects
seeks, so each file is read in one pass into memory. Nothing is copied to NAS.
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
OPENPI_SRC = Path("/mnt/workspace/zml/code/robot_policy_lab/frameworks/openpi/src")
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(OPENPI_SRC)]

from openpi.eval import episode_openloop  # noqa: E402
from wam.datasets.meituan_joint96 import MeituanJoint96Dataset  # noqa: E402
from wam.inference.frame_joint import infer_frame_joint_window  # noqa: E402
from wam.inference.robocasa_joint96 import instantiate_checkpoint_model  # noqa: E402
from wam.training.checkpoint import _load_joint96_checkpoint  # noqa: E402
from wam.utils.config_resolvers import register_default_resolvers  # noqa: E402

CHUNK = 32
FPS = 30.0
JOINT_NAMES = [
    "right_j1 (rad)",
    "right_j2 (rad)",
    "right_j3 (rad)",
    "right_j4 (rad)",
    "right_j5 (rad)",
    "right_j6 (rad)",
    "gripper (0=open, 1=closed)",
]


def read_bytes(path: Path) -> bytes:
    with path.open("rb") as handle:
        return handle.read()


def load_config(path: Path):
    register_default_resolvers()
    return OmegaConf.load(io.StringIO(read_bytes(path).decode()))


def load_checkpoint(path: Path):
    return torch.load(io.BytesIO(read_bytes(path)), map_location="cpu", weights_only=False)


def physical_action(dataset: MeituanJoint96Dataset, normalized: torch.Tensor) -> np.ndarray:
    values = torch.cat([normalized[:, 40:46], normalized[:, 56:57]], dim=1)
    mean = dataset.mean.to(values.device)
    std = dataset.std.to(values.device)
    return (values * std + mean).numpy().astype(np.float32)


class EpisodeView:
    def __init__(self, dataset: MeituanJoint96Dataset, episode_id: int):
        meta = dataset.episodes[episode_id]
        self.episode_id = episode_id
        self.length = int(meta["length"])
        self.traj = dataset._traj(episode_id)
        self.video = dataset._video(episode_id)
        self.prompt, self.context, self.context_mask = dataset._text(meta["instruction"])
        self.dim_pad = dataset._dim_pad

    def ground_truth_chunk(self, step: int) -> tuple[np.ndarray, np.ndarray]:
        # Training labels the action at observation t as the next absolute joint.
        future = self.traj[step + 1 : step + 1 + CHUNK]
        chunk = np.full((CHUNK, 7), np.nan, dtype=np.float32)
        valid = np.zeros(CHUNK, dtype=bool)
        count = int(future.shape[0])
        if count:
            chunk[:count] = future.numpy()
            valid[:count] = True
        return chunk, valid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--text-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episodes", default="")
    parser.add_argument("--episode-count", type=int, default=4)
    parser.add_argument("--episode-seed", type=int, default=42)
    parser.add_argument("--replan-interval", type=int, default=10)
    parser.add_argument("--sample-steps", type=int, default=10)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    episode_openloop.validate_replan_interval(args.replan_interval, CHUNK)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("reading checkpoint from OSS", flush=True)
    payload = load_checkpoint(args.checkpoint)
    step = int(payload.get("step") or -1)
    cfg = load_config(args.config)
    print(f"building model, checkpoint step={step}", flush=True)
    model = instantiate_checkpoint_model(cfg.model, args.device)
    _load_joint96_checkpoint(model, payload)
    del payload
    model.set_runtime_device(args.device)
    model.mot.to(device=args.device, dtype=model.torch_dtype)
    if model.proprio_encoder is not None:
        model.proprio_encoder.to(device=args.device, dtype=model.torch_dtype)
    if model.action_proprio_encoder is not None:
        model.action_proprio_encoder.to(device=args.device, dtype=model.torch_dtype)
    model.eval()

    dataset = MeituanJoint96Dataset(args.data_root, args.text_cache)
    available = list(range(len(dataset.episodes)))
    selected = episode_openloop.select_episode_ids(
        available,
        specification=args.episodes or None,
        count=args.episode_count,
        seed=args.episode_seed,
    )
    print(f"episodes={selected} replan={args.replan_interval} sample_steps={args.sample_steps}", flush=True)
    replays = []
    plots = args.output_dir / "plots"
    episodes_dir = args.output_dir / "episodes"
    for episode_id in selected:
        view = EpisodeView(dataset, episode_id)
        mean = dataset.mean
        std = dataset.std
        dim_pad = dataset._dim_pad

        def infer(observation: dict, view=view) -> episode_openloop.InferenceResult:
            step_index = int(observation["step"])
            frame = torch.from_numpy(np.ascontiguousarray(view.video[step_index])).permute(2, 0, 1).float()
            slots = frame.new_full((1, 3, 3, 256, 256), -1.0)
            slots[0, 2] = frame / 127.5 - 1.0
            state = view.traj[step_index : step_index + 1]
            proprio = state.new_zeros(1, 80)
            norm = (state - mean) / std
            proprio[:, 40:46] = norm[:, :6]
            proprio[:, 56] = norm[:, 6]
            started = time.perf_counter()
            result = infer_frame_joint_window(
                model,
                prompt=None,
                input_image=slots,
                num_frames=9,
                action_horizon=CHUNK,
                proprio=proprio,
                context=view.context,
                context_mask=view.context_mask,
                camera_is_pad=torch.tensor([[True, True, False]]),
                action_dim_is_pad=dim_pad[None],
                proprio_dim_is_pad=dim_pad[None],
                embodiment_ids=torch.tensor([11], dtype=torch.long, device=model.device),
                num_inference_steps=args.sample_steps,
                seed=args.episode_seed,
                video_layout="latent_horizontal",
                video_view_names="main|left|right",
                decode_video=False,
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            actions = physical_action(dataset, result["action"])
            if not np.isfinite(actions).all():
                raise RuntimeError(f"non-finite action at episode {episode_id} frame {step_index}")
            return episode_openloop.InferenceResult(actions=actions, inference_ms=elapsed_ms)

        def provider(step_index: int, view=view):
            return {"step": int(step_index)}, *view.ground_truth_chunk(step_index)

        print(f"replay episode {episode_id} length={view.length}", flush=True)
        replay = episode_openloop.replay_episode(
            episode_id=episode_id,
            episode_length=view.length,
            action_dim=7,
            chunk_size=CHUNK,
            replan_interval=args.replan_interval,
            fps=FPS,
            step_provider=provider,
            infer_action_chunk=infer,
        )
        replays.append(replay)
        episode_openloop.save_episode_npz(replay, episodes_dir / f"episode_{episode_id:06d}.npz")
        episode_openloop.plot_episode_actions(
            replay, plots / f"episode_{episode_id:06d}_actions.png",
            replan_interval=args.replan_interval, joint_names=JOINT_NAMES,
        )
        episode_openloop.plot_episode_absolute_error(
            replay, plots / f"episode_{episode_id:06d}_abs_error.png", joint_names=JOINT_NAMES,
        )
        metrics = replay.execution_metrics()
        print(
            f"episode {episode_id} mae={metrics['mae']:.4f} rmse={metrics['rmse']:.4f} "
            f"l2={metrics['mean_action_l2']:.4f} infer_ms={float(np.mean(replay.inference_ms)):.0f}",
            flush=True,
        )
        dataset._video_cache.clear()
        dataset._traj_cache.clear()

    report = episode_openloop.aggregate_replays(replays)
    named_joints = []
    for row, name in zip(report["per_joint"], JOINT_NAMES):
        named_joints.append({"joint": name, **row})
    summary = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": step,
        "protocol": "openpi.episode_openloop",
        "action_space": "next absolute joint, right arm 6 + gripper",
        "chunk_size": CHUNK,
        "replan_interval": args.replan_interval,
        "sample_steps": args.sample_steps,
        "fps": FPS,
        "episode_ids": selected,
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
    episode_openloop.plot_episode_rmse(report["episodes"], plots / "episode_rmse.png")
    print(
        f"done mae={report['execution']['mae']:.4f} rmse={report['execution']['rmse']:.4f} "
        f"output={args.output_dir}",
        flush=True,
    )


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("DIFFSYNTH_SKIP_DOWNLOAD", "true")
    main()
