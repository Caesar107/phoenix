"""Rokae dual-arm tea-snack windows for Joint96 post-training.

The package stores 16 real dimensions: left 7 joints, left gripper bit,
right 7 joints, right gripper bit. They scatter into canonical80 slots
0:7, 16, 40:47, and 56. Dexterous finger joints are not in the package.
Waist, left wrist, and right wrist fill camera slots 0, 1, and 2.
"""
from bisect import bisect_right
import hashlib
import io
import json
from pathlib import Path

import av
import numpy as np
import torch
from torch.utils.data import default_collate

from wam.embodiment_registry import EmbodimentRegistry

DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"

EMBODIMENT_ID = 11
EMBODIMENT_NAME = "realman_rmc_aida_l"
CONTRACT = "tea.rokae7_o6.dual16.joint96.v1"
REGISTRY = Path(__file__).resolve().parents[3] / "configs/embodiment_registry/local_robot37_arm18_capacity28_v1.json"
PROMPT_LEN = 128
CAMERAS = ("waist", "left", "right")


def _read_bytes(path):
    # ossfs returns EINVAL on seeks, so read the finished file in one pass.
    with open(path, "rb") as handle:
        return handle.read()


def _decode_video(path):
    frames = []
    with av.open(io.BytesIO(_read_bytes(path))) as container:
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
    if not frames:
        raise RuntimeError(f"empty video: {path}")
    video = np.stack(frames, axis=0)
    if video.ndim != 4 or video.shape[1:] != (256, 256, 3):
        raise RuntimeError(f"expected [T,256,256,3], got {video.shape} from {path}")
    return video


class TeaBimanualJoint96Dataset(torch.utils.data.Dataset):
    def __init__(self, root, text_cache_dir, is_training_set=True, embodiment_id=EMBODIMENT_ID, domain="tea_bimanual", **kwargs):
        del kwargs
        if domain != "tea_bimanual":
            raise ValueError(f"TeaBimanualJoint96Dataset domain must be tea_bimanual, got {domain}")
        self.root = Path(root)
        self.text_cache_dir = Path(text_cache_dir)
        self.is_training_set = bool(is_training_set)
        self.embodiment_id = int(embodiment_id)
        self.domain = domain
        self.embodiment_registry = EmbodimentRegistry(REGISTRY)
        if self.embodiment_registry.content["embodiments"][self.embodiment_id] != EMBODIMENT_NAME:
            raise ValueError("dual-arm tea uses the pretrained realman slot")
        info = json.loads((self.root / "meta/info.json").read_text())
        if info.get("contract") != CONTRACT:
            raise ValueError(f"unexpected package contract: {info.get('contract')}")
        stats = json.loads((self.root / "meta/stats.json").read_text())
        self.mean = torch.tensor(stats["mean"], dtype=torch.float32)
        self.std = torch.tensor(stats["std"], dtype=torch.float32).clamp_min(1e-3)
        if self.mean.shape != (16,) or self.std.shape != (16,):
            raise ValueError(f"expected 16-dim stats, got {tuple(self.mean.shape)}")
        # stats.json is L7, left gripper, R7, right gripper. A gripper mean outside
        # [0, 1] means the file was accumulated as L7, R7, lg, rg.
        for index, name in ((7, "left_gripper"), (15, "right_gripper")):
            value = float(self.mean[index])
            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"stats[{index}] {name} mean={value} is outside [0, 1]. "
                    "Rebuild stats.json in order L7, lg, R7, rg."
                )
        self.episodes = [json.loads(line) for line in (self.root / "meta/episodes.jsonl").read_text().splitlines() if line.strip()]
        if not self.episodes:
            raise ValueError(f"empty tea package: {self.root}")
        self._ranges = []
        cursor = 0
        for ep in self.episodes:
            count = max(0, int(ep["length"]) - 4)
            self._ranges.append((cursor, cursor + count))
            cursor += count
        self._ends = [end for _, end in self._ranges]
        if cursor <= 0:
            raise ValueError("no training windows")
        self._video_cache = {}
        self._traj_cache = {}
        dim_pad = torch.ones(80, dtype=torch.bool)
        dim_pad[0:7] = False
        dim_pad[16] = False
        dim_pad[40:47] = False
        dim_pad[56] = False
        self._dim_pad = dim_pad

    def __len__(self):
        return self._ends[-1]

    def set_epoch(self, epoch):
        del epoch

    @property
    def sample_episode_ranges(self):
        return tuple(self._ranges)

    def _locate(self, index):
        episode = bisect_right(self._ends, int(index))
        start = int(index) - self._ranges[episode][0]
        return episode, start

    def _traj(self, episode):
        cached = self._traj_cache.get(episode)
        if cached is None:
            path = self.root / "data" / f"episode_{episode:06d}.npz"
            with np.load(io.BytesIO(_read_bytes(path))) as blob:
                q = torch.from_numpy(np.asarray(blob["q"], dtype=np.float32))
                grip = torch.from_numpy(np.asarray(blob["grip"], dtype=np.float32))
            if q.ndim != 2 or q.shape[1] != 14 or grip.shape != (q.shape[0], 2):
                raise ValueError(f"expected arm (T,14) and binary grip (T,2) in {path}")
            if not torch.isin(grip, torch.tensor([0.0, 1.0])).all():
                raise ValueError(f"gripper must be 0/1 in {path}")
            cached = torch.cat([q[:, :7], grip[:, :1], q[:, 7:], grip[:, 1:]], dim=1)
            self._traj_cache[episode] = cached
        return cached

    def _videos(self, episode, length):
        cached = self._video_cache.get(episode)
        if cached is None:
            cached = []
            for name in CAMERAS:
                video = _decode_video(self.root / "videos" / f"episode_{episode:06d}_{name}.mp4")
                if len(video) != length:
                    raise RuntimeError(f"{name} video length {len(video)} != trajectory {length}")
                cached.append(video)
            self._video_cache = {episode: cached}
        return cached

    def _text(self, instruction):
        prompt = DEFAULT_PROMPT.format(task=instruction)
        hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        path = self.text_cache_dir / f"{hashed}.t5_len{PROMPT_LEN}.wan22ti2v5b.pt"
        if not path.is_file():
            raise FileNotFoundError(f"missing text cache for {instruction!r}: {path}")
        payload = torch.load(io.BytesIO(_read_bytes(path)), map_location="cpu", weights_only=True)
        context = payload["context"].to(dtype=torch.float32)
        mask = payload["mask"].bool()
        if context.shape != (PROMPT_LEN, 4096) or mask.shape != (PROMPT_LEN,):
            raise ValueError(f"bad text cache shape: {path}")
        context = context.clone()
        context[~mask] = 0
        return prompt, context, torch.ones_like(mask)

    def _scatter(self, values):
        out = values.new_zeros(values.shape[0], 80)
        norm = (values - self.mean) / self.std
        out[:, 0:7] = norm[:, 0:7]
        out[:, 16] = norm[:, 7]
        out[:, 40:47] = norm[:, 8:15]
        out[:, 56] = norm[:, 15]
        return out

    def __getitem__(self, index):
        episode, start = self._locate(index)
        meta = self.episodes[episode]
        length = int(meta["length"])
        traj = self._traj(episode)
        state_idx = np.minimum(start + np.arange(33), length - 1)
        action_idx = np.minimum(start + np.arange(32) + 1, length - 1)
        image_idx = np.minimum(start + np.arange(0, 33, 4), length - 1)
        videos = self._videos(episode, length)
        views = traj.new_zeros(3, 3, 9, 256, 256)
        for slot, video in enumerate(videos):
            frames = torch.from_numpy(video[image_idx]).permute(0, 3, 1, 2).contiguous().float()
            views[slot] = (frames / 127.5 - 1.0).permute(1, 0, 2, 3)
        camera_is_pad = torch.tensor([False, False, False])
        prompt, context, context_mask = self._text(meta["instruction"])
        action_is_pad = torch.from_numpy((start + np.arange(32) + 1) >= length)
        image_is_pad = torch.from_numpy((start + np.arange(0, 33, 4)) >= length)
        state = self._scatter(traj[state_idx])
        action = self._scatter(traj[action_idx])
        valid = ~action_is_pad[:, None] & ~self._dim_pad[None, :]
        return {
            "sample_id": int(self._ranges[episode][0] + start),
            "video": views,
            "camera_is_pad": camera_is_pad,
            "action": action.masked_fill(~valid, 0),
            "action_mask": valid,
            "action_is_pad": action_is_pad,
            "action_dim_is_pad": self._dim_pad.clone(),
            "proprio": state[:1].masked_fill(self._dim_pad[None, :], 0),
            "proprio_is_pad": torch.zeros(1, dtype=torch.bool),
            "proprio_dim_is_pad": self._dim_pad.clone(),
            "image_is_pad": image_is_pad,
            "prompt": prompt,
            "context": context,
            "context_mask": context_mask,
            "video_layout": "latent_horizontal",
            "video_view_names": "main|left|right",
            "embodiment_id": torch.tensor(self.embodiment_id, dtype=torch.long),
        }

    def collate_fn(self, batch):
        prompts = [row.pop("prompt") for row in batch]
        layouts = [row.pop("video_layout") for row in batch]
        names = [row.pop("video_view_names") for row in batch]
        collated = default_collate(batch)
        collated["prompt"] = prompts
        collated["video_layout"] = layouts
        collated["video_view_names"] = names
        return collated
