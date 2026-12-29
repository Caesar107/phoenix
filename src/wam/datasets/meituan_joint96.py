"""Single right-arm RM65 + O6 windows for Joint96 post-training.

The package stores 7 real dimensions. They are scattered into canonical80
slots 40:46 (arm) and 56 (gripper). The left arm stays padded. The only
camera fills slot 2 (right wrist); slots 0 and 1 are padded.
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
REGISTRY = Path(__file__).resolve().parents[3] / "configs/embodiment_registry/local_robot37_arm18_capacity28_v1.json"
PROMPT_LEN = 128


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


class MeituanJoint96Dataset(torch.utils.data.Dataset):
    def __init__(self, root, text_cache_dir, is_training_set=True, embodiment_id=EMBODIMENT_ID, domain="meituan", **kwargs):
        del kwargs
        if domain != "meituan":
            raise ValueError(f"MeituanJoint96Dataset domain must be meituan, got {domain}")
        self.root = Path(root)
        self.text_cache_dir = Path(text_cache_dir)
        self.is_training_set = bool(is_training_set)
        self.embodiment_id = int(embodiment_id)
        self.domain = domain
        self.embodiment_registry = EmbodimentRegistry(REGISTRY)
        if self.embodiment_registry.content["embodiments"][self.embodiment_id] != EMBODIMENT_NAME:
            raise ValueError("RM65 uses the pretrained realman slot")
        info = json.loads((self.root / "meta/info.json").read_text())
        if info.get("contract") != "meituan.rm65_o6.right7.joint96.v1":
            raise ValueError(f"unexpected package contract: {info.get('contract')}")
        stats = json.loads((self.root / "meta/stats.json").read_text())
        self.mean = torch.tensor(stats["mean"], dtype=torch.float32)
        self.std = torch.tensor(stats["std"], dtype=torch.float32).clamp_min(1e-3)
        self.episodes = [json.loads(line) for line in (self.root / "meta/episodes.jsonl").read_text().splitlines() if line.strip()]
        if not self.episodes:
            raise ValueError(f"empty meituan package: {self.root}")
        self._ranges = []
        cursor = 0
        for ep in self.episodes:
            count = max(0, int(ep["length"]) - 4)
            self._ranges.append((cursor, cursor + count))
            cursor += count
        self._ends = [end for _, end in self._ranges]
        if cursor <= 0:
            raise ValueError("no training windows")
        self.instruction_balance = bool(info.get("instruction_balance"))
        self._balance_buckets = None
        self._balance_len = cursor
        if self.instruction_balance:
            buckets = {}
            for episode, (start, end) in enumerate(self._ranges):
                instruction = self.episodes[episode].get("instruction") or info.get("instruction_default")
                buckets.setdefault(instruction, []).extend(range(start, end))
            if len(buckets) < 2 or any(len(bucket) == 0 for bucket in buckets.values()):
                raise ValueError("instruction_balance needs windows for at least two instructions")
            self._balance_buckets = [buckets[key] for key in sorted(buckets)]
            self._balance_len = len(self._balance_buckets) * max(len(bucket) for bucket in self._balance_buckets)
        self._video_cache = {}
        self._traj_cache = {}
        dim_pad = torch.ones(80, dtype=torch.bool)
        dim_pad[40:46] = False
        dim_pad[56] = False
        self._dim_pad = dim_pad

    def __len__(self):
        return self._balance_len if self.instruction_balance else self._ends[-1]

    def _real_index(self, index):
        if not self.instruction_balance:
            return int(index)
        bucket = self._balance_buckets[int(index) % len(self._balance_buckets)]
        return bucket[(int(index) // len(self._balance_buckets)) % len(bucket)]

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
            cached = torch.cat([q, grip[:, None]], dim=1)
            self._traj_cache[episode] = cached
        return cached

    def _video(self, episode):
        cached = self._video_cache.get(episode)
        if cached is None:
            cached = _decode_video(self.root / "videos" / f"episode_{episode:06d}.mp4")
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
        out[:, 40:46] = norm[:, :6]
        out[:, 56] = norm[:, 6]
        return out

    def __getitem__(self, index):
        episode, start = self._locate(self._real_index(index))
        meta = self.episodes[episode]
        length = int(meta["length"])
        traj = self._traj(episode)
        state_idx = np.minimum(start + np.arange(33), length - 1)
        action_idx = np.minimum(start + np.arange(32) + 1, length - 1)
        image_idx = np.minimum(start + np.arange(0, 33, 4), length - 1)
        video = self._video(episode)
        frames = torch.from_numpy(video[image_idx]).permute(0, 3, 1, 2).contiguous().float()
        frames = frames / 127.5 - 1.0
        view = frames.permute(1, 0, 2, 3)  # [C,T,H,W]
        views = view.new_zeros(3, 3, 9, 256, 256)
        views[2] = view
        camera_is_pad = torch.tensor([True, True, False])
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
