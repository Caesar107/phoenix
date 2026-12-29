"""Encode the meituan instructions with the Wan UMT5 encoder."""
import hashlib
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path("/mnt/workspace/zml/code/Phoenix-MWA-posttrain")
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", "/mnt/oss/zml/models/Phoenix-MWA")
os.environ.setdefault("DIFFSYNTH_SKIP_DOWNLOAD", "true")

from wam.model.backbones.wan22.helpers.loader import _load_registered_model, _resolve_configs

DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"
from wam.model.backbones.wan22.wan_video_text_encoder import HuggingfaceTokenizer

DATA = Path(os.environ.get("MEITUAN_DATA_ROOT", "/mnt/oss/zml/datasets/meituan_office_joint96"))
CACHE = Path(os.environ.get("MEITUAN_TEXT_CACHE", str(DATA / "text")))
CONTEXT_LEN = 128


def prompts():
    found = {"meituan pick"}
    path = DATA / "meta" / "episodes.jsonl"
    if path.is_file():
        for line in path.read_text().splitlines():
            if line.strip():
                found.add(json.loads(line).get("instruction") or "meituan pick")
    return [DEFAULT_PROMPT.format(task=task) for task in sorted(found)]


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    _, text_config, _, tokenizer_config = _resolve_configs(
        model_id="Wan-AI/Wan2.2-TI2V-5B",
        tokenizer_model_id="Wan-AI/Wan2.1-T2V-1.3B",
        redirect_common_files=True,
    )
    text_config.download_if_necessary()
    tokenizer_config.download_if_necessary()
    device = "cuda:1" if torch.cuda.device_count() > 1 else "cuda"
    encoder = _load_registered_model(
        text_config.path, "wan_video_text_encoder", torch_dtype=torch.bfloat16, device=device,
    ).eval()
    tokenizer = HuggingfaceTokenizer(
        name=tokenizer_config.path, seq_len=CONTEXT_LEN, clean="whitespace", use_fast=True,
    )
    todo = prompts()
    print(f"encoding {len(todo)} prompts on {device}", flush=True)
    with torch.no_grad():
        ids, mask = tokenizer(todo, return_mask=True, add_special_tokens=True)
        context = encoder(ids.to(device), mask.to(device=device, dtype=torch.bool))
    for i, prompt in enumerate(todo):
        hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        path = CACHE / f"{hashed}.t5_len{CONTEXT_LEN}.wan22ti2v5b.pt"
        payload = {
            "context": context[i].detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
            "mask": mask[i].detach().to(device="cpu", dtype=torch.bool).contiguous(),
        }
        if payload["context"].shape != (CONTEXT_LEN, 4096):
            raise SystemExit(f"unexpected context shape {tuple(payload['context'].shape)}")
        torch.save(payload, path)
        print(path, flush=True)


if __name__ == "__main__":
    main()
