#!/usr/bin/env python3
"""Tea-snack16 inference client: receive and record commands without driving hardware."""
import argparse
import inspect
import json
from pathlib import Path
import sys
import time
import uuid

import numpy as np

ROOT = Path(__file__).resolve().parent
PKG = ROOT.parent
sys.path.insert(0, str(PKG / "vendor"))
sys.path.insert(0, str(ROOT))
from openpi_client import msgpack_numpy
from websockets.sync.client import connect

try:
    from contract import (
        ACTION_DIM,
        ACTION_HORIZON,
        CONTRACT,
        JOINT_NAMES,
        PROTOCOL,
        STATE_DIM,
        validate_actions,
        validate_observation,
    )
except ImportError:
    from joint26.contract import (
        ACTION_DIM,
        ACTION_HORIZON,
        CONTRACT,
        JOINT_NAMES,
        PROTOCOL,
        STATE_DIM,
        validate_actions,
        validate_observation,
    )


class Client:
    def __init__(self, host="127.0.0.1", port=8000, timeout=120):
        self.timeout = timeout
        options = {
            "compression": None,
            "max_size": 8 * 1024 * 1024,
            "open_timeout": 10,
            "close_timeout": 2,
        }
        if "proxy" in inspect.signature(connect).parameters:
            options["proxy"] = None
        self.ws = connect(f"ws://{host}:{port}", **options)
        try:
            self.metadata = msgpack_numpy.unpackb(self.ws.recv(timeout=timeout))
            policy = self.metadata.get("policy")
            protocol = self.metadata.get("protocol")
            if protocol != PROTOCOL and policy != PROTOCOL:
                raise ValueError(
                    "Server has an incompatible model contract; "
                    f"need {PROTOCOL}, got protocol={protocol!r} policy={policy!r}"
                )
            if "state_dim" in self.metadata and int(self.metadata["state_dim"]) != STATE_DIM:
                raise ValueError(
                    f"Server state_dim={self.metadata.get('state_dim')} != {STATE_DIM}"
                )
            if int(self.metadata.get("action_dim", -1)) != ACTION_DIM:
                raise ValueError(
                    f"Server action_dim={self.metadata.get('action_dim')} != {ACTION_DIM}"
                )
            # Prefer server horizon if present (still validate responses).
            self.action_horizon = int(
                self.metadata.get("action_horizon", ACTION_HORIZON)
            )
        except Exception:
            self.ws.close()
            raise

    def infer(self, observation, action_prefix=None):
        validate_observation(observation)
        request = {**observation, "request_id": uuid.uuid4().hex}
        if action_prefix is not None and len(np.asarray(action_prefix)):
            request["action_prefix"] = np.ascontiguousarray(action_prefix, dtype=np.float32)
        before = time.monotonic_ns()
        self.ws.send(msgpack_numpy.packb(request))
        response = self.ws.recv(timeout=self.timeout)
        after = time.monotonic_ns()
        if isinstance(response, str):
            raise RuntimeError("Inference service rejected the request: " + response[-3000:])
        result = msgpack_numpy.unpackb(response)
        if result.get("request_id") not in (None, request["request_id"]):
            # some servers omit request_id echo; only fail on mismatch
            if result.get("request_id") != request["request_id"]:
                raise ValueError("Response request id mismatch")
        result["actions"] = validate_actions(result["actions"])
        result["client_roundtrip_ms"] = (after - before) / 1e6
        return result

    def close(self):
        self.ws.close()


def fixture_observation(path, task=None):
    from contract import PROMPT

    with np.load(path, allow_pickle=False) as source:
        obs = {key: source[key] for key in ["observation/state", *CONTRACT["image_keys"].values()]}
    obs["protocol"] = PROTOCOL
    obs["prompt"] = PROMPT
    # Old fixtures may be 26-D; refuse rather than silently truncate.
    state = np.asarray(obs["observation/state"], dtype=np.float32).reshape(-1)
    if state.size != STATE_DIM:
        raise ValueError(f"fixture state dim {state.size}, need {STATE_DIM}")
    obs["observation/state"] = state
    return obs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--task", default="tea")
    parser.add_argument(
        "--fixture",
        type=Path,
        default=PKG / "assets" / "joint26_real_observation.npz",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    client = Client(args.host, args.port)
    print("CHECKPOINT", client.metadata.get("checkpoint"))
    print("protocol", client.metadata.get("protocol"))
    try:
        obs = fixture_observation(args.fixture, args.task)
    except Exception as exc:
        print(f"fixture unavailable ({exc}); using zeros")
        img = np.zeros((256, 256, 3), dtype=np.uint8)
        obs = {
            "protocol": PROTOCOL,
            "observation/image": img,
            "observation/wrist_image_left": img.copy(),
            "observation/wrist_image_right": img.copy(),
            "observation/state": np.zeros((STATE_DIM,), dtype=np.float32),
            "prompt": CONTRACT["prompt"],
        }
    out = []
    for i in range(args.steps):
        result = client.infer(obs)
        acts = result["actions"]
        print(f"step {i}: actions {acts.shape} roundtrip_ms={result['client_roundtrip_ms']:.1f}")
        out.append(acts)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.output, actions=np.stack(out))
        print("wrote", args.output)
    client.close()


if __name__ == "__main__":
    raise SystemExit(main())
