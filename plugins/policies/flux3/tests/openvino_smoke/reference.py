# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Native PyTorch float32 reference for the OpenVINO smoke test.

Runs upstream ``FluxActionPolicy.select_action`` on the CPU over recorded observations, the way the native
worker loads a package (``from_pretrained``, ``prepare_inference(compile=False)``, which keeps the float32
reference DiT on CPU), with the video VAE in float32. Use the native worker interpreter (real NATTEN on the
CPU) or, without NATTEN, any interpreter with ``flux_action`` (the plugin's pure-PyTorch neighborhood
attention is installed then)::

    python reference.py POLICY_DIR OBSERVATIONS.npz OUT.npz --seed 7 [--dit-float32]

``--dit-float32`` upcasts a bfloat16 checkpoint's DiT to float32 one parameter at a time (``policy.float()``
would hold both copies and also upcast the text encoder, which both paths run in bfloat16).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import resource
import sys
import time
from pathlib import Path

OV_WORKER = Path(__file__).resolve().parents[2] / "src" / "physicalai_flux3_policy_plugin" / "ov_worker"


class _Float32Frames:
    """``VideoVAE`` with float32 weights; upstream feeds it bfloat16 frames."""

    def __init__(self, vae: object) -> None:
        self._vae = vae

    @property
    def module(self) -> object:
        return self._vae.module

    def encode_frame(self, frame):  # noqa: ANN001, ANN201
        return self._vae.encode_frame(frame.float())


def main() -> int:
    """Run the reference and write its actions.

    Returns:
        Process exit status.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("policy", type=Path)
    parser.add_argument("observations", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dit-float32", action="store_true", help="upcast a bfloat16 DiT to float32")
    parser.add_argument("--sampler", type=json.loads, default={}, help="JSON sampler settings to apply")
    args = parser.parse_args()

    natten = importlib.util.find_spec("natten") is not None
    if not natten:
        sys.path.insert(0, str(OV_WORKER))
        import flux3_ov_overrides

        flux3_ov_overrides.apply()
    import numpy as np
    import torch
    from flux_action.policy import FluxActionPolicy

    torch.set_num_threads(max(1, torch.get_num_threads()))
    policy = FluxActionPolicy.from_pretrained(args.policy, device="cpu")
    if args.dit_float32:
        for module in policy.dit.modules():
            for name, param in list(module._parameters.items()):
                if param is not None and param.dtype != torch.float32:
                    module._parameters[name] = torch.nn.Parameter(param.data.float(), requires_grad=False)
                    del param
        policy.set_compute_dtype(None)
    policy.video_vae.module.float()
    policy.frozen.video_vae = _Float32Frames(policy.video_vae)
    policy.config.inference_seed = args.seed
    for key, value in args.sampler.items():  # e.g. the settings an OpenVINO package was exported with
        setattr(policy.config, key, value)
    prepared = policy.prepare_inference(compile=False)
    assert not prepared, "expected upstream's float32 reference path on the CPU"
    policy.reset()

    data = np.load(args.observations)
    task = str(data["task"])
    cameras = [key for key in data.files if key.startswith("images.")]
    actions, seconds = [], []
    for tick in range(data["state"].shape[0]):
        batch = {"task": [task], "state": torch.from_numpy(data["state"][tick])[None]}
        for key in cameras:
            batch[key] = torch.from_numpy(data[key][tick]).permute(2, 0, 1)[None].contiguous()
        started = time.perf_counter()
        with torch.no_grad():
            actions.append(policy.select_action(batch).float().numpy().reshape(-1))
        seconds.append(time.perf_counter() - started)
        if (tick + 1) % policy.config.n_action_steps == 0:  # keep finished chunks if a long run stops early
            np.savez(args.out, actions=np.stack(actions), seconds=np.asarray(seconds))
    np.savez(args.out, actions=np.stack(actions), seconds=np.asarray(seconds))
    report = {
        "natten": natten,
        "ticks": len(actions),
        "dit_dtype": str(next(policy.dit.parameters()).dtype),
        "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2),
    }
    print(json.dumps(report))  # ruff: ignore[print]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
