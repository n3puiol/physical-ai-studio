# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Real-width, reduced-depth OpenVINO export and latency benchmark (random weights).

Run with the OpenVINO worker interpreter::

    python bench_widths.py WORK_DIR --vae VIDEO_VAE.safetensors [--depth 1] [--joint-depth 2]
        [--weights int8_asym] [--devices GPU,CPU]

Builds a FLUX 3 DiT with the released widths (hidden 3072, 24 heads, MLP 9216, 20480-wide text context) but
*depth* early blocks per stream and *joint_depth* joint blocks (released: 5 and 28), on the SO-101 recipe's
shapes (side-by-side 256x512 canvas, 8-step history with 2 snapshots, chunk 42, 320 text tokens). Exports it
with the plugin's export worker (including its float32 verification) and times every graph on each device
with random inputs of the exported shapes. Prints a JSON report; compare two depths to get per-block costs.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

OV_WORKER = Path(__file__).resolve().parents[2] / "src" / "physicalai_flux3_policy_plugin" / "ov_worker"


def _policy(out: Path, vae: Path, depth: int, joint_depth: int) -> Path:
    import torch
    from flux_action.config import PolicyConfig
    from flux_action.models.text_encoder import MockTextEncoder
    from flux_action.policy import FluxActionPolicy

    policy_dir = out / f"policy-d{depth}-j{joint_depth}"
    if policy_dir.is_dir():
        return policy_dir
    config = PolicyConfig(
        action_dim=6,
        dit_config={"depth": depth, "depth_single_blocks": joint_depth},
        video_vae_id=str(vae),
        text_encoder_id="unused",
        camera_layout="side_by_side",
        camera_keys=("images.scene", "images.wrist"),
        canvas_hw=(256, 512),
        inference_profile="history",
        n_obs_steps=8,
        history_snapshots=2,
        condition_on_past_actions=True,
        video_position_fps=24.0,
        text_fixed_length=320,
        chunk_size=42,
        n_action_steps=32,
        fps=30.0,
        gripper_flip_dims=(),
        action_parameterization="joint_delta",
        absolute_action_dims=(5,),
        sampler="euler",
        num_inference_steps=4,
        sampler_shift=6.93,
        guidance_scale=3.0,
    )
    policy = FluxActionPolicy(config, video_vae=object(), text_encoder=MockTextEncoder())
    torch.manual_seed(0)
    with torch.no_grad():
        for param in policy.dit.parameters():
            param.normal_(0.0, 0.02)
    policy.save_pretrained(policy_dir)
    return policy_dir


def _bench(xml: Path, device: str, repeats: int) -> dict[str, float]:
    import numpy as np
    import openvino as ov

    core = ov.Core()
    model = core.read_model(xml)
    started = time.perf_counter()
    compiled = core.compile_model(model, device, {"INFERENCE_PRECISION_HINT": "f16" if device == "GPU" else "f32"})
    compile_seconds = time.perf_counter() - started
    rng = np.random.default_rng(0)
    feed = {}
    for port in compiled.inputs:
        shape = list(port.get_shape())
        value = rng.standard_normal(shape).astype(np.float32)
        feed[port.get_any_name()] = np.clip(value, -1, 1) if "rope" in port.get_any_name() else value * 0.1
    request = compiled.create_infer_request()
    request.infer(feed)
    times = []
    for _ in range(repeats):
        started = time.perf_counter()
        request.infer(feed)
        times.append(time.perf_counter() - started)
    return {"median_ms": round(float(np.median(times)) * 1000, 2), "compile_s": round(compile_seconds, 1)}


def main() -> int:
    """Export and benchmark.

    Returns:
        Process exit status.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("--vae", type=Path, required=True)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--joint-depth", type=int, default=2)
    parser.add_argument("--weights", default="int8_asym")
    parser.add_argument("--devices", default="GPU,CPU")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    sys.path.insert(0, str(OV_WORKER))
    import flux3_ov_overrides

    flux3_ov_overrides.apply()
    import flux3_ov_export

    args.work.mkdir(parents=True, exist_ok=True)
    policy_dir = _policy(args.work, args.vae, args.depth, args.joint_depth)
    out = args.work / f"ov-d{args.depth}-j{args.joint_depth}-{args.weights}"
    started = time.perf_counter()
    if not (out / flux3_ov_export.METADATA_FILE).is_file():
        flux3_ov_export.export(
            None, output_dir=str(out), model_dir=str(policy_dir), frame_hw=(256, 256), weights=args.weights
        )
    metadata = json.loads((out / flux3_ov_export.METADATA_FILE).read_text(encoding="utf-8"))
    report = {
        "depth": args.depth,
        "joint_depth": args.joint_depth,
        "weights": args.weights,
        "export_seconds": round(time.perf_counter() - started, 1),
        "export_max_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2),
        "shapes": metadata["shapes"],
        "verification": {
            name: {key: f"{value['max_abs_diff']:.2e}/{value['max_abs_ref']:.2e}" for key, value in outputs.items()}
            for name, outputs in metadata.get("verification", {}).get("graphs", {}).items()
            if name != "dit_text"
        },
        "chunk_verification": metadata.get("verification", {}).get("chunk"),
        "ir_mb": {path.stem: round(path.stat().st_size / 2**20, 1) for path in sorted(out.glob("*.bin"))},
        "latency": {},
    }
    for device in args.devices.split(","):
        for name in ("vae_encoder", "dit_text", "dit_observation", "dit_step"):
            report["latency"][f"{device}:{name}"] = _bench(out / f"{name}.xml", device, args.repeats)
    print(json.dumps(report, indent=1))  # ruff: ignore[print]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
