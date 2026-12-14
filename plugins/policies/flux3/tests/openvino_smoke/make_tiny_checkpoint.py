# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Build a tiny random-weight FLUX 3 standalone export for the OpenVINO smoke test.

Run with the OpenVINO worker interpreter (it needs ``torch``, ``transformers`` and ``flux_action``)::

    python make_tiny_checkpoint.py OUT_DIR [--qwen-dir DIR] [--profile history|default]

Writes ``OUT_DIR/policy`` (``config.json``, ``model.safetensors``, ``manifest.json``), a random full-width
video VAE (``OUT_DIR/video_vae.safetensors``; the VAE architecture is fixed upstream) and a tiny random
Qwen3-VL text encoder with the real tokenizer (``OUT_DIR/text_encoder``). The DiT is tiny (hidden 128),
with every weight drawn from N(0, 0.05) so no head is zero and the parity check is meaningful.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

OV_WORKER = Path(__file__).resolve().parents[2] / "src" / "physicalai_flux3_policy_plugin" / "ov_worker"
QWEN_REPO = "Qwen/Qwen3-VL-4B-Instruct"
TEXT_LAYERS = 32  # upstream stacks hidden states of layers 4, 8, ..., 32
TEXT_HIDDEN = 64


def _tiny_text_encoder(out: Path, qwen_dir: str | None) -> int:
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration

    source = qwen_dir or snapshot_download(
        QWEN_REPO, allow_patterns=["*.json", "*.txt"], local_files_only=os.environ.get("HF_HUB_OFFLINE") == "1"
    )
    config = AutoConfig.from_pretrained(source)
    text = config.text_config
    text.hidden_size = TEXT_HIDDEN
    text.intermediate_size = 128
    text.num_hidden_layers = TEXT_LAYERS
    text.num_attention_heads = 2
    text.num_key_value_heads = 1
    text.head_dim = 32
    text.rope_scaling = {**(text.rope_scaling or {}), "mrope_section": [6, 5, 5]}
    if getattr(text, "rope_parameters", None):
        text.rope_parameters = {**text.rope_parameters, "mrope_section": [6, 5, 5]}
    vision = config.vision_config
    vision.depth = 1
    vision.hidden_size = 32
    vision.intermediate_size = 64
    vision.num_heads = 2
    vision.out_hidden_size = TEXT_HIDDEN
    vision.deepstack_visual_indexes = []
    torch.manual_seed(0)
    model = Qwen3VLForConditionalGeneration(config).to(torch.bfloat16).eval()
    model.save_pretrained(out)
    AutoProcessor.from_pretrained(source).save_pretrained(out)
    return 8 * TEXT_HIDDEN


def _policy_config(profile: str, context_dim: int, *, vae: Path, text: Path) -> dict:
    dit = {
        "hidden_size": 128,
        "num_heads": 2,
        "depth": 2,
        "depth_single_blocks": 2,
        "context_in_dim": context_dim,
        "axes_dim": [16, 16, 16, 16],
    }
    common = {
        "action_dim": 6,
        "action_modality": "action",
        "dit_config": dit,
        "torch_dtype": "float32",
        "video_vae_id": str(vae),
        "text_encoder_id": str(text),
        "sampler": "euler",
        "num_inference_steps": 4,
        "sampler_shift": 6.93,
        "guidance_scale": 3.0,
        "action_normalization": {"q01": [-1.0] * 6, "q99": [1.0] * 6},
        "state_normalization": {"q01": [-1.0] * 6, "q99": [1.0] * 6},
    }
    if profile == "history":
        # The SO-101 recipe's layout at a canvas the VAE's 5x5 windows still fit (5x10 latents).
        return {
            **common,
            "camera_layout": "side_by_side",
            "camera_keys": ["images.scene", "images.wrist"],
            "canvas_hw": [160, 320],
            "inference_profile": "history",
            "n_obs_steps": 8,
            "history_snapshots": 2,
            "condition_on_past_actions": True,
            "video_position_fps": 24.0,
            "text_fixed_length": 320,
            "chunk_size": 42,
            "n_action_steps": 32,
            "fps": 30.0,
            "gripper_flip_dims": [],
            "action_parameterization": "joint_delta",
            "absolute_action_dims": [5],
        }
    return {
        **common,
        "camera_layout": "single",
        "camera_keys": ["images.wrist"],
        "canvas_hw": [160, 160],
        "chunk_size": 8,
        "n_action_steps": 8,
        "fps": 15.0,
        "gripper_flip_dims": [-1],
    }


def main() -> int:
    """Write the tiny policy, VAE and text encoder.

    Returns:
        Process exit status.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--qwen-dir")
    parser.add_argument("--profile", choices=("history", "default"), default="history")
    args = parser.parse_args()

    sys.path.insert(0, str(OV_WORKER))
    import flux3_ov_overrides  # the OpenVINO env has no NATTEN; the plugin's stub lets the VAE module import
    import torch

    flux3_ov_overrides.apply()
    from flux_action.config import PolicyConfig
    from flux_action.models.text_encoder import MockTextEncoder
    from flux_action.models.video_vae import ViTNormInference, ViTNormInferenceParams
    from flux_action.policy import FluxActionPolicy
    from safetensors.torch import save_file

    args.out.mkdir(parents=True, exist_ok=True)
    text_dir = args.out / "text_encoder"
    context_dim = _tiny_text_encoder(text_dir, args.qwen_dir) if not text_dir.is_dir() else 8 * TEXT_HIDDEN

    vae_path = args.out / "video_vae.safetensors"
    if not vae_path.is_file():
        torch.manual_seed(0)
        vae = ViTNormInference(ViTNormInferenceParams(use_compile=False, dtype="float32"))
        with torch.no_grad():
            for param in vae.parameters():
                param.normal_(0.0, 0.02)
        save_file({k: v.to(torch.bfloat16).contiguous() for k, v in vae.state_dict().items()}, str(vae_path))
        del vae

    config = PolicyConfig(**_policy_config(args.profile, context_dim, vae=vae_path, text=text_dir))
    policy = FluxActionPolicy(config, video_vae=object(), text_encoder=MockTextEncoder(context_dim))
    torch.manual_seed(1)
    with torch.no_grad():
        for param in policy.dit.parameters():
            param.normal_(0.0, 0.05)
    policy_dir = args.out / "policy"
    if policy_dir.exists():
        sys.exit(f"{policy_dir} exists")
    policy.save_pretrained(policy_dir)
    print(json.dumps({"policy": str(policy_dir), "context_dim": context_dim}))  # ruff: ignore[print]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
