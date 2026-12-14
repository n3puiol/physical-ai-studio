# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Build an SO-101 history-profile FLUX 3 policy from the released action base (real-weight OpenVINO runs).

``black-forest-labs/flux-3-action-base`` is an adaptation trunk, not a robot policy: it has no SO-101 action
heads. This builds the policy upstream fine-tuning starts from: the plugin's SO-101 recipe
(``recipes/so101.json``) with ``trunk_weights`` set to the base, so the DiT trunk (video, text and shared
action streams) carries the released weights and the embodiment heads take upstream's seeded reference
initialization. Upstream zeroes a fresh head's output layer, so its action velocity would be exactly zero and
the actions pure solver noise; to make the actions depend on the released trunk, the action output projection
gets a seeded Xavier draw instead (``--zero-action-head`` keeps upstream's init). The actions are therefore
an untrained head's, not meaningful robot commands, but every action token runs through the real trunk.
Representative SO-101 state/action ranges stand in for dataset statistics. The result is
saved as a standalone bfloat16 export (``config.json``, ``model.safetensors``, ``manifest.json``) whose
``video_vae_id``/``text_encoder_id`` point at the base's shared encoders.

Run with the OpenVINO (or native) worker interpreter, offline, with the base already in the HF cache::

    HF_HUB_OFFLINE=1 python make_trunk_policy.py OUT_DIR [--base SNAPSHOT_DIR]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# Representative SO-101 ranges in LeRobot's units (joint degrees, gripper 0-100), standing in for the dataset
# statistics training would compute: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper.
# Actions are joint deltas per step except the absolute gripper (recipe: joint_delta, absolute dim 5).
STATE_RANGE = {"q01": [-60.0, -100.0, -100.0, -90.0, -150.0, 0.0], "q99": [60.0, 100.0, 100.0, 90.0, 150.0, 60.0]}
ACTION_RANGE = {"q01": [-4.0, -4.0, -4.0, -4.0, -6.0, 0.0], "q99": [4.0, 4.0, 4.0, 4.0, 6.0, 60.0]}
# The plugin's default sampler (what a fine-tuned export carries; the recipe leaves it to training).
SAMPLER = {"sampler": "euler", "num_inference_steps": 4, "sampler_shift": 6.93, "guidance_scale": 3.0}
RECIPE = Path(__file__).resolve().parents[2] / "src" / "physicalai_flux3_policy_plugin" / "recipes" / "so101.json"
BASE_REPO = "black-forest-labs/flux-3-action-base"


def main() -> int:
    """Build and save the policy.

    Returns:
        Process exit status.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--base", type=Path, help="snapshot directory of the action base (default: HF cache)")
    parser.add_argument("--zero-action-head", action="store_true", help="keep upstream's zero output projection")
    parser.add_argument("--seed", type=int, default=0, help="seed of the action output projection")
    args = parser.parse_args()

    from flux_action.config import PolicyConfig
    from flux_action.models.text_encoder import MockTextEncoder
    from flux_action.policy import FluxActionPolicy

    if args.base is None:  # the cached snapshot (only the three components are needed, not the demo assets)
        from huggingface_hub import try_to_load_from_cache

        trunk = try_to_load_from_cache(BASE_REPO, "flux-3-action-base.safetensors")
        if not isinstance(trunk, str):
            msg = f"{BASE_REPO} is not in the Hugging Face cache; download it or pass --base."
            raise SystemExit(msg)
        args.base = Path(trunk).parent
    fields = json.loads(RECIPE.read_text(encoding="utf-8"))["policy"]
    fields.update(
        trunk_weights=str(args.base / "flux-3-action-base.safetensors"),
        video_vae_id=str(args.base / "video_vae.safetensors"),
        text_encoder_id=str(args.base / "text_encoder"),
        state_normalization=STATE_RANGE,
        action_normalization=ACTION_RANGE,
        **SAMPLER,
    )
    config = PolicyConfig(**fields)
    # The VAE and text encoder are not part of the export; stand-ins avoid loading them here.
    policy = FluxActionPolicy(config, video_vae=object(), text_encoder=MockTextEncoder())
    if not args.zero_action_head:
        import torch

        projection = policy.dit.final_layer[policy.modality].linear.weight
        weight = torch.empty(projection.shape)
        torch.nn.init.xavier_uniform_(weight, generator=torch.Generator().manual_seed(args.seed))
        with torch.no_grad():
            projection.copy_(weight)
    policy.save_pretrained(args.out)
    print(json.dumps({"out": str(args.out), "parameters": sum(p.numel() for p in policy.dit.parameters())}))  # ruff: ignore[print]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
