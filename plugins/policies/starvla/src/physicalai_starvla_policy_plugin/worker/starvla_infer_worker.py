# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Serve StarVLA inference requests inside a ``physicalai.isolate.Worker``.

Loads a native package with upstream's ``PolicyServerWrapper``, which builds the model and
unnormalizes its actions with the training statistics. The package's robot mapping is checked
against the checkpoint's training DataConfig before the first prediction.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import starvla_mapping as mapping
import starvla_patches as patches

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np


class InferenceServer:
    """Hold one loaded StarVLA policy and serve ``isolate.Worker`` RPC calls."""

    def __init__(self) -> None:
        """Create a server with no policy loaded."""
        self.policy: Any = None
        self.processor: Any = None
        self.io: dict[str, Any] = {}
        self.uses_state = False

    def load(self, artifact: str, descriptor: dict[str, Any], device: str) -> dict[str, Any]:
        """Load a data-only checkpoint and check the complete robot mapping.

        Returns:
            The device and load time.

        Raises:
            ValueError: If model metadata, device, or robot mapping is unsupported.
        """
        patches.restrict_remote_code()
        patches.restore_qwen3_vl_hidden_states()
        import torch
        from deployment.model_server.policy_wrapper import PolicyServerWrapper
        from omegaconf import OmegaConf

        started = time.monotonic()
        root = Path(artifact)
        checkpoint = patches.package_checkpoint(root, descriptor)
        cfg = OmegaConf.load(root / "model" / "config.yaml")
        # The host validated the descriptor's framework and started its environment.
        if cfg.framework.name != descriptor["policy"]:
            msg = "The package's checkpoint config and descriptor name different StarVLA frameworks."
            raise ValueError(msg)
        if device == "auto":
            device = "cuda"
        if not device.startswith("cuda") or not torch.cuda.is_available():
            msg = "StarVLA inference requires CUDA."
            raise ValueError(msg)
        # Upstream picks its VLM, and enables action tokens, by substrings of this folder name.
        folder = descriptor.get("backbone", "Qwen3-VL")
        backbone = (root / folder).resolve(strict=True)
        # World-model frameworks load their backbone from framework.world_model.base_wm.
        world_models = {name for name, _pipeline in patches.models.WORLD_MODELS.values()}
        key = "framework.world_model.base_wm" if folder in world_models else "framework.qwenvl.base_vlm"
        if descriptor.get("fast_tokenizer"):
            patches.use_fast_tokenizer((root / descriptor["fast_tokenizer"]).resolve(strict=True))
        policy = PolicyServerWrapper(
            str(checkpoint),
            device=device,
            unnorm_key=descriptor["unnorm_key"],
            config_overrides=[f"{key}={backbone}"],
        )
        processor = policy.get_norm_processor()
        io = descriptor["io"]
        # Feed state only if training did: StarVLA packs it only with include_state.
        uses_state = patches.models.trained_with_state(cfg.datasets.vla_data) and bool(processor.state_keys)
        mapping.check_mapping(io, processor, uses_state=uses_state)
        data_config = mapping.training_data_config(cfg, descriptor["unnorm_key"])
        mapping.check_cameras(io, data_config)
        mapping.check_single_step(data_config)
        self.policy, self.processor, self.io, self.uses_state = policy, processor, io, uses_state
        return {"device": device, "load_seconds": time.monotonic() - started}

    def predict(
        self,
        video: Mapping[str, np.ndarray],
        state: Mapping[str, np.ndarray],
        task: str,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Run one StarVLA action-chunk prediction.

        Returns:
            Unnormalized action groups in training DataConfig order.

        Raises:
            RuntimeError: If no policy is loaded.
        """
        if self.policy is None:
            msg = "Load a StarVLA package before predicting."
            raise RuntimeError(msg)
        import torch
        from PIL import Image

        if seed is not None:
            patches.seed_everything(int(seed))
        example: dict[str, Any] = {
            "image": [Image.fromarray(video[key]) for key in self.io["cameras"]],
            "lang": task,
        }
        if self.uses_state:
            example["state"] = mapping.pack_state(self.processor, state)
        started = time.monotonic()
        with torch.inference_mode():
            actions = self.policy.predict_action(examples=[example])["actions"]
        latency = time.monotonic() - started
        return {"actions": mapping.split_actions(self.processor, actions), "latency_seconds": latency}

    def reset(self) -> None:
        """Acknowledge an episode reset; upstream ``predict_action`` is stateless.

        Raises:
            RuntimeError: If no policy is loaded.
        """
        if self.policy is None:
            msg = "Load a StarVLA package before resetting."
            raise RuntimeError(msg)
