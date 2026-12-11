# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Match a package's robot mapping to the checkpoint's training DataConfig.

Used by ``starvla_infer_worker``: checks the mapping once at load, then packs each observation
into upstream's example and splits upstream's action chunk back into the package's action keys.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import starvla_patches as patches

if TYPE_CHECKING:
    from collections.abc import Mapping

_ACTION_RANK = 3


def training_data_config(cfg: Any, unnorm_key: str) -> Any:
    """Return the DataConfig upstream's wrapper resolves for *unnorm_key*.

    Returns:
        The registered DataConfig the checkpoint was trained with.
    """
    from deployment.model_server.policy_norm_processor import (
        _resolve_robot_type,  # ruff: ignore[import-private-name]  # Pinned wrapper resolution.
    )
    from omegaconf import OmegaConf
    from starVLA.dataloader.gr00t_lerobot.registry import ROBOT_TYPE_CONFIG_MAP

    return ROBOT_TYPE_CONFIG_MAP[_resolve_robot_type(OmegaConf.to_container(cfg), unnorm_key)]


def check_cameras(io: dict[str, Any], data_config: Any) -> None:
    """Refuse cameras that differ from training; the wrapper deliberately does not infer image order.

    Raises:
        ValueError: If camera count or order differs from the training DataConfig.
    """
    if list(io["cameras"]) != list(data_config.video_keys):
        msg = "Package camera count/order differs from the training DataConfig."
        raise ValueError(msg)


def check_single_step(data_config: Any) -> None:
    """Refuse a training DataConfig that feeds the model more than the current observation and state.

    Raises:
        ValueError: If the DataConfig uses an observation or state history.
    """
    for label in ("observation_indices", "state_indices"):
        indices = getattr(data_config, label, None) or [0]  # Some DataConfigs (oxe_bridge) set None.
        if list(indices) != [0]:
            msg = "Observation-history checkpoints are not supported."
            raise ValueError(msg)


def check_mapping(io: dict[str, Any], processor: Any, *, uses_state: bool) -> None:
    """Check the package's action and state mapping against the checkpoint's training DataConfig.

    A checkpoint trained without proprioceptive state ignores any state mapping; packages
    exported before the plugin followed ``include_state`` still carry one.

    Raises:
        ValueError: If action keys or widths, or the state the checkpoint was trained on, differ.
    """
    labels = [("action", processor.action_key_dims)]
    if uses_state:
        if not io["state"]:
            msg = "The checkpoint was trained with proprioceptive state (include_state); the package maps none."
            raise ValueError(msg)
        labels.append(("state", processor.state_key_dims))
    for label, dimensions in labels:
        widths = {key: end - start for key, (start, end) in io[label].items()}
        if widths != dict(dimensions):
            msg = f"Package {label} keys or widths differ from the checkpoint DataConfig."
            raise ValueError(msg)


def pack_state(processor: Any, state: Mapping[str, np.ndarray]) -> np.ndarray:
    """Normalize *state* with the training statistics and concatenate it in DataConfig order.

    Returns:
        The state vector upstream's example expects.
    """
    raw = {key: np.asarray(value, dtype=np.float32) for key, value in state.items()}
    normalized = patches.normalize_state(processor, raw)
    return np.concatenate([np.asarray(normalized[key]) for key in processor.state_keys], axis=-1)


def split_actions(processor: Any, actions: np.ndarray) -> dict[str, np.ndarray]:
    """Split one unnormalized action chunk into the DataConfig's action keys.

    Returns:
        One ``(horizon, width)`` array per action key.

    Raises:
        ValueError: If the model returns invalid action dimensions.
    """
    expected_width = sum(processor.action_key_dims.values())
    if actions.ndim != _ACTION_RANK or actions.shape[0] != 1 or actions.shape[2] != expected_width:
        msg = "Model returned an invalid action chunk."
        raise ValueError(msg)
    result = {}
    cursor = 0
    for key in processor.action_keys:
        width = processor.action_key_dims[key]
        result[key] = actions[0, :, cursor : cursor + width]
        cursor += width
    return result
