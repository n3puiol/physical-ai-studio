# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Check a StarVLA training config on the host, before its worker environment starts.

The training worker hands the merged config to upstream's ``main`` as it is, so everything the
plugin refuses is refused here, and the paths it resolves are pinned with overrides. The config
is read the way the worker reads it: the YAML file, then the ``KEY=VALUE`` overrides with values
parsed as YAML, as OmegaConf's dotlist does.
Upstream's ``apply_config_compat``, which the worker also runs, fills in action-head keys only;
none of them are checked here.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from physicalai_starvla_policy_plugin import models
from physicalai_starvla_policy_plugin.runtime.descriptor import apply_config_overrides

if TYPE_CHECKING:
    from collections.abc import Sequence

    from physicalai_starvla_policy_plugin.envs import PolicyEnvironment

_QWEN3_VL_ONLY = "Co-training with VLM data supports Qwen3-VL backbones; StarVLA's VLM data loader needs one."


def check_config(
    config_yaml: Path,
    overrides: Sequence[str],
    spec: PolicyEnvironment,
    *,
    all_devices: bool = False,
) -> list[str]:
    """Refuse a training config that the worker environment chosen for it cannot train.

    Returns:
        ``KEY=VALUE`` overrides to append to the worker's: the absolute paths the check resolved,
        and safetensors checkpoints, which export requires.

    Raises:
        ValueError: If the framework, run name, backbone, FAST tokenizer or co-training data is
            unsupported, or a co-training config asks for several GPUs.
    """
    cfg = load_config(config_yaml, overrides)
    framework = _section(cfg, "framework")
    if framework.get("name") != spec.policy:
        msg = f"framework.name={framework.get('name')!r}: set it to the StarVLA framework to train."
        raise ValueError(msg)
    run_id = cfg.get("run_id")
    if run_id is None or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", str(run_id)):
        msg = "run_id must use 1-64 letters, digits, underscores, or hyphens."
        raise ValueError(msg)
    if not cfg.get("run_root_dir"):
        msg = "Set run_root_dir, the folder StarVLA writes the run_id folder in."
        raise ValueError(msg)
    if spec.policy in models.WORLD_MODEL_FRAMEWORKS:
        key, backbone = "framework.world_model.base_wm", _check_world_model(framework, spec.backbone)
    else:
        key, backbone = "framework.qwenvl.base_vlm", _check_backbone(framework, spec.backbone)
    resolved = {
        key: backbone,
        "run_root_dir": Path(str(cfg["run_root_dir"])).expanduser().resolve(),
        "config_yaml": config_yaml.resolve(),
    }
    if spec.policy == "QwenFast":
        resolved["framework.action_model.fast_tokenizer_path"] = _check_qwenfast(framework, backbone)
    vlm_data = _section(cfg, "datasets").get("vlm_data")
    if vlm_data is not None:
        if spec.backbone != models.DEFAULT_BACKBONE:
            raise ValueError(_QWEN3_VL_ONLY)
        _check_cotraining(_mapping(vlm_data), _section(cfg, "trainer"))
        if all_devices:
            msg = (
                "Co-training runs on one GPU: StarVLA's co-training step runs two backward passes per step, which "
                "DistributedDataParallel does not support; upstream co-trains on several GPUs with DeepSpeed."
            )
            raise ValueError(msg)
    return [*(f"{name}={json.dumps(str(path))}" for name, path in resolved.items()), "trainer.save_format=safetensors"]


def load_config(config_yaml: Path, overrides: Sequence[str]) -> dict[str, Any]:
    """Read a training config with its ``KEY=VALUE`` (or ``--KEY=VALUE``) overrides applied.

    An override that passes through a setting that is not a mapping raises ``ValueError``.

    Returns:
        The merged config.

    Raises:
        TypeError: If the file is not a YAML mapping.
    """
    import yaml  # ruff: ignore[import-outside-top-level]  # Only needed when reading training configs.

    config = yaml.safe_load(config_yaml.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        msg = f"{config_yaml} is not a StarVLA training config (a YAML mapping)."
        raise TypeError(msg)
    pairs = []
    for token in overrides:
        key, _, value = token.removeprefix("--").partition("=")
        pairs.append((key, yaml.safe_load(value) if value else ""))
    return apply_config_overrides(config, pairs)


def _check_backbone(framework: dict[str, Any], kind: str) -> Path:
    """Check that StarVLA will load ``framework.qwenvl.base_vlm`` as the backbone type chosen for it.

    Returns:
        The backbone folder.

    Raises:
        ValueError: If the folder is not a local backbone of that type, or StarVLA would load another VLM.
    """
    base_vlm = _section(framework, "qwenvl").get("base_vlm")
    backbone = Path(str(base_vlm)).expanduser().resolve() if base_vlm else None
    if backbone is None or not (backbone / "config.json").is_file():
        msg = "framework.qwenvl.base_vlm must point to a local materialized backbone."
        raise ValueError(msg)
    config = json.loads((backbone / "config.json").read_text())
    problem = models.unsupported_backbone(config)
    if problem is not None:
        raise ValueError(problem)
    # StarVLA picks the VLM by substrings of the path; the config says what the folder holds.
    if models.dispatched_backbone(str(backbone)) != kind or config.get("model_type") != kind:
        name = models.BACKBONES.get(kind, kind)
        msg = f"Use a local {name} backbone with {name} in its directory name (upstream VLM dispatch)."
        raise ValueError(msg)
    return backbone


def _check_world_model(framework: dict[str, Any], kind: str) -> Path:
    """Check that StarVLA will load ``framework.world_model.base_wm`` as the world model chosen for it.

    Returns:
        The world-model folder.

    Raises:
        ValueError: If the folder is not a local diffusers world model of that type, or StarVLA
            would load another model.
    """
    folder_name, pipeline = models.WORLD_MODELS[kind]
    base_wm = _section(framework, "world_model").get("base_wm")
    if not base_wm:
        msg = (
            f"{framework.get('name')} reads its backbone from framework.world_model.base_wm; set a local {folder_name}."
        )
        raise ValueError(msg)
    backbone = Path(str(base_wm)).expanduser().resolve()
    # StarVLA picks the world model by a substring of the path; the folder's configs say what it holds.
    if models.dispatched_world_model(str(backbone)) != kind:
        msg = f"Put {folder_name!r} in the {pipeline} folder's name: StarVLA picks the world model by its path."
        raise ValueError(msg)
    problem = models.world_model_problem(backbone, kind)
    if problem is not None:
        raise ValueError(problem)
    return backbone


def _check_qwenfast(framework: dict[str, Any], backbone: Path) -> Path:
    """Check QwenFast's action-token backbone and its FAST tokenizer folder.

    Returns:
        The FAST tokenizer folder.

    Raises:
        ValueError: If the backbone lacks StarVLA's action tokens or the tokenizer folder is invalid.
    """
    # StarVLA enables the action-token range only for backbones whose path says "-Action".
    if "-Action" not in str(backbone):
        msg = "QwenFast needs StarVLA's Qwen3-VL-4B-Instruct-Action backbone, in a folder named with -Action."
        raise ValueError(msg)
    # A plugin key: StarVLA hard-codes the FAST tokenizer's location (see the worker's use_fast_tokenizer).
    folder = Path(str(_section(framework, "action_model").get("fast_tokenizer_path") or "")).expanduser()
    missing = [name for name in models.FAST_TOKENIZER_FILES if not (folder / name).is_file()]
    if not folder.is_absolute() or missing:
        msg = (
            "QwenFast needs an absolute FAST tokenizer folder (physical-intelligence/fast) in "
            f"framework.action_model.fast_tokenizer_path; missing {missing}."
        )
        raise ValueError(msg)
    return folder


def _check_cotraining(vlm_data: dict[str, Any], trainer: dict[str, Any]) -> None:
    """Check co-training data, read from ``datasets.vlm_data.sources`` instead of upstream's Python table.

    Each ``dataset_use`` name maps to an absolute ``annotation_path`` file and ``data_path`` folder.

    Raises:
        ValueError: If the datasets, VLM freezing, loader workers or loss scale cannot co-train.
    """
    sources = _mapping(vlm_data.get("sources"))
    names = [re.sub(r"%\d+$", "", name.strip()) for name in str(vlm_data.get("dataset_use", "")).split(",")]
    if not any(names) or not set(names) <= set(sources):
        msg = (
            "List every datasets.vlm_data.dataset_use name under datasets.vlm_data.sources, "
            "each with an absolute annotation_path and data_path."
        )
        raise ValueError(msg)
    for name in names:
        source = _mapping(sources[name])
        annotation = Path(str(source.get("annotation_path")))
        images = Path(str(source.get("data_path")))
        if not (annotation.is_absolute() and annotation.is_file() and images.is_absolute() and images.is_dir()):
            msg = f"VLM dataset {name!r} needs an existing absolute annotation_path file and data_path folder."
            raise ValueError(msg)
    model_type = vlm_data.get("model_type")
    if model_type is not None and model_type != "qwen3vl":
        msg = "Co-training a Qwen3-VL backbone needs datasets.vlm_data.model_type=qwen3vl."
        raise ValueError(msg)
    frozen = [part.strip() for part in str(trainer.get("freeze_modules") or "").split(",")]
    if "qwen_vl_interface" in frozen:
        msg = "Co-training trains the VLM on VLM data: freeze_modules must leave part of qwen_vl_interface trainable."
        raise ValueError(msg)
    workers = vlm_data.get("num_workers")
    if workers is not None and (type(workers) is not int or workers < 0):
        msg = "datasets.vlm_data.num_workers must be a non-negative integer."
        raise ValueError(msg)
    if _section(trainer, "loss_scale").get("vlm") is None:
        msg = "Co-training weighs the VLM loss by trainer.loss_scale.vlm; set it."
        raise ValueError(msg)


def _section(config: dict[str, Any], key: str) -> dict[str, Any]:
    return _mapping(config.get(key))


def _mapping(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


__all__ = ["check_config", "load_config"]
