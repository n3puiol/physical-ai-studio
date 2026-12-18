# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Every change Physical AI makes to upstream Ora.

The workers call upstream as it is; this module adapts it. Each patch fills one gap
upstream leaves. When bumping the pinned commit, recheck every upstream symbol below.

Gap upstream leaves -> patch (upstream symbol replaced or relied on):

- Model loading enables remote code -> `guard_remote_code`
  (``transformers.dynamic_module_utils.get_class_from_dynamic_module``)
- Only the installed wheel is importable, and the TensorRT-LLM environment has none -> `add_checkout`
  (``ora`` package at the checkout root)
- Checkpoints choose which Python modules are imported -> `load_policy` (``ora.utils.class_path``)
- Reading a checkpoint's config needs the TensorRT-LLM server script -> `load_policy`
  (``scripts/serve_qwen35_trt_streaming._load_engine_cfg``, ``Qwen3_5ActionModelCfg``)

Runs inside Ora's pinned Python 3.12 worker environments with only
standard-library imports at top level and zero ``physicalai`` imports.
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any

_AUTO_MODULES = (
    "transformers.models.auto.configuration_auto",
    "transformers.models.auto.auto_factory",
    "transformers.models.auto.tokenization_auto",
    "transformers.models.auto.processing_auto",
    "transformers.models.auto.image_processing_auto",
    "transformers.models.auto.feature_extraction_auto",
    "transformers.models.auto.video_processing_auto",
)

# Upstream imports whatever module a checkpoint's ``class_path`` names.
_CONFIG_CLASSES = {
    "ora.models.qwen3_5_action.config:Qwen3_5ActionModelCfg",
    "ora.models.tokenizers.fsq_action:FSQActionTokenizerCfg",
    "ora.models.tokenizers.state:BinningStateTokenizerCfg",
}


def add_checkout(ctx: Any) -> Path:
    """Make the pinned Ora checkout importable.

    Returns:
        The checkout directory.

    Raises:
        RuntimeError: If the worker was started without an Ora checkout.
    """
    if ctx.project is None or not (Path(ctx.project) / "ora" / "__init__.py").is_file():
        msg = "PHYSICALAI_WORKER_PROJECT must name the Ora checkout of this environment."
        raise RuntimeError(msg)
    project = Path(ctx.project)
    if str(project) not in sys.path:
        # Last, so a checkout folder never hides an installed package.
        sys.path.append(str(project))
    return project


def guard_remote_code() -> None:
    """Block ``transformers`` remote-code execution.

    Fails closed: an upstream rename of ``get_class_from_dynamic_module`` raises
    :class:`AttributeError` instead of silently disabling the guard.
    """
    dynamic: Any = importlib.import_module("transformers.dynamic_module_utils")
    original = dynamic.get_class_from_dynamic_module

    for name in _AUTO_MODULES:
        try:
            importlib.import_module(name)  # nosemgrep  # Fixed Transformers auto-module names.
        except ImportError:
            continue

    def guarded(class_reference: str, *_args: Any, **_kwargs: Any) -> Any:
        msg = f"Loading Python code ({class_reference!r}) from a model repository is disabled by Physical AI."
        raise RuntimeError(msg)

    dynamic.get_class_from_dynamic_module = guarded
    # Transformers modules import the function by name, so rebind their copies too.
    for module in list(sys.modules.values()):
        namespace = getattr(module, "__dict__", None)
        if not isinstance(namespace, dict):
            continue
        mod_name = str(namespace.get("__name__", ""))
        if mod_name != "transformers" and not mod_name.startswith("transformers."):
            continue
        if namespace.get("get_class_from_dynamic_module") is original:
            namespace["get_class_from_dynamic_module"] = guarded


def load_policy(checkpoint: Path, embodiment: str) -> tuple[Any, Any]:
    """Build Ora's own input and action code for a checkpoint, without its model.

    Upstream's ``ActionTokenizer`` checks the action codec's SHA-256 and loads it with
    ``weights_only=True``.

    Returns:
        Upstream's adapter, and the embodiment's normalization statistics.

    Raises:
        ValueError: If the checkpoint names other classes, or an architecture outside its own folder.
    """
    classes: set[str] = set()

    def collect(item: dict[str, Any]) -> dict[str, Any]:
        if "class_path" in item:
            classes.add(str(item["class_path"]))
        return item

    raw = json.loads((checkpoint / "ora_config.json").read_text(encoding="utf-8"), object_hook=collect)
    unknown = classes - _CONFIG_CLASSES
    if unknown or raw.get("arch_source") != ".":
        msg = f"Unsupported Ora configuration: classes {sorted(unknown)}, arch_source {raw.get('arch_source')!r}."
        raise ValueError(msg)

    from ora.data.norm_stats import NormStatsRegistry
    from ora.models.qwen3_5_action.adapter import Qwen3_5ActionModelAdapter
    from ora.models.qwen3_5_action.config import Qwen3_5ActionModelCfg

    raw = Qwen3_5ActionModelCfg.resolve_checkpoint_artifacts(checkpoint, raw)
    raw["pretrained"] = None
    adapter = Qwen3_5ActionModelAdapter(Qwen3_5ActionModelCfg.model_validate(raw))
    return adapter, NormStatsRegistry.from_json(str(checkpoint / "norm_stats.json")).get(embodiment)


__all__ = ["add_checkout", "guard_remote_code", "load_policy"]
