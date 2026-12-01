# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Worker-only event, cancellation, and model-loading guards (no Studio imports)."""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import math
import os
import select
import sys
import threading
import time
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping

    import torch

_ACK_TIMEOUT_SECONDS = 60.0


class CancelledError(Exception):
    """Raised at a training step boundary on host cancellation."""


class WorkerHandshakeError(RuntimeError):
    """Raised when the host does not accept the worker's version handshake."""


class EventChannel:
    """Send the engine runner's tagged JSON events on its protocol descriptor."""

    def __init__(self) -> None:
        """Bind to the runner, or disable events for CLI passthrough."""
        configured = os.environ.get("PHYSICALAI_WORKER_PROTOCOL_FD")
        self._fd = int(configured) if configured else None

    @property
    def enabled(self) -> bool:
        """Whether an engine runner is listening, rather than a native CLI passthrough."""
        return self._fd is not None

    def send(self, message: dict[str, Any]) -> None:
        """Send a JSON-compatible event without writing into training logs."""
        if self._fd is None:
            return
        payload = b"\x1ephysicalai-worker " + (json.dumps(message, allow_nan=False) + "\n").encode()
        while payload:
            payload = payload[os.write(self._fd, payload) :]


def trained_with_state(vla_data: Mapping[str, object]) -> bool:
    """Whether StarVLA's data loader packs proprioceptive state into training samples.

    Mirrors ``starVLA.dataloader.gr00t_lerobot.datasets``: state is packed unless
    ``include_state`` is ``False`` or ``"False"``, and the setting defaults to ``False``.
    ``vla_data`` is the training config's ``datasets.vla_data`` (a dict or an OmegaConf node).

    Returns:
        True when the checkpoint was trained with proprioceptive state.
    """
    return vla_data.get("include_state", False) not in ("False", False)  # ruff: ignore[literal-membership]  # Same test as upstream, any value.


def identity() -> dict[str, str]:
    """Return the installed framework identity for the host handshake."""
    return {"framework": "starvla", "package": "starvla", "version": version("starvla")}


def wait_for_host_acknowledgement() -> str:
    """Block until the host accepts the handshake, so a rejected worker never starts training.

    Returns:
        ``"ack"`` when accepted, ``"cancel"`` when the host cancelled, or ``"closed"`` when the
        host closed standard input or did not answer in time.
    """
    deadline = time.monotonic() + _ACK_TIMEOUT_SECONDS
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            readable, _, _ = select.select([sys.stdin], [], [], min(remaining, 0.5))
        except (OSError, ValueError):
            return "closed"
        if not readable:
            continue
        line = sys.stdin.buffer.readline()
        if not line:
            return "closed"
        try:
            control = json.loads(line)
        except ValueError:
            continue
        if isinstance(control, dict) and control.get("type") in {"ack", "cancel"}:
            return str(control["type"])
    return "closed"


def start_cancel_listener() -> threading.Event:
    """Listen for the runner's cancellation messages on stdin.

    Returns:
        Event set by a cancellation request.
    """
    cancelled = threading.Event()

    def listen() -> None:
        for line in sys.stdin:
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if isinstance(message, dict) and message.get("type") == "cancel":
                cancelled.set()
                return

    threading.Thread(target=listen, name="starvla-cancel", daemon=True).start()
    return cancelled


def finite_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    """Filter native log values to the engine's finite scalar metric contract.

    Returns:
        Finite scalar metrics only.
    """
    return {
        key: float(value) for key, value in metrics.items() if isinstance(value, (int, float)) and math.isfinite(value)
    }


# Hugging Face "remote code" the plugin has reviewed and ships in remote_code/, by module file: the
# vendored package and the SHA-256 of the upstream file at its pinned revision (remote_code/README.md).
REVIEWED_REMOTE_CODE = {
    "processing_action_tokenizer": ("fast", "6f021ca1f4c1b194ab6fa399d80baf3d642eadb17efb8f73301e4ac401522c20"),
}
# Files of a FAST action tokenizer folder (physical-intelligence/fast) that QwenFast needs at run time.
FAST_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "processor_config.json")
# Settings of a FAST processor_config.json that UniversalActionProcessor takes.
FAST_PROCESSOR_SETTINGS = ("scale", "vocab_size", "min_token", "action_dim", "time_horizon")
# Backbones the plugin trains, by config model_type: the substring of the backbone path that makes
# StarVLA load that VLM (its get_vlm_model), which packages also use as the backbone folder's name.
BACKBONES = {"qwen3_vl": "Qwen3-VL", "qwen3_5": "Qwen3.5"}
DEFAULT_BACKBONE = "qwen3_vl"
# The backbone type the host chose this worker environment for; the training worker refuses others.
BACKBONE_VARIABLE = "PHYSICALAI_STARVLA_BACKBONE"
# Backbones StarVLA's path dispatch accepts but its VLA frameworks cannot load, by config model_type.
# StarVLA loads every "Qwen3-VL" path with the dense Qwen3VLForConditionalGeneration (at the pinned
# commit and on starVLA_dev as of 2026-11-26). Given a Qwen3-VL MoE checkpoint, transformers only
# warns: the dense MLP weights stay randomly initialized and the experts and routers are dropped.
UNSUPPORTED_BACKBONES = {
    "qwen3_vl_moe": (
        "Qwen3-VL MoE backbones are not supported: StarVLA loads every Qwen3-VL with its dense model class, "
        "which would drop the experts and leave the MLP weights randomly initialized."
    ),
}


# World-model backbones (StarVLA's WM4A frameworks), by backbone type: the package folder name, which
# carries the substring StarVLA's get_world_model dispatches on (case-insensitively), and the
# diffusers pipeline class the folder's model_index.json names.
WORLD_MODELS = {
    "cosmos_predict2": ("Cosmos-Predict2", "Cosmos2VideoToWorldPipeline"),
    "wan2_2": ("Wan2.2-TI2V", "WanPipeline"),
}
# Wan2.1 folders also name WanPipeline and match StarVLA's "wan2" dispatch, but its Wan wrapper is
# built for Wan2.2-TI2V: it encodes 480x832 frames, which Wan2.1's 8x VAE (z_dim 16) turns into 1,560
# DiT tokens per frame, beyond the wrapper's 1,024-token limit. Wan2.2-TI2V's 16x VAE has z_dim 48.
_WORLD_MODEL_CONFIG = {"wan2_2": ("vae/config.json", "z_dim", 48)}
# The world-model frameworks the plugin trains, and the backbone type each is built for.
WORLD_MODEL_FRAMEWORKS = {
    "CosmoPredict2GR00T": "cosmos_predict2",
    "CosmoPredict2OFT": "cosmos_predict2",
    "CosmoPredict2PI": "cosmos_predict2",
    "WanGR00T": "wan2_2",
    "WanOFT": "wan2_2",
    "WanPI": "wan2_2",
}


def dispatched_world_model(path: str) -> str | None:
    """Return the world-model type StarVLA's get_world_model loads for a ``base_wm`` path.

    Returns:
        A key of ``WORLD_MODELS``, or ``None`` when StarVLA would load another model.
    """
    name = path.lower()
    if "cosmos-reason2" in name:  # Upstream checks this first; it is a Qwen3-VL model.
        return None
    if "cosmos-predict2" in name:
        return "cosmos_predict2"
    if "wan2" in name or "ti2v" in name:
        return "wan2_2"
    return None


def world_model_problem(folder: Path, kind: str) -> str | None:
    """Say why a local folder is not a world model of ``kind`` StarVLA can load, if it is not one.

    Returns:
        The reason, or ``None`` for a usable folder.
    """
    name, pipeline = WORLD_MODELS[kind]
    index = folder / "model_index.json"
    found = json.loads(index.read_text()).get("_class_name") if index.is_file() else None
    if found != pipeline:
        return f"Use a local, materialized {name} diffusers folder ({pipeline})."
    if kind in _WORLD_MODEL_CONFIG:
        relative, key, value = _WORLD_MODEL_CONFIG[kind]
        config = folder / relative
        if not config.is_file() or json.loads(config.read_text()).get(key) != value:
            return (
                f"StarVLA's Wan wrapper takes Wan2.2-TI2V ({relative} {key}={value}); Wan2.1's 8x VAE gives 1,560 "
                "DiT tokens per 480x832 frame, beyond its 1,024-token limit."
            )
    return None


def dispatched_backbone(path: str) -> str | None:
    """Return the backbone type StarVLA's get_vlm_model loads for a ``base_vlm`` path.

    Upstream picks the VLM by substrings of the path, in a fixed order; this follows that order.

    Returns:
        A key of ``BACKBONES``, or ``None`` when StarVLA would load another VLM.
    """
    if "Qwen2.5-VL" in path or "nora" in path.lower():  # Upstream checks these first.
        return None
    return next((model_type for model_type, name in BACKBONES.items() if name in path), None)


def unsupported_backbone(config: object) -> str | None:
    """Say why StarVLA cannot use a backbone, given its parsed ``config.json``, if it is a known case.

    Returns:
        The reason from ``UNSUPPORTED_BACKBONES``, or ``None``.
    """
    model_type = config.get("model_type") if isinstance(config, dict) else None
    return UNSUPPORTED_BACKBONES.get(model_type) if isinstance(model_type, str) else None


def use_fast_tokenizer(folder: Path) -> None:
    """Build QwenFast's FAST action tokenizer from ``folder`` with ``load_fast_processor``.

    StarVLA builds it from ``playground/Pretrained_models/fast``, relative to the working directory,
    with no config key, through ``AutoProcessor``, which no longer loads it on transformers 5; the
    plugin replaces that constructor.

    Raises:
        ValueError: If the folder lacks the FAST tokenizer files.
    """
    missing = [name for name in FAST_TOKENIZER_FILES if not (folder / name).is_file()]
    if not folder.is_absolute() or missing:
        msg = f"QwenFast needs an absolute FAST tokenizer folder (physical-intelligence/fast); missing {missing}."
        raise ValueError(msg)
    fast = importlib.import_module(
        "starVLA.model.modules.action_model.fast_ActionHeader",
    )  # nosemgrep  # Fixed module name.
    tokenizer_class = fast.Fast_Action_Tokenizer

    def build(self: Any, fast_tokenizer_name: str = str(folder)) -> None:  # ruff: ignore[any-type]  # StarVLA module.
        super(tokenizer_class, self).__init__()
        self.fast_tokenizer = load_fast_processor(Path(fast_tokenizer_name))

    tokenizer_class.__init__ = build


def load_fast_processor(folder: Path) -> Any:  # ruff: ignore[any-type]  # The reviewed UniversalActionProcessor.
    """Build FAST's ``UniversalActionProcessor`` from ``folder``, as transformers 4.57's ``AutoProcessor`` did.

    The class comes from the plugin's reviewed copy, the BPE tokenizer from the folder itself and the
    settings from its ``processor_config.json``. transformers 5 instead looks for the tokenizer in a
    ``bpe_tokenizer`` subfolder, which FAST's folder does not have: 5.10 fails, and later releases
    fall back to the folder with a deprecation warning.

    Returns:
        The FAST action processor.
    """
    from transformers import AutoTokenizer

    processor_class = load_reviewed_class("processing_action_tokenizer.UniversalActionProcessor", folder)
    config = json.loads((folder / "processor_config.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(str(folder))  # nosec B615  # A local folder.
    settings = {key: config[key] for key in FAST_PROCESSOR_SETTINGS if key in config}
    return processor_class(tokenizer, **settings)


def load_reviewed_class(
    class_reference: str,
    pretrained_model_name_or_path: object = None,
    *_args: object,
    **_kwargs: object,
) -> type:
    """Answer a Transformers request for a model's own Python class from the plugin's reviewed copy.

    Returns:
        The requested class from the vendored module.

    Raises:
        RuntimeError: If the code is not among the reviewed files, or the model folder's own copy
            differs from the reviewed revision.
    """
    module_name, _, class_name = class_reference.rpartition(".")
    module_name = module_name.rpartition("--")[2]
    if module_name not in REVIEWED_REMOTE_CODE:
        msg = (
            f"Model repository Python code ({module_name}.py) has not been reviewed for the Physical AI StarVLA plugin."
        )
        raise RuntimeError(msg)
    package, digest = REVIEWED_REMOTE_CODE[module_name]
    if pretrained_model_name_or_path is not None:
        local = Path(str(pretrained_model_name_or_path)) / f"{module_name}.py"
        if local.is_file() and hashlib.sha256(local.read_bytes()).hexdigest() != digest:
            msg = (
                f"{local} differs from the reviewed {module_name}.py; use the pinned revision (remote_code/README.md)."
            )
            raise RuntimeError(msg)
    module = importlib.import_module(f"remote_code.{package}.{module_name}")  # nosemgrep  # Names from the table above.
    return getattr(module, class_name)


def restrict_remote_code() -> None:
    """Serve a model's own Python code only from the plugin's reviewed copies; refuse everything else.

    Transformers loads ``trust_remote_code`` classes through ``get_class_from_dynamic_module``. Every
    reference to it is replaced with ``load_reviewed_class``, including upstream's
    ``trust_remote_code=True`` defaults, so no Python file from a model folder or the Hub runs.
    """
    dynamic = importlib.import_module("transformers.dynamic_module_utils")  # nosemgrep  # Fixed module name.
    original = dynamic.get_class_from_dynamic_module
    for name in (
        "configuration_auto",
        "auto_factory",
        "tokenization_auto",
        "processing_auto",
        "image_processing_auto",
        "feature_extraction_auto",
        "video_processing_auto",
    ):
        importlib.import_module(f"transformers.models.auto.{name}")  # nosemgrep  # Fixed Transformers module names.
    for module in list(sys.modules.values()):
        namespace = getattr(module, "__dict__", {})
        if (
            str(namespace.get("__name__", "")).startswith("transformers")
            and namespace.get("get_class_from_dynamic_module") is original
        ):
            namespace["get_class_from_dynamic_module"] = load_reviewed_class


def restore_qwen3_vl_hidden_states() -> None:
    """Give Qwen3-VL the hidden states StarVLA's Qwen3-VL frameworks were built and trained on.

    StarVLA conditions its action heads on ``hidden_states`` (QwenGR00T and QwenOFT on the last
    entry, QwenPI on the last layers). Its Qwen3-VL code, recipes and published checkpoints use
    transformers 4.57, where the last entry is the last decoder layer's output before the final
    RMSNorm, and the DeepStack visual features are added in place, so the recorded states of the
    first layers include them. transformers 5 puts the normalized output in the last entry and adds
    the features to a copy. Restores 4.57's behaviour on the Qwen3-VL text model; without it,
    StarVLA's published QwenOFT LIBERO checkpoint succeeds in 24 of 100 LIBERO-goal episodes instead
    of 98. Qwen3.5 keeps transformers 5's behaviour, which StarVLA's Qwen3.5 code was written for.

    Raises:
        RuntimeError: If the text model's forward is no longer the decorated method this expects.
    """
    from transformers.models.qwen3_vl import modeling_qwen3_vl
    from transformers.utils.generic import merge_with_config_defaults
    from transformers.utils.output_capturing import capture_outputs

    text_model = modeling_qwen3_vl.Qwen3VLTextModel
    if getattr(text_model, "_starvla_hidden_states", False):
        return
    forward = inspect.unwrap(text_model.forward)
    if forward is text_model.forward or forward.__name__ != "forward":
        msg = "Qwen3VLTextModel.forward no longer records hidden states as expected; review this transformers version."
        raise RuntimeError(msg)
    patches = {
        "forward": merge_with_config_defaults(capture_outputs(forward, tie_last_hidden_states=False)),
        "_deepstack_process": _deepstack_in_place,
        "_starvla_hidden_states": True,
    }
    for name, value in patches.items():
        setattr(text_model, name, value)


def _deepstack_in_place(
    _self: object,
    hidden_states: torch.Tensor,
    visual_pos_masks: torch.Tensor,
    visual_embeds: torch.Tensor,
) -> torch.Tensor:
    """Add DeepStack visual features in place, as transformers 4.57's Qwen3-VL does.

    Returns:
        The layer's hidden states, with the features added at the visual positions.
    """
    visual_pos_masks = visual_pos_masks.to(hidden_states.device)
    visual_embeds = visual_embeds.to(hidden_states.device, hidden_states.dtype)
    hidden_states[visual_pos_masks, :] = hidden_states[visual_pos_masks, :].clone() + visual_embeds
    return hidden_states
