# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Every change Physical AI makes to upstream StarVLA, Transformers and Accelerate.

The workers call upstream as it is; this module adapts it. Each patch fills one gap
upstream leaves. When bumping the pinned commit, recheck every upstream symbol below.

Gap upstream leaves -> patch (upstream symbol replaced or relied on):

- Model repositories may run their own code -> `restrict_remote_code`, serving only the reviewed
  copies in ``remote_code/`` (``transformers.dynamic_module_utils.get_class_from_dynamic_module``)
- transformers 5 changed the Qwen3-VL hidden states StarVLA was trained on -> `restore_qwen3_vl_hidden_states`
  (``Qwen3VLTextModel.forward``, ``Qwen3VLTextModel._deepstack_process``)
- QwenFast builds its FAST tokenizer from a hard-coded relative folder, through an ``AutoProcessor``
  transformers 5 cannot load it with -> `use_fast_tokenizer`
  (``starVLA.model.modules.action_model.fast_ActionHeader.Fast_Action_Tokenizer.__init__``)
- The ``torchvision_av`` video backend needs ``torchvision.io.VideoReader``, removed in torchvision 0.29
  -> `use_pyav_videos` (``datasets.vla_data.video_backend``)
- VLM datasets live in a Python table with relative paths, and the VLM loader overwrites the
  backbone's video settings and fails when they are unset -> `register_vlm_datasets`
  (``starVLA.dataloader.qwenvl_llavajson.qwen_data_config.data_dict``)
- No progress or cancellation hook -> `finetune` (``VLATrainer._train_step``, ``VLATrainer._log_metrics``)
- safetensors rejects Qwen3's tied embedding and head storage -> `finetune`
  (``train_starvla._get_state_dict``, ``train_starvla_cotrain.accelerator.get_state_dict``)
- The co-training module builds a DeepSpeed plugin at import -> `import_cotrainer` (``accelerate.DeepSpeedPlugin``)
- The VLM data loader hard-codes four worker processes -> `finetune` (``starVLA.dataloader.make_vlm_dataloader``)
- DistributedDataParallel stops on parameters a step leaves unused -> `finetune` (``accelerator.ddp_handler``)
- The inference wrapper takes state already normalized -> `normalize_state`
  (``starVLA.dataloader.gr00t_lerobot.transform.state_action``)
- Inference has no seed -> `seed_everything` (``random``, ``numpy`` and ``torch`` global generators)

Runs inside StarVLA's pinned worker environments with only standard-library imports at top
level and zero ``physicalai`` imports.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import importlib.util
import inspect
import json
import math
import os
import random
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping, Sequence
    from types import ModuleType

    import torch

_PLUGIN = Path(__file__).resolve().parents[1]


def load_plugin_module(relative: str, name: str) -> ModuleType:
    """Load a dependency-free plugin module by path, without putting the plugin package on ``sys.path``.

    Returns:
        The loaded module, also registered in ``sys.modules`` as *name*.

    Raises:
        ImportError: If the file cannot be loaded.
    """
    path = _PLUGIN / relative
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        msg = f"Cannot load the StarVLA plugin module {path}."
        raise ImportError(msg)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# The plugin's StarVLA domain tables, shared with the host.
models = load_plugin_module("models.py", "_starvla_models")


def prepare_upstream() -> None:
    """Keep upstream offline and on one process, then apply the patches every worker needs."""
    os.environ.setdefault("STARVLA_DISABLE_DEEPSPEED", "1")
    # Model code and weights must already be local; no mutable remote revisions.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    restrict_remote_code()
    restore_qwen3_vl_hidden_states()


def package_checkpoint(artifact: Path, descriptor: Mapping[str, Any]) -> Path:
    """Resolve a package's checkpoint, which must be the canonical file inside the package.

    Returns:
        The checkpoint file.

    Raises:
        ValueError: If the descriptor names another checkpoint or the file escapes the package.
    """
    if descriptor.get("checkpoint") != models.PACKAGE_CHECKPOINT:
        msg = f"Package checkpoint must be {models.PACKAGE_CHECKPOINT!r}."
        raise ValueError(msg)
    expected = artifact.resolve(strict=True) / models.PACKAGE_CHECKPOINT
    checkpoint = expected.resolve(strict=True)
    if checkpoint != expected or not checkpoint.is_file():
        msg = "Invalid checkpoint path or format."
        raise ValueError(msg)
    return checkpoint


# Remote code --------------------------------------------------------------------------------------

# Hugging Face "remote code" the plugin has reviewed and ships in remote_code/, by module file: the
# vendored package and the SHA-256 of the upstream file at its pinned revision (remote_code/README.md).
REVIEWED_REMOTE_CODE = {
    "processing_action_tokenizer": ("fast", "6f021ca1f4c1b194ab6fa399d80baf3d642eadb17efb8f73301e4ac401522c20"),
}
# Settings of a FAST processor_config.json that UniversalActionProcessor takes.
FAST_PROCESSOR_SETTINGS = ("scale", "vocab_size", "min_token", "action_dim", "time_horizon")
# Transformers Auto* submodules that bind ``get_class_from_dynamic_module`` at import time.
_AUTO_DYNAMIC_MODULES = (
    "configuration_auto",
    "auto_factory",
    "tokenization_auto",
    "processing_auto",
    "image_processing_auto",
    "feature_extraction_auto",
    "video_processing_auto",
)
_DYNAMIC_LOADER_TARGETS: set[object] = set()


def _refuse_remote_code(class_reference: str, *_args: object, **_kwargs: object) -> type:
    msg = f"Model repository Python code ({class_reference}) is disabled in isolated workers."
    raise RuntimeError(msg)


def guard_remote_code(*, allow: Callable[..., type] | None = None) -> None:
    """Block Transformers ``trust_remote_code`` execution except through *allow* (fail-closed).

    Replaces ``get_class_from_dynamic_module`` in ``transformers.dynamic_module_utils`` and every
    loaded ``transformers.*`` module (including ``transformers.models.auto.*``) so neither upstream
    ``trust_remote_code=True`` defaults nor local model folders can execute unreviewed Python files.

    Raises:
        ModuleNotFoundError: If ``transformers`` or a required submodule dependency is missing.
    """
    resolver: Callable[..., type] = _refuse_remote_code if allow is None else allow
    dynamic = importlib.import_module("transformers.dynamic_module_utils")  # nosemgrep  # Fixed module name.
    original = dynamic.get_class_from_dynamic_module
    for name in _AUTO_DYNAMIC_MODULES:
        try:
            importlib.import_module(f"transformers.models.auto.{name}")  # nosemgrep  # Fixed Transformers module names.
        except ModuleNotFoundError as exc:
            if exc.name != f"transformers.models.auto.{name}":
                raise
    _DYNAMIC_LOADER_TARGETS.add(original)
    for module in list(sys.modules.values()):
        namespace = getattr(module, "__dict__", None)
        if (
            isinstance(namespace, dict)
            and str(namespace.get("__name__", "")).startswith("transformers")
            and namespace.get("get_class_from_dynamic_module") in _DYNAMIC_LOADER_TARGETS
        ):
            namespace["get_class_from_dynamic_module"] = resolver
    _DYNAMIC_LOADER_TARGETS.add(resolver)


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
    if pretrained_model_name_or_path:
        local = Path(str(pretrained_model_name_or_path)) / f"{module_name}.py"
        if local.is_file() and hashlib.sha256(local.read_bytes()).hexdigest() != digest:
            msg = (
                f"{local} differs from the reviewed {module_name}.py; use the pinned revision (remote_code/README.md)."
            )
            raise RuntimeError(msg)
    module = importlib.import_module(f"remote_code.{package}.{module_name}")  # nosemgrep  # Names from the table above.
    return getattr(module, class_name)


def restrict_remote_code() -> None:
    """Serve a model's own Python code only from the plugin's reviewed copies; refuse everything else."""
    guard_remote_code(allow=load_reviewed_class)


# Qwen3-VL -----------------------------------------------------------------------------------------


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


# QwenFast -----------------------------------------------------------------------------------------


def use_fast_tokenizer(folder: Path) -> None:
    """Build QwenFast's FAST action tokenizer from ``folder`` with ``load_fast_processor``.

    StarVLA builds it from ``playground/Pretrained_models/fast``, relative to the working directory,
    with no config key, through ``AutoProcessor``, which no longer loads it on transformers 5; the
    plugin replaces that constructor.

    Raises:
        ValueError: If the folder lacks the FAST tokenizer files.
    """
    missing = [name for name in models.FAST_TOKENIZER_FILES if not (folder / name).is_file()]
    if not folder.is_absolute() or missing:
        msg = f"QwenFast needs an absolute FAST tokenizer folder (physical-intelligence/fast); missing {missing}."
        raise ValueError(msg)
    fast = importlib.import_module(
        "starVLA.model.modules.action_model.fast_ActionHeader",
    )  # nosemgrep  # Fixed module name.
    tokenizer_class = fast.Fast_Action_Tokenizer

    def build(self: Any, fast_tokenizer_name: str = str(folder)) -> None:
        super(tokenizer_class, self).__init__()
        self.fast_tokenizer = load_fast_processor(Path(fast_tokenizer_name))

    tokenizer_class.__init__ = build


def load_fast_processor(folder: Path) -> Any:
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


# Training -----------------------------------------------------------------------------------------


def use_pyav_videos(cfg: Any) -> None:
    """Decode ``torchvision_av`` videos with StarVLA's ``pyav`` backend.

    StarVLA's ``torchvision_av`` backend reads with ``torchvision.io.VideoReader``, which torchvision
    0.29 removed. Its ``pyav`` backend decodes the same frames at the dataset's frame timestamps
    (checked bit for bit on LIBERO-goal against ``torchvision_av`` on torchvision 0.22).
    """
    vla_data = getattr(cfg.datasets, "vla_data", None)
    if vla_data is not None and getattr(vla_data, "video_backend", None) == "torchvision_av":
        vla_data.video_backend = "pyav"


def register_vlm_datasets(cfg: Any, backbone: Path) -> None:
    """Register co-training VLM datasets with StarVLA and fill in unset video settings from the backbone.

    Upstream names VLM datasets in a Python table with paths relative to the working directory; the
    plugin reads them from ``datasets.vlm_data.sources`` (name -> absolute ``annotation_path`` and
    ``data_path``) instead, and defaults ``model_type`` to the Qwen3-VL backbone's ``qwen3vl``.
    Upstream's VLM loader also overwrites the backbone's video-processor sizes, frame counts and fps
    from ``video_*`` settings, even for image-only data, and fails when they are unset. Unset ones
    keep the backbone's own values.
    """
    from starVLA.dataloader.qwenvl_llavajson import qwen_data_config
    from transformers import AutoProcessor

    vlm_data = cfg.datasets.vlm_data
    if getattr(vlm_data, "model_type", None) is None:
        vlm_data.model_type = "qwen3vl"
    names = [re.sub(r"%\d+$", "", name.strip()) for name in str(vlm_data.dataset_use).split(",")]
    datasets = {
        name: {
            "annotation_path": str(vlm_data.sources[name]["annotation_path"]),
            "data_path": f"{Path(str(vlm_data.sources[name]['data_path']))}/",
        }
        for name in names
    }
    # The validated local backbone, with the Hub offline: nothing is downloaded.
    video = AutoProcessor.from_pretrained(str(backbone)).video_processor  # nosec B615
    defaults = {
        "video_min_pixels": video.size["shortest_edge"],
        "video_max_pixels": video.size["longest_edge"],
        "video_min_frames": video.min_frames,
        "video_max_frames": video.max_frames,
        "video_fps": video.fps,
    }
    for key, value in defaults.items():
        if getattr(vlm_data, key, None) is None:
            setattr(vlm_data, key, value)
    qwen_data_config.data_dict.update(datasets)


@dataclass
class TrainRun:
    """One upstream training run, recorded as ``physicalai_run.json`` beside its checkpoint.

    The engine checked the config and pinned its paths (``engine/config.py``).
    """

    config: Any

    @classmethod
    def load(cls, config_yaml: str, overrides: Sequence[str]) -> TrainRun:
        """Load a config as upstream's ``main`` takes it: the YAML, the ``KEY=VALUE`` overrides, and upstream's fill-in.

        Returns:
            The run.
        """
        from omegaconf import OmegaConf
        from starVLA.model.framework.share_tools import apply_config_compat

        cfg = OmegaConf.merge(
            OmegaConf.load(config_yaml),
            OmegaConf.from_dotlist([token.removeprefix("--") for token in overrides]),
        )
        return cls(apply_config_compat(cfg))

    @property
    def backbone(self) -> Path:
        """The backbone folder: ``framework.world_model.base_wm`` or ``framework.qwenvl.base_vlm``."""
        framework = self.config.framework
        if framework.name in models.WORLD_MODEL_FRAMEWORKS:
            return Path(str(framework.world_model.base_wm))
        return Path(str(framework.qwenvl.base_vlm))

    @property
    def cotraining(self) -> bool:
        """Whether the run co-trains on VLM data with upstream's co-training trainer."""
        return getattr(self.config.datasets, "vlm_data", None) is not None

    @property
    def output_dir(self) -> Path:
        """Upstream's output directory: ``run_root_dir/run_id``."""
        return Path(self.config.run_root_dir) / str(self.config.run_id)

    @property
    def checkpoint(self) -> Path:
        """The final safetensors checkpoint upstream writes."""
        return self.output_dir / "final_model" / "model.safetensors"

    def record(self) -> None:
        """Keep the full config as ``config.yaml`` and write what a later export needs to know.

        Raises:
            FileNotFoundError: If upstream finished without its final checkpoint.
        """
        if not self.checkpoint.is_file():
            msg = "StarVLA finished without a final safetensors checkpoint."
            raise FileNotFoundError(msg)
        output = self.output_dir
        shutil.copy2(output / "config.full.yaml", output / "config.yaml")
        stats = json.loads((output / "dataset_statistics.json").read_text())
        vla_data = self.config.datasets.vla_data
        info = {
            "environment": json.loads(os.environ["PHYSICALAI_STARVLA_PROVENANCE"]),
            "backbone_path": str(self.backbone),
            "unnorm_key": next(iter(stats)) if len(stats) == 1 else None,
            "dataset_root": str(vla_data.data_root_dir),
            "data_mix": str(vla_data.data_mix),
        }
        (output / "physicalai_run.json").write_text(json.dumps(info, indent=2) + "\n")


@contextlib.contextmanager
def finetune(ctx: Any, run: TrainRun, *, data_parallel: bool = False) -> Generator[Any, None, None]:
    """Adapt upstream's SFT or co-training trainer for one run.

    Applies the config and process patches the run needs (every ``torchrun`` rank repeats them),
    reports progress and honors cancellation through *ctx*, saves tied weights as safetensors, and
    builds the VLM loader with ``datasets.vlm_data.num_workers``. ``data_parallel`` marks a
    ``torchrun`` rank: upstream's multi-GPU recipes use DeepSpeed, which tolerates trainable
    parameters a step leaves unused (an unused state encoder, for one); DistributedDataParallel
    stops at the second step unless it looks for them.

    Yields:
        Upstream's training module; call its ``main`` with ``run.config``.
    """
    use_pyav_videos(run.config)
    if run.config.framework.name == "QwenFast":
        use_fast_tokenizer(Path(str(run.config.framework.action_model.fast_tokenizer_path)))
    if run.cotraining:
        register_vlm_datasets(run.config, run.backbone)
        native = import_cotrainer()
        trainer_class = native.VLAMTrainer
    else:
        from starVLA.training import train_starvla

        native, trainer_class = train_starvla, train_starvla.VLATrainer
    native_step = trainer_class._train_step
    native_log = trainer_class._log_metrics

    def train_step(trainer: Any, batch_vla: list[dict[str, Any]], batch_vlm: object = None) -> dict[str, float]:
        ctx.raise_if_cancelled()
        return native_step(trainer, batch_vla, batch_vlm)

    def log_metrics(trainer: Any, metrics: dict[str, Any]) -> None:
        native_log(trainer, metrics)
        ctx.progress(trainer.completed_steps, int(trainer.config.trainer.max_train_steps), _finite(metrics))

    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(trainer_class, "_train_step", train_step))
        stack.enter_context(patch.object(trainer_class, "_log_metrics", log_metrics))
        if run.cotraining:
            get_state_dict = native.accelerator.get_state_dict
            stack.enter_context(
                patch.object(
                    native.accelerator,
                    "get_state_dict",
                    lambda model, *args, **kwargs: saveable_state_dict(get_state_dict(model, *args, **kwargs)),
                ),
            )
            stack.enter_context(_vlm_loader_workers(run.config))
        else:
            state_dict = native._get_state_dict
            stack.enter_context(
                patch.object(
                    native,
                    "_get_state_dict",
                    lambda accelerator, model: saveable_state_dict(state_dict(accelerator, model)),
                ),
            )
        if data_parallel:
            from accelerate.utils import DistributedDataParallelKwargs

            handler = DistributedDataParallelKwargs(find_unused_parameters=True)
            stack.enter_context(patch.object(native.accelerator, "ddp_handler", handler))
        yield native


def import_cotrainer() -> Any:
    """Import upstream's co-training module, without DeepSpeed in the plugin's single-process mode.

    ``train_starvla`` builds no DeepSpeed plugin when ``STARVLA_DISABLE_DEEPSPEED=1``;
    ``train_starvla_cotrain`` builds one at import regardless, and DeepSpeed is not in the worker
    environment. Apply the same switch while the module is imported.

    Returns:
        The ``train_starvla_cotrain`` module.
    """
    import accelerate

    with contextlib.ExitStack() as stack:
        if os.environ.get("STARVLA_DISABLE_DEEPSPEED") == "1":
            stack.enter_context(patch.object(accelerate, "DeepSpeedPlugin", lambda *_args, **_kwargs: None))
        from starVLA.training import train_starvla_cotrain
    return train_starvla_cotrain


@contextlib.contextmanager
def _vlm_loader_workers(cfg: Any) -> Generator[None, None, None]:
    """Build upstream's VLM data loader with ``datasets.vlm_data.num_workers`` worker processes.

    Upstream hard-codes four. Forking them after the model was on the GPU stalled training on the
    first step, as forking video decoders does for the action data (``vla_data.num_workers``).
    Leaving the setting unset keeps upstream's four.

    Yields:
        Nothing; upstream's loader factory is restored on exit.
    """
    workers = getattr(cfg.datasets.vlm_data, "num_workers", None)
    if workers is None:
        yield
        return
    from torch.utils.data import DataLoader

    dataloaders: Any = importlib.import_module("starVLA.dataloader")  # nosemgrep  # Fixed module name.
    make = dataloaders.make_vlm_dataloader

    def make_vlm_dataloader(config: Any) -> dict[str, Any]:
        module = make(config)
        loader = module["train_dataloader"]
        module["train_dataloader"] = DataLoader(
            loader.dataset,
            batch_size=loader.batch_size,
            collate_fn=loader.collate_fn,
            num_workers=int(workers),
        )
        return module

    with patch.object(dataloaders, "make_vlm_dataloader", make_vlm_dataloader):
        yield


def saveable_state_dict(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Give tensors that share storage their own copy, which safetensors requires.

    Upstream's ``save_file`` rejects Qwen3's tied embedding and head storage; both keys are kept.

    Returns:
        The state dict, with every tensor contiguous and no storage shared.
    """
    seen = set()
    result = {}
    for key, tensor in state.items():
        pointer = tensor.untyped_storage().data_ptr()
        result[key] = tensor.contiguous().clone() if pointer in seen else tensor.contiguous()
        seen.add(pointer)
    return result


def _finite(metrics: Mapping[str, Any]) -> dict[str, float]:
    return {
        key: float(value)
        for key, value in metrics.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    }


# Inference ----------------------------------------------------------------------------------------


def normalize_state(processor: Any, state: dict[str, Any]) -> dict[str, Any]:
    """Normalize raw state groups with the training transforms, as the inference wrapper expects.

    Returns:
        The normalized state groups.

    Raises:
        TypeError: If a state transform needs an unsupported inference path.
    """
    from starVLA.dataloader.gr00t_lerobot.transform.state_action import StateActionToTensor, StateActionTransform

    for transform in processor.transform.transforms:
        if not any(key.startswith("state.") for key in transform.apply_to):
            continue
        if not isinstance(transform, (StateActionToTensor, StateActionTransform)):
            msg = "Unsupported state transform; add an explicit inference implementation before deploying."
            raise TypeError(msg)
        state = transform(state)
    return state


def seed_everything(seed: int) -> None:
    """Seed the global generators StarVLA samples its noise from."""
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % 2**32)  # ruff: ignore[numpy-legacy-random]  # Seed upstream's global RNG.
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
