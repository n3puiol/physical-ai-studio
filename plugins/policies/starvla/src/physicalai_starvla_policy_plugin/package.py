# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Data-only StarVLA Runtime packages with explicit robot I/O and locked provenance."""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from physicalai.inference.utils.observation import extract_images, extract_task, to_hwc_uint8

from ._worker.starvla_worker_common import (
    BACKBONES,
    DEFAULT_BACKBONE,
    FAST_TOKENIZER_FILES,
    WORLD_MODEL_FRAMEWORKS,
    WORLD_MODELS,
    trained_with_state,
    unsupported_backbone,
    world_model_problem,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from . import environments

BACKEND = "starvla"
ARTIFACT = "policy.starvla"
RUN_INFO = "physicalai_run.json"
# StarVLA picks its VLM implementation by a substring of the backbone path (BACKBONES); packages name
# the backbone folder after it and record that name as "backbone" in package.json. Packages without
# the field hold Qwen3-VL.
BACKBONE_DIR = BACKBONES[DEFAULT_BACKBONE]
# StarVLA also reads this marker in the backbone path: it enables the action tokens of StarVLA's
# "-Action" backbones, which QwenFast predicts. Packages keep it in the backbone folder's name.
ACTION_MARKER = "-Action"
# World-model packages keep the diffusers folder (model_index.json and its parts) under these names.
WORLD_MODEL_FOLDERS = {folder: kind for kind, (folder, _pipeline) in WORLD_MODELS.items()}
# QwenFast packages carry their FAST action tokenizer's data files (never its code) in this folder.
FAST_DIR = "FAST"
# Config settings the packager and Runtime decide from: the framework and its environment, the
# backbone (replaced by the package's folder at inference), whether training used state, the action
# chunk length, and QwenFast's tokenizer. An export override may not change them or their parents.
PROTECTED_CONFIG_KEYS = (
    "framework.name",
    "framework.qwenvl.base_vlm",
    "framework.world_model.base_wm",
    "framework.action_model.action_horizon",
    "framework.action_model.future_action_window_size",
    "framework.action_model.past_action_window_size",
    "framework.action_model.fast_tokenizer_path",
    "datasets.vla_data.include_state",
)
_OVERRIDE_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
_SLICE_BOUNDS = 2
_VECTOR_BATCH_RANK = 2


@dataclass(frozen=True)
class IoSpec:
    """Map ordered StarVLA video/state/action keys to Runtime cameras and vector slices.

    State/action slices refer to the Runtime vectors, not normalized model values.
    Empty state explicitly disables proprioception. Actions cover the output vector
    exactly once; their names must match the checkpoint's training DataConfig.
    """

    cameras: dict[str, str]
    state: dict[str, tuple[int, int]]
    action: dict[str, tuple[int, int]]

    def __post_init__(self) -> None:
        """Reject ambiguous or incomplete robot mappings.

        Raises:
            ValueError: If keys or vector slices are invalid.
        """
        if not isinstance(self.cameras, dict) or not self.cameras:
            msg = "At least one explicit camera mapping is required."
            raise ValueError(msg)
        if any(
            not isinstance(k, str) or not k.startswith("video.") or not isinstance(v, str) or not v
            for k, v in self.cameras.items()
        ):
            msg = "Cameras must map StarVLA video.<key> names to nonempty Runtime camera names."
            raise ValueError(msg)
        for label, mapping in (("state", self.state), ("action", self.action)):
            if not isinstance(mapping, dict) or (label == "action" and not mapping):
                msg = f"Invalid {label} mapping."
                raise ValueError(msg)
            spans = []
            for key, bounds in mapping.items():
                if not isinstance(key, str) or not key.startswith(f"{label}."):
                    msg = f"Invalid {label} key {key!r}."
                    raise ValueError(msg)
                if (
                    not isinstance(bounds, (list, tuple))
                    or len(bounds) != _SLICE_BOUNDS
                    or any(type(v) is not int for v in bounds)
                    or not 0 <= bounds[0] < bounds[1]
                ):
                    msg = f"Invalid {label} slice for {key!r}."
                    raise ValueError(msg)
                spans.append(tuple(bounds))
            end = 0
            for start, stop in sorted(spans):
                if start < end or (label == "action" and start != end):
                    msg = f"Overlapping or incomplete {label} slices."
                    raise ValueError(msg)
                end = stop

    @property
    def action_dim(self) -> int:
        """Width of the Runtime action vector."""
        return max(end for _, end in self.action.values())

    @classmethod
    def from_dict(cls, value: object) -> IoSpec:
        """Validate the JSON form of an I/O mapping, which may come from an untrusted package.

        Returns:
            Validated mapping.

        Raises:
            ValueError: If the mapping is malformed.
        """
        if not isinstance(value, dict) or set(value) != {"cameras", "state", "action"}:
            msg = "I/O mapping needs cameras, state, and action entries."
            raise ValueError(msg)
        return cls(**value)


def config_value(config_yaml: str | Path | None, overrides: Sequence[str], key: str) -> str | None:
    """Return a dotted string setting from a StarVLA YAML file, letting ``KEY=VALUE`` overrides win.

    Returns:
        The value, or ``None`` when neither the overrides nor the file set a non-empty string.
    """
    for token in reversed(overrides):
        name, _, value = token.removeprefix("--").partition("=")
        if name == key and value.strip():
            return value.strip().strip("'\"")
    if config_yaml is None:
        return None
    import yaml  # ruff: ignore[import-outside-top-level]  # Only needed when reading training configs.

    data: object = yaml.safe_load(Path(config_yaml).expanduser().read_text(encoding="utf-8"))
    for part in key.split("."):
        data = data.get(part) if isinstance(data, dict) else None
    return data if isinstance(data, str) and data else None


def framework_from_config(config_yaml: str | Path | None, overrides: Sequence[str] = ()) -> str | None:
    """Return ``framework.name`` from a StarVLA YAML file, letting ``framework.name=...`` overrides win.

    Returns:
        The framework name, or ``None`` when neither the overrides nor the file set one.
    """
    return config_value(config_yaml, overrides, "framework.name")


def backbone_from_config(config_yaml: str | Path | None, overrides: Sequence[str] = ()) -> str:
    """Return the backbone type StarVLA loads for a training config.

    World-model frameworks read ``framework.world_model.base_wm``; the others
    ``framework.qwenvl.base_vlm``.

    Returns:
        A key of ``environments.BACKBONE_ENVIRONMENTS``.
    """
    from . import environments  # ruff: ignore[import-outside-top-level]  # Keep package.py free of isolate on import.

    policy = framework_from_config(config_yaml, overrides)
    key = "framework.world_model.base_wm" if policy in WORLD_MODEL_FRAMEWORKS else "framework.qwenvl.base_vlm"
    return environments.backbone_for(policy, config_value(config_yaml, overrides, key))


def package_environment(descriptor: dict[str, Any]) -> environments.PolicyEnvironment:
    """Return the worker environment a validated package runs in: its framework on its backbone type.

    Returns:
        The environment declaration.
    """
    from . import environments  # ruff: ignore[import-outside-top-level]  # Keep package.py free of isolate on import.

    folder = str(descriptor.get("backbone", BACKBONE_DIR)).removesuffix(ACTION_MARKER)
    kind = WORLD_MODEL_FOLDERS.get(folder) or next(
        (model_type for model_type, name in BACKBONES.items() if name == folder),
        DEFAULT_BACKBONE,
    )
    return environments.for_policy(descriptor["policy"], kind)


def checkpoint_uses_state(config_yaml: Path) -> bool:
    """Whether a run's checkpoint was trained with proprioceptive state (``include_state``).

    Returns:
        True when StarVLA's loader packed state into the run's training samples.
    """
    import yaml  # ruff: ignore[import-outside-top-level]  # Only needed when reading training configs.

    data = yaml.safe_load(Path(config_yaml).read_text(encoding="utf-8"))
    datasets = data.get("datasets") if isinstance(data, dict) else None
    vla_data = datasets.get("vla_data") if isinstance(datasets, dict) else None
    return trained_with_state(vla_data if isinstance(vla_data, dict) else {})


def contained_file(root: Path, relative: object) -> Path:
    """Resolve a package file, rejecting absolute paths and symlink escapes.

    Returns:
        Resolved file path inside the package.

    Raises:
        ValueError: If the path is invalid or missing.
    """
    if not isinstance(relative, str) or Path(relative).is_absolute():
        msg = "Package paths must be relative strings."
        raise ValueError(msg)
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        msg = "Package file is missing or escapes the artifact."
        raise ValueError(msg)
    return path


def parse_config_overrides(overrides: Sequence[str]) -> list[tuple[str, Any]]:
    """Check ``KEY=VALUE`` config overrides, as StarVLA's ``--config_override`` takes them.

    Keys are dotted paths into the checkpoint's ``config.yaml``; a leading ``--`` is dropped. Values
    are parsed as YAML, as OmegaConf's dotlist does, so ``false`` and ``8`` are a boolean and an int.

    Returns:
        ``(key, value)`` pairs in order.

    Raises:
        TypeError: If the overrides are one string instead of a list.
        ValueError: If an override is not ``KEY=VALUE`` with a dotted key, or touches a protected key.
    """
    import yaml  # ruff: ignore[import-outside-top-level]  # Only needed when overrides are given.

    if isinstance(overrides, str):
        msg = "Config overrides are a list of KEY=VALUE strings, not one string."
        raise TypeError(msg)
    parsed: list[tuple[str, Any]] = []
    for item in overrides:
        key, separator, value = item.removeprefix("--").partition("=") if isinstance(item, str) else ("", "", "")
        if not separator or not _OVERRIDE_KEY.fullmatch(key):
            msg = f"Config override {item!r} is not KEY=VALUE with a dotted key."
            raise ValueError(msg)
        for protected in PROTECTED_CONFIG_KEYS:
            if key == protected or protected.startswith(f"{key}.") or key.startswith(f"{protected}."):
                msg = f"Config override {key!r} would change {protected}, which the package is built from."
                raise ValueError(msg)
        parsed.append((key, yaml.safe_load(value) if value else ""))
    return parsed


def apply_config_overrides(config: dict[str, Any], overrides: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    """Set parsed overrides in a loaded config, creating missing parents.

    Returns:
        The same config, changed in place.

    Raises:
        ValueError: If a key passes through a setting that is not a mapping.
    """
    for key, value in overrides:
        *parents, leaf = key.split(".")
        node: Any = config
        try:
            for part in parents:
                node = node.setdefault(part, {})
            node[leaf] = value
        except (AttributeError, TypeError) as error:
            msg = f"Config override {key!r} passes through a setting that is not a mapping in the checkpoint's config."
            raise ValueError(msg) from error
    return config


def load_descriptor(artifact: Path) -> dict[str, Any]:
    """Read and validate a package before starting its isolated model worker.

    Returns:
        Validated package metadata.

    Raises:
        ValueError: If metadata, paths, or environment pins are invalid.
    """
    from . import environments  # ruff: ignore[import-outside-top-level]  # Keep package.py free of isolate on import.

    descriptor = json.loads(contained_file(artifact, "package.json").read_text())
    if (
        not isinstance(descriptor, dict)
        or type(descriptor.get("format_version")) is not int
        or descriptor["format_version"] != 1
        or descriptor.get("policy") not in environments.POLICY_ENVIRONMENTS
    ):
        msg = "Unsupported StarVLA package descriptor."
        raise ValueError(msg)
    backbone = descriptor.get("backbone", BACKBONE_DIR)
    vlm_folders = {name + suffix for name in BACKBONES.values() for suffix in ("", ACTION_MARKER)}
    if backbone not in vlm_folders | set(WORLD_MODEL_FOLDERS):
        msg = "Unsupported StarVLA package backbone."
        raise ValueError(msg)
    if descriptor.get("environment") != package_environment(descriptor).provenance():
        msg = "StarVLA environment pins differ; install the plugin version that exported this package."
        raise ValueError(msg)
    if not isinstance(descriptor.get("unnorm_key"), str) or not descriptor["unnorm_key"]:
        msg = "An explicit normalization key is required."
        raise ValueError(msg)
    IoSpec.from_dict(descriptor.get("io"))
    checkpoint = contained_file(artifact, descriptor.get("checkpoint"))
    if checkpoint.suffix != ".safetensors":
        msg = "Only safetensors checkpoints are supported."
        raise ValueError(msg)
    contained_file(artifact, "model/config.yaml")
    contained_file(artifact, "model/dataset_statistics.json")
    if "config_overrides" in descriptor:
        overrides = descriptor["config_overrides"]
        if not isinstance(overrides, list) or not overrides or not all(isinstance(item, str) for item in overrides):
            msg = "Package config_overrides must be a non-empty list of KEY=VALUE strings."
            raise ValueError(msg)
        parse_config_overrides(overrides)
    # A world model is a diffusers folder: model_index.json names its parts.
    contained_file(artifact, f"{backbone}/{'model_index.json' if backbone in WORLD_MODEL_FOLDERS else 'config.json'}")
    if descriptor["policy"] == "QwenFast":
        if descriptor.get("fast_tokenizer") != FAST_DIR:
            msg = "QwenFast packages carry their FAST tokenizer."
            raise ValueError(msg)
        for name in FAST_TOKENIZER_FILES:
            contained_file(artifact, f"{FAST_DIR}/{name}")
    return descriptor


def write_package(
    checkpoint: Path,
    output: Path,
    *,
    backbone: Path,
    io: IoSpec,
    unnorm_key: str,
    overrides: Sequence[str] = (),
) -> Path:
    """Atomically package a local safetensors checkpoint and local backbone for Runtime.

    Existing exports are never overwritten. Only model data is copied; package
    configuration cannot introduce Python files into the worker environment. A checkpoint
    trained without proprioceptive state (StarVLA's ``include_state``, off by default) gets a
    package that maps none, so Runtime neither requires nor sends it.

    ``overrides`` (``KEY=VALUE``) change the packaged ``config.yaml``, which the worker and the
    OpenVINO export build the model from; the run's own config is left as trained, and
    ``package.json`` records them. Settings the package is built from are refused.

    Returns:
        Completed Runtime package directory.

    Raises:
        ValueError: If model files, normalization key, or paths are invalid.
    """
    parsed_overrides = parse_config_overrides(overrides)
    checkpoint = checkpoint.expanduser().resolve(strict=True)
    if checkpoint.suffix != ".safetensors" or not checkpoint.is_file():
        msg = "Export needs a local .safetensors checkpoint, not a pickle/.pt file."
        raise ValueError(msg)
    run_dir = checkpoint.parents[1]
    for name in ("config.yaml", "dataset_statistics.json"):
        contained_file(run_dir, name)
    backbone = backbone.expanduser().resolve(strict=True)
    spec, folder = _package_environment(run_dir / "config.yaml", backbone)
    if not checkpoint_uses_state(run_dir / "config.yaml"):
        io = replace(io, state={})
    stats = json.loads((run_dir / "dataset_statistics.json").read_text())
    if not isinstance(stats, dict) or unnorm_key not in stats:
        msg = "unnorm_key is not present in the checkpoint's dataset statistics."
        raise ValueError(msg)
    fast = _fast_tokenizer(run_dir / "config.yaml") if spec.policy == "QwenFast" else None
    if not any(backbone.rglob("*.safetensors") if folder in WORLD_MODEL_FOLDERS else backbone.glob("*.safetensors")):
        msg = "The local backbone must contain safetensors weights."
        raise ValueError(msg)
    from physicalai.engine import staged_package  # ruff: ignore[import-outside-top-level]  # Export-only Studio import.

    destination = output.expanduser().resolve()
    with staged_package(output, sources=(checkpoint, backbone)) as staged:
        artifact = staged / ARTIFACT
        model = artifact / "model"
        (model / "checkpoints").mkdir(parents=True)
        shutil.copy2(checkpoint, model / "checkpoints" / "model.safetensors")
        shutil.copy2(run_dir / "dataset_statistics.json", model / "dataset_statistics.json")
        copy_config(run_dir / "config.yaml", model / "config.yaml", parsed_overrides)
        _copy_backbone(backbone, artifact / folder)
        descriptor = {
            "format_version": 1,
            "policy": spec.policy,
            "environment": spec.provenance(),
            "checkpoint": "model/checkpoints/model.safetensors",
            "unnorm_key": unnorm_key,
            "io": asdict(io),
            "backbone": folder,
        }
        if parsed_overrides:
            descriptor["config_overrides"] = [item.removeprefix("--") for item in overrides]
        if fast is not None:
            (artifact / FAST_DIR).mkdir()
            for name in FAST_TOKENIZER_FILES:
                shutil.copy2(fast / name, artifact / FAST_DIR / name)
            descriptor["fast_tokenizer"] = FAST_DIR
        (artifact / "package.json").write_text(json.dumps(descriptor, indent=2) + "\n")
        load_descriptor(artifact)
        _write_manifest(staged, spec.policy)
    return destination


def _package_environment(config_yaml: Path, backbone: Path) -> tuple[environments.PolicyEnvironment, str]:
    """Return the environment a run's package runs in, and the package folder for its backbone.

    Returns:
        The framework's environment on the backbone's type, and the folder name.
    """
    from . import environments  # ruff: ignore[import-outside-top-level]  # Keep package.py free of isolate on import.

    policy = framework_from_config(config_yaml) or ""
    kind, folder = _backbone_folder(backbone, policy)
    return environments.for_policy(policy, kind), folder


def _backbone_folder(backbone: Path, policy: str) -> tuple[str, str]:
    """Return a backbone's type and the package folder named for it.

    StarVLA selects the VLM or world-model implementation, and enables action tokens, by substrings
    of its path.

    Returns:
        The backbone type and the folder name, keeping StarVLA's "-Action" marker.

    Raises:
        ValueError: If the backbone is not a supported type for the framework.
    """
    if policy in WORLD_MODEL_FRAMEWORKS:
        kind = WORLD_MODEL_FRAMEWORKS[policy]
        problem = world_model_problem(backbone, kind)
        if problem is not None:
            msg = f"{policy} needs a {WORLD_MODELS[kind][0]} world model. {problem}"
            raise ValueError(msg)
        return kind, WORLD_MODELS[kind][0]
    config = json.loads(contained_file(backbone, "config.json").read_text())
    problem = unsupported_backbone(config)
    if problem is not None:
        raise ValueError(problem)
    model_type = config.get("model_type") if isinstance(config, dict) else None
    if model_type not in BACKBONES:
        msg = "This plugin requires a Qwen3-VL or Qwen3.5 backbone."
        raise ValueError(msg)
    return model_type, BACKBONES[model_type] + (ACTION_MARKER if ACTION_MARKER in backbone.name else "")


def _fast_tokenizer(config_yaml: Path) -> Path:
    """Return the FAST tokenizer folder a QwenFast run was trained with.

    Raises:
        ValueError: If the run's config does not name an absolute folder with the tokenizer files.
    """
    import yaml  # ruff: ignore[import-outside-top-level]  # Only needed when reading training configs.

    data = yaml.safe_load(config_yaml.read_text(encoding="utf-8"))
    framework = data.get("framework") if isinstance(data, dict) else None
    action_model = framework.get("action_model") if isinstance(framework, dict) else None
    path = action_model.get("fast_tokenizer_path") if isinstance(action_model, dict) else None
    folder = Path(str(path)) if path else None
    if (
        folder is None
        or not folder.is_absolute()
        or not all((folder / name).is_file() for name in FAST_TOKENIZER_FILES)
    ):
        msg = "QwenFast packages carry the FAST tokenizer: set the run's framework.action_model.fast_tokenizer_path."
        raise ValueError(msg)
    return folder


def copy_config(source: Path, target: Path, overrides: Sequence[tuple[str, Any]]) -> None:
    """Copy a StarVLA config, with parsed config overrides applied (an exact copy without any)."""
    if not overrides:
        shutil.copy2(source, target)
        return
    import yaml  # ruff: ignore[import-outside-top-level]  # Only needed when overrides are given.

    config = apply_config_overrides(yaml.safe_load(source.read_text(encoding="utf-8")), overrides)
    target.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def _copy_backbone(source: Path, destination: Path) -> None:
    destination.mkdir()
    for path in source.rglob("*"):
        if path.suffix not in {".json", ".safetensors", ".txt", ".model", ".jinja"}:
            continue
        if any(part.startswith(".") for part in path.relative_to(source).parts):
            continue  # Download metadata, such as huggingface_hub's .cache folder.
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(source) or not resolved.is_file():
            msg = "Materialize backbone symlinks inside the source directory before export."
            raise ValueError(msg)
        target = destination / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(resolved, target)


def to_observation(inputs: Mapping[str, Any], io: IoSpec) -> dict[str, Any]:
    """Convert explicit Runtime camera and state mappings into named raw model inputs.

    Returns:
        Named uint8 images, raw float32 states, and task text.

    Raises:
        KeyError: If a camera or state is missing.
        ValueError: If state, image, or task values are invalid.
    """
    images = extract_images(inputs)
    video = {key: _image(np.asarray(images[camera])) for key, camera in io.cameras.items()}
    state = {}
    if io.state:
        raw = inputs.get("state", inputs.get("observation.state"))
        if raw is None:
            msg = "Observation is missing state."
            raise KeyError(msg)
        vector = np.asarray(raw, dtype=np.float32)
        if vector.ndim == _VECTOR_BATCH_RANK and vector.shape[0] == 1:
            vector = vector[0]
        width = max(end for _, end in io.state.values())
        if vector.ndim != 1 or vector.size < width or not np.isfinite(vector).all():
            msg = "Observation state must be a finite single vector covering the mapped slices."
            raise ValueError(msg)
        state = {key: vector[start:end][None].copy() for key, (start, end) in io.state.items()}
    try:
        task = extract_task(inputs)
    except KeyError as exc:
        msg = "Observation requires a task instruction string."
        raise ValueError(msg) from exc
    return {"video": video, "state": state, "task": task}


def _image(image: np.ndarray) -> np.ndarray:
    if not image.size or not np.isfinite(image).all():
        msg = "Camera images need finite pixel values and 1, 3, or 4 channels."
        raise ValueError(msg)
    if image.dtype != np.uint8 and (not np.issubdtype(image.dtype, np.floating) or image.min() < 0 or image.max() > 1):
        msg = "Images must be uint8 [0,255] or floating point [0,1]."
        raise ValueError(msg)
    try:
        return to_hwc_uint8(image)
    except ValueError as exc:
        msg = f"Invalid camera images: {exc}"
        raise ValueError(msg) from exc


def flatten_actions(actions: Mapping[str, Any], io: IoSpec) -> np.ndarray:
    """Reorder named native action groups into the explicitly mapped Runtime vector.

    Returns:
        Finite float32 action chunk of shape (1, horizon, action_dim).

    Raises:
        ValueError: If action keys, shapes, or values are invalid.
    """
    if set(actions) != set(io.action):
        msg = "Worker action keys differ from the package mapping."
        raise ValueError(msg)
    chunk = None
    for key, (start, end) in io.action.items():
        value = np.asarray(actions[key], dtype=np.float32)
        if (
            value.ndim != _VECTOR_BATCH_RANK
            or value.shape[1] != end - start
            or not value.shape[0]
            or not np.isfinite(value).all()
        ):
            msg = f"Invalid worker action shape or values for {key!r}."
            raise ValueError(msg)
        if chunk is None:
            chunk = np.empty((1, value.shape[0], io.action_dim), dtype=np.float32)
        if value.shape[0] != chunk.shape[1]:
            msg = "Worker action groups have different horizons."
            raise ValueError(msg)
        chunk[0, :, start:end] = value
    if chunk is None:  # IoSpec requires at least one action group.
        msg = "The package maps no action groups."
        raise ValueError(msg)
    return chunk


def _write_manifest(package: Path, policy: str) -> None:
    from physicalai.inference.manifest import (  # ruff: ignore[import-outside-top-level]  # Packaging-only Runtime imports.
        ComponentSpec,
        Manifest,
        MetadataSpec,
        ModelSpec,
        PolicySource,
        PolicySpec,
    )

    Manifest(
        policy=PolicySpec(name=policy, source=PolicySource()),
        model=ModelSpec(
            artifacts={BACKEND: ARTIFACT},
            callbacks=[
                ComponentSpec(class_path="physicalai_starvla_policy_plugin.runtime.StarVLAResetCallback", init_args={}),
            ],
        ),
        metadata=MetadataSpec(created_by="physicalai-starvla-policy-plugin"),
    ).save(package / "manifest.json")
