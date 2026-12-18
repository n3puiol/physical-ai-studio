# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Validate Ora checkpoints and write Physical AI Runtime packages.

Layout::

    <package>/
      manifest.json                 Runtime manifest (backend ``ora``)
      ora.ora/
        package.json                format, I/O mapping, camera sizes, decoding, provenance
        model/                      upstream checkpoint; for ``openvino``, converted models replace its weights

Packages contain model data and provenance only. Executable code stays in the
installed plugin and its pinned worker environments.
"""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any

from physicalai.engine import copy_files, staged_package
from physicalai.inference.data.features import InferenceFeature, InferenceFeatureDtype, InferenceFeatureType
from physicalai.inference.manifest import ComponentSpec, Manifest, MetadataSpec, ModelSpec, PolicySource, PolicySpec
from physicalai.inference.utils import contained_path

from physicalai_ora_policy_plugin.runtime.actions import ACTION_DIM, CHUNK_STEPS, WINDOW_STEPS
from physicalai_ora_policy_plugin.runtime.descriptor import (
    ARTIFACT_NAME,
    BACKEND,
    DESCRIPTOR_NAME,
    EMBODIMENT,
    FORMAT_VERSION,
    POLICY,
    DecodeSettings,
    IoSpec,
    check_camera_shapes,
    check_io,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

_CREATED_BY = "physicalai-ora-policy-plugin"
_ARCHITECTURE = "Qwen3_5ForConditionalGeneration"
_PROTOCOL = "direct_action_v1"
_PRECISION = "bf16"

_WEIGHTS = "model.safetensors"
# Upstream's loaders enable remote code, so only these names are ever copied: no Python files.
_CHECKPOINT_FILES = (
    "config.json",
    "ora_config.json",
    "action_config.json",
    "norm_stats.json",
    "action_tokenizer.pt",
    "action_tokenizer_stats.json",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    _WEIGHTS,
)


def read_checkpoint(checkpoint: Path) -> tuple[str, dict[str, str]]:
    """Validate an Ora checkpoint folder and the digests it records about its own files.

    Returns:
        Precision, as upstream records it, and the SHA-256 of every file that goes into the package.

    Raises:
        FileNotFoundError: If a checkpoint file is missing.
        ValueError: If the checkpoint is not a supported Ora release, or a file was altered or is a symbolic link.
    """
    missing = [name for name in _CHECKPOINT_FILES if not (checkpoint / name).exists()]
    if missing:
        msg = f"Not an Ora checkpoint, missing {missing} in {checkpoint}."
        raise FileNotFoundError(msg)
    linked = [name for name in _CHECKPOINT_FILES if (checkpoint / name).is_symlink()]
    if linked:
        msg = f"Checkpoint files {linked} are symbolic links. Download the checkpoint with `hf download --local-dir`."
        raise ValueError(msg)
    files = {name: _sha256(contained_path(checkpoint, name, kind="file")) for name in _CHECKPOINT_FILES}

    config = _read_json(checkpoint / "config.json")
    if config.get("architectures") != [_ARCHITECTURE]:
        msg = f"Expected a {_ARCHITECTURE} checkpoint, got {config.get('architectures')!r}."
        raise ValueError(msg)
    action = _read_json(checkpoint / "action_config.json")
    contract = (
        action.get("action_protocol"),
        action.get("emitted_action_horizon"),
        action.get("trained_action_start_offset_steps"),
    )
    if contract != (_PROTOCOL, CHUNK_STEPS, CHUNK_STEPS):
        msg = f"Unsupported Ora action contract {contract}; expected {(_PROTOCOL, CHUNK_STEPS, CHUNK_STEPS)}."
        raise ValueError(msg)
    if EMBODIMENT not in _read_json(checkpoint / "norm_stats.json"):
        msg = f"The checkpoint has no normalization statistics for {EMBODIMENT!r}."
        raise ValueError(msg)

    references = {
        "ora_config.json": config.get("ora_native_config"),
        "norm_stats.json": config.get("ora_norm_stats"),
        "action_tokenizer.pt": action.get("action_tokenizer_checkpoint"),
        "action_tokenizer_stats.json": action.get("action_tokenizer_statistics"),
    }
    for name, reference in references.items():
        if reference != {"path": name, "sha256": files[name]}:
            msg = f"{name} does not match the digest the checkpoint records for it: {reference!r}."
            raise ValueError(msg)
    precision = config.get("ora_precision")
    if not isinstance(precision, str):
        msg = "The checkpoint's config.json does not record ora_precision."
        raise ValueError(msg)  # ruff: ignore[type-check-without-type-error]  # Invalid checkpoint content.
    return precision, files


def write_checkpoint_package(
    checkpoint: Path,
    output: Path,
    *,
    package_format: str,
    io: IoSpec,
    camera_shapes: Mapping[str, tuple[int, int]],
    decode: DecodeSettings,
    context_tokens: int,
    environment: Mapping[str, Any],
    lockstep: bool,
    convert: Callable[[Path, Path], dict[str, Any]] | None = None,
) -> Path:
    """Package an upstream checkpoint, unchanged or with converted weights.

    Args:
        checkpoint: Ora checkpoint folder.
        output: New package directory.
        package_format: ``reference`` or ``openvino``.
        io: Runtime I/O mapping.
        camera_shapes: Ora camera name to ``(height, width)``.
        decode: Token selection settings.
        context_tokens: Longest attention history an episode may build up.
        environment: Provenance of the environment that runs the package.
        lockstep: Play five rows per prediction, for a robot or simulation that waits for the model.
        convert: Called with the checkpoint and the package's model folder. It writes models that
            replace the checkpoint's weights, and returns a record of the conversion.

    Returns:
        The completed package directory.

    Raises:
        ValueError: If the format cannot run this checkpoint's precision, or an option is invalid.
    """
    check_io(io)
    shapes = check_camera_shapes(camera_shapes)
    if isinstance(context_tokens, bool) or not isinstance(context_tokens, int) or context_tokens < 1:
        msg = f"context_tokens must be a positive integer, got {context_tokens!r}."
        raise ValueError(msg)
    precision, files = read_checkpoint(checkpoint)
    if precision != _PRECISION:
        msg = f"Ora packages need a {_PRECISION} checkpoint, got {precision!r}."
        raise ValueError(msg)

    with staged_package(output, sources=(checkpoint,)) as staged:
        artifact = staged / ARTIFACT_NAME
        artifact.mkdir(parents=True)
        model, conversion = artifact / "model", {}
        if convert is None:
            copy_files(checkpoint, model, _CHECKPOINT_FILES)
        else:
            copy_files(checkpoint, model, [name for name in _CHECKPOINT_FILES if name != _WEIGHTS])
            conversion = {"conversion": {**convert(checkpoint, model), "source_sha256": files.pop(_WEIGHTS)}}
            files |= {path.name: _sha256(path) for path in sorted(model.iterdir()) if path.name not in files}
        descriptor = {
            "format_version": FORMAT_VERSION,
            "policy": POLICY,
            "format": package_format,
            "model_dir": "model",
            "precision": precision,
            "io": io.to_dict(),
            "camera_shapes": {camera: list(size) for camera, size in shapes.items()},
            "decode": decode.to_dict(),
            "context_tokens": context_tokens,
            "environment": dict(environment),
            "files": files,
            **conversion,
        }
        (artifact / DESCRIPTOR_NAME).write_text(json.dumps(descriptor, indent=2) + "\n", encoding="utf-8")
        inputs, outputs = _manifest_features(io, shapes, CHUNK_STEPS if lockstep else WINDOW_STEPS)
        trimmer = [ComponentSpec(type="action_chunk_trimmer", n_action_steps=CHUNK_STEPS)] if lockstep else []
        Manifest(
            policy=PolicySpec(name=POLICY, source=PolicySource()),
            model=ModelSpec(
                artifacts={BACKEND: ARTIFACT_NAME},
                postprocessors=trimmer,
                input_features=inputs,
                output_features=outputs,
            ),
            metadata=MetadataSpec(created_by=_CREATED_BY),
        ).save(staged / "manifest.json")
    return output.expanduser()


def _manifest_features(
    io: IoSpec,
    shapes: Mapping[str, tuple[int, int]],
    rows: int,
) -> tuple[list[ComponentSpec], list[ComponentSpec]]:
    inputs = [_feature("VISUAL", (*shapes[key], 3), f"images.{camera}", "uint8") for key, camera in io.cameras.items()]
    inputs.extend((
        _feature("STATE", (ACTION_DIM,), "state", "float32"),
        _feature("LANGUAGE", (), "task", "string"),
    ))
    return inputs, [_feature("ACTION", (rows, ACTION_DIM), "action", "float32")]


def _feature(ftype: str, shape: Sequence[int], name: str, dtype: str) -> ComponentSpec:
    return ComponentSpec.from_class(
        InferenceFeature,
        ftype=InferenceFeatureType(ftype),
        shape=tuple(shape),
        name=name,
        dtype=InferenceFeatureDtype(dtype),
    )


def _read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        msg = f"Expected a JSON object in {path}."
        raise ValueError(msg)  # ruff: ignore[type-check-without-type-error]  # Invalid checkpoint content.
    return data


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


__all__ = ["read_checkpoint", "write_checkpoint_package"]
