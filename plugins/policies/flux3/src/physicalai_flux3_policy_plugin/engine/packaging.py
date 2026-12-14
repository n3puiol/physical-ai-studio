# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Staged Physical AI Runtime packaging for FLUX 3 Action checkpoints and standalone exports."""

from __future__ import annotations

import json
import operator
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from physicalai.engine import Run, copy_files, run_job, staged_package
from physicalai.inference.manifest import Manifest, MetadataSpec, ModelSpec, PolicySource, PolicySpec
from physicalai.isolate import environment_record

from physicalai_flux3_policy_plugin.envs import ENV, OPENVINO_ENV, OPENVINO_WORKER_DIR, WORKER_FILE
from physicalai_flux3_policy_plugin.runtime.descriptor import (
    ARTIFACT_DIR,
    BACKEND,
    DEFAULT_SAMPLER,
    FORMAT_NATIVE,
    FORMAT_OPENVINO,
    OPENVINO_VAE_WEIGHT_FORMATS,
    OPENVINO_WEIGHT_FORMATS,
    PACKAGE_FORMAT_VERSION,
    POLICY_NAME,
    SAMPLER_KEYS,
    normalize_cameras,
    validate_frame_hw,
    validate_optional_str,
    validate_sampler,
)

_VALID_EXPORT_DTYPES = frozenset({"bfloat16", "float32", "keep"})
_STANDALONE_PATTERNS = (
    "config.json",
    "config.native.json",
    "manifest.json",
    "model.safetensors",
    "policy_*processor*",
)
_STEP_DIR = re.compile(r"step-(\d+)")
_OPENVINO_DIR = "openvino"
_OPENVINO_OPTIONS = frozenset({"weights", "vae_weights", "verify", "verify_device"})


def export_flux3_package(
    source: Run | str | Path,
    output_path: str | Path,
    backend: str | None = "native",
    *,
    cameras: Mapping[str, str] | None = None,
    frame_hw: tuple[int, int] | None = None,
    sampler: Mapping[str, Any] | None = None,
    dtype: str = "bfloat16",
    interpreter: str | Path | None = None,
    video_vae_id: str | None = None,
    text_encoder_id: str | None = None,
    **options: Any,  # ruff: ignore[any-type]  # Matches TrainingEngine.export signature.
) -> Path:
    """Package a FLUX 3 checkpoint or standalone export for Physical AI Runtime.

    Accepts a :class:`Run` with a checkpoint, a training run directory containing
    completed ``step-N`` checkpoints, a completed ``step-N`` training checkpoint
    directory (with a ``COMPLETE`` marker), or an already-exported standalone
    directory (``model.safetensors``, ``config.json``, and ``manifest.json``).

    ``backend="openvino"`` (prototype) converts the policy to OpenVINO graphs in the plugin's OpenVINO
    worker environment instead of copying the checkpoint; options: ``weights`` (DiT: ``int8_asym``
    default, ``int4_sym``, ``fp16``, ``fp32``), ``vae_weights`` (``fp16`` default, ``int8_asym``,
    ``fp32``), ``verify`` (default ``True``) and ``verify_device`` (default ``"CPU"``).

    Returns:
        The completed Runtime package directory, loadable with ``InferenceModel``.

    Raises:
        ValueError: If *backend*, *dtype*, *cameras*, *frame_hw*, *sampler*,
            component IDs, *source*, or extra options are invalid.
    """
    if backend == FORMAT_OPENVINO:
        return _export_openvino_package(
            source,
            output_path,
            cameras=cameras,
            frame_hw=frame_hw,
            sampler=sampler,
            dtype=dtype,
            interpreter=interpreter,
            video_vae_id=video_vae_id,
            text_encoder_id=text_encoder_id,
            **options,
        )
    if backend not in {None, FORMAT_NATIVE}:
        msg = f"{BACKEND} exports the native or openvino format, got {backend!r}."
        raise ValueError(msg)
    if options:
        msg = f"{BACKEND} native export does not accept extra options: {', '.join(sorted(options))}."
        raise ValueError(msg)
    if dtype not in _VALID_EXPORT_DTYPES:
        msg = f"Unsupported export dtype {dtype!r}; expected one of {sorted(_VALID_EXPORT_DTYPES)}."
        raise ValueError(msg)

    video_vae_id = validate_optional_str(video_vae_id, label="video_vae_id")
    text_encoder_id = validate_optional_str(text_encoder_id, label="text_encoder_id")
    explicit_cameras = normalize_cameras(cameras) if cameras is not None else None
    explicit_sampler = validate_sampler(sampler) if sampler is not None else None

    resolved_source, is_standalone, train_config = _resolve_export_source(source)
    resolved_frame_hw = _resolve_frame_hw(frame_hw, train_config)
    env_record = environment_record(ENV, accelerator="cuda")

    with staged_package(output_path, sources=(resolved_source,)) as package_root:
        artifact_dir = package_root / ARTIFACT_DIR
        model_dir = artifact_dir / "model"
        if is_standalone:
            copy_files(resolved_source, model_dir, patterns=_STANDALONE_PATTERNS)
        else:
            model_dir.mkdir(parents=True, exist_ok=True)
            run_job(
                ENV,
                WORKER_FILE,
                "export_checkpoint",
                kwargs={
                    "checkpoint": str(resolved_source),
                    "output_dir": str(model_dir),
                    "dtype": dtype,
                },
                accelerator="cuda",
                interpreter=interpreter,
            )

        model_config = _read_json_if_present(
            model_dir / "config.native.json"
            if (model_dir / "config.native.json").is_file()
            else model_dir / "config.json",
        )
        descriptor: dict[str, Any] = {
            "format_version": PACKAGE_FORMAT_VERSION,
            "policy": POLICY_NAME,
            "model_dir": "model",
            "environment": env_record,
            "cameras": _resolve_cameras(explicit_cameras, train_config, model_config, resolved_source),
            "frame_hw": [resolved_frame_hw[0], resolved_frame_hw[1]],
            "sampler": _resolve_sampler(explicit_sampler, model_config),
        }
        if video_vae_id is not None:
            descriptor["video_vae_id"] = video_vae_id
        if text_encoder_id is not None:
            descriptor["text_encoder_id"] = text_encoder_id

        (artifact_dir / "package.json").write_text(
            json.dumps(descriptor, indent=2) + "\n",
            encoding="utf-8",
        )
        Manifest(
            policy=PolicySpec(name=POLICY_NAME, source=PolicySource()),
            model=ModelSpec(artifacts={BACKEND: ARTIFACT_DIR}),
            metadata=MetadataSpec(created_by="physicalai-flux3-policy-plugin"),
        ).save(package_root / "manifest.json")

    return Path(output_path).expanduser().resolve()


def _export_openvino_package(  # ruff: ignore[too-many-locals]
    source: Run | str | Path,
    output_path: str | Path,
    *,
    cameras: Mapping[str, str] | None,
    frame_hw: tuple[int, int] | None,
    sampler: Mapping[str, Any] | None,
    dtype: str,
    interpreter: str | Path | None,
    video_vae_id: str | None,
    text_encoder_id: str | None,
    weights: str = "int8_asym",
    vae_weights: str = "fp16",
    verify: bool = True,
    verify_device: str = "CPU",
    **options: Any,  # ruff: ignore[any-type]
) -> Path:
    """Convert a FLUX 3 checkpoint to OpenVINO graphs and stage them as a Runtime package.

    Returns:
        The completed Runtime package directory.

    Raises:
        ValueError: If an option is unknown or invalid.
        TypeError: If ``verify`` is not a boolean.
    """
    if options:
        msg = f"{BACKEND} OpenVINO export options are {sorted(_OPENVINO_OPTIONS)}; got {', '.join(sorted(options))}."
        raise ValueError(msg)
    if weights not in OPENVINO_WEIGHT_FORMATS:
        msg = f"Unsupported OpenVINO DiT weights {weights!r}; expected one of {list(OPENVINO_WEIGHT_FORMATS)}."
        raise ValueError(msg)
    if vae_weights not in OPENVINO_VAE_WEIGHT_FORMATS:
        msg = f"Unsupported OpenVINO VAE weights {vae_weights!r}; expected one of {list(OPENVINO_VAE_WEIGHT_FORMATS)}."
        raise ValueError(msg)
    if dtype not in _VALID_EXPORT_DTYPES:
        msg = f"Unsupported export dtype {dtype!r}; expected one of {sorted(_VALID_EXPORT_DTYPES)}."
        raise ValueError(msg)
    if not isinstance(verify, bool):
        msg = f"verify must be a boolean, got {verify!r}."
        raise TypeError(msg)
    video_vae_id = validate_optional_str(video_vae_id, label="video_vae_id")
    text_encoder_id = validate_optional_str(text_encoder_id, label="text_encoder_id")
    explicit_cameras = normalize_cameras(cameras) if cameras is not None else None
    explicit_sampler = validate_sampler(sampler) if sampler is not None else None

    resolved_source, is_standalone, train_config = _resolve_export_source(source)
    resolved_frame_hw = _resolve_frame_hw(frame_hw, train_config)
    source_config = _read_model_config(resolved_source) if is_standalone else None
    env_record = environment_record(OPENVINO_ENV, accelerator="cpu")

    with staged_package(output_path, sources=(resolved_source,)) as package_root:
        artifact_dir = package_root / ARTIFACT_DIR
        ov_dir = artifact_dir / _OPENVINO_DIR
        ov_dir.mkdir(parents=True)
        source_kwargs = (
            {"model_dir": str(resolved_source)}
            if is_standalone
            else {"checkpoint": str(resolved_source), "checkpoint_dtype": "bfloat16" if dtype == "keep" else dtype}
        )
        result = run_job(
            OPENVINO_ENV,
            OPENVINO_WORKER_DIR,
            "export",
            handler="flux3_ov_export",
            kwargs={
                **source_kwargs,
                "output_dir": str(ov_dir),
                "frame_hw": list(resolved_frame_hw),
                "sampler": _resolve_sampler(explicit_sampler, source_config),
                "video_vae_id": video_vae_id,
                "weights": weights,
                "vae_weights": vae_weights,
                "verify": verify,
                "verify_device": verify_device,
            },
            accelerator="cpu",
            interpreter=interpreter,
        )
        model_config = _read_json_if_present(ov_dir / "config.json")
        descriptor: dict[str, Any] = {
            "format_version": PACKAGE_FORMAT_VERSION,
            "policy": POLICY_NAME,
            "format": FORMAT_OPENVINO,
            "model_dir": _OPENVINO_DIR,
            "environment": env_record,
            "cameras": _resolve_cameras(explicit_cameras, train_config, model_config, resolved_source),
            "frame_hw": [resolved_frame_hw[0], resolved_frame_hw[1]],
            "sampler": _resolve_sampler(explicit_sampler, model_config),
            "export": {
                "weights": weights,
                "vae_weights": vae_weights,
                "video_vae_id": video_vae_id or (model_config or {}).get("video_vae_id"),
                "shapes": result.get("shapes") if isinstance(result, Mapping) else None,
                "verification": result.get("verification") if isinstance(result, Mapping) else None,
                "versions": result.get("versions") if isinstance(result, Mapping) else None,
            },
        }
        if text_encoder_id is not None:
            descriptor["text_encoder_id"] = text_encoder_id
        (artifact_dir / "package.json").write_text(json.dumps(descriptor, indent=2) + "\n", encoding="utf-8")
        Manifest(
            policy=PolicySpec(name=POLICY_NAME, source=PolicySource()),
            model=ModelSpec(artifacts={BACKEND: ARTIFACT_DIR}),
            metadata=MetadataSpec(created_by="physicalai-flux3-policy-plugin"),
        ).save(package_root / "manifest.json")

    return Path(output_path).expanduser().resolve()


def _read_model_config(directory: Path) -> dict[str, Any] | None:
    native = directory / "config.native.json"
    return _read_json_if_present(native if native.is_file() else directory / "config.json")


def _resolve_export_source(source: Run | str | Path) -> tuple[Path, bool, dict[str, Any] | None]:
    run_root: Path | None = None
    if isinstance(source, Run):
        if source.framework != BACKEND or source.checkpoint is None:
            msg = f"Export needs a {BACKEND} run with a checkpoint."
            raise ValueError(msg)
        if source.output_dir is not None:
            run_root = Path(source.output_dir).expanduser().resolve()
        raw_input = Path(source.checkpoint).expanduser()
    else:
        raw_input = Path(source).expanduser()

    is_symlink = raw_input.is_symlink()
    raw = raw_input.resolve(strict=True)
    if not raw.is_dir():
        msg = f"FLUX 3 export source is not a directory: {raw}"
        raise ValueError(msg)

    if _is_standalone_export(raw):
        return raw, True, _find_train_config(run_root, raw, raw.parent)

    step_dirs = _find_step_dirs(raw)
    if step_dirs:
        _, latest = max(step_dirs, key=operator.itemgetter(0))
        return latest, False, _read_json_if_present(raw / "flux3_train.json")

    if is_symlink:
        msg = f"FLUX 3 checkpoint directory must not be a symbolic link: {raw_input}"
        raise ValueError(msg)

    if (raw / "COMPLETE").is_file():
        return raw, False, _find_train_config(run_root, raw.parent)

    if (raw / "model.safetensors").is_file() or (raw / "config.json").is_file():
        msg = (
            f"Standalone FLUX 3 export at {raw} is incomplete; "
            "expected model.safetensors, config.json, and manifest.json."
        )
        raise ValueError(msg)

    msg = (
        f"FLUX 3 export source {raw} has no completed step-N checkpoint (with COMPLETE marker) "
        "and is not a standalone export (model.safetensors, config.json, manifest.json)."
    )
    raise ValueError(msg)


def _is_standalone_export(directory: Path) -> bool:
    return (
        (directory / "model.safetensors").is_file()
        and (directory / "config.json").is_file()
        and (directory / "manifest.json").is_file()
    )


def _find_step_dirs(directory: Path) -> list[tuple[int, Path]]:
    return [
        (int(match.group(1)), child.resolve(strict=True))
        for child in directory.iterdir()
        if not child.is_symlink()
        and child.is_dir()
        and (child / "COMPLETE").is_file()
        and (match := _STEP_DIR.fullmatch(child.name))
    ]


def _read_json_if_present(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        msg = f"Expected a JSON object in {path}."
        raise TypeError(msg)
    return data


def _find_train_config(*directories: Path | None) -> dict[str, Any] | None:
    for directory in directories:
        if directory is not None:
            loaded = _read_json_if_present(directory / "flux3_train.json")
            if loaded is not None:
                return loaded
    return None


def _resolve_cameras(
    explicit: dict[str, str] | None,
    train_config: Mapping[str, Any] | None,
    model_config: Mapping[str, Any] | None,
    resolved_source: Path,
) -> dict[str, str]:
    if explicit is not None:
        return explicit

    manifest_candidates: list[Path] = []
    if train_config is not None:
        index_dir = train_config.get("index_dir")
        if isinstance(index_dir, str) and index_dir:
            manifest_candidates.append(Path(index_dir) / "manifest.json")
    manifest_candidates.append(resolved_source.parent / "index" / "manifest.json")

    for manifest_path in manifest_candidates:
        manifest = _read_json_if_present(manifest_path)
        if manifest is not None:
            cameras = manifest.get("cameras")
            if isinstance(cameras, Mapping) and cameras:
                return normalize_cameras(cameras)

    camera_keys = _camera_keys_from_configs(model_config, train_config)
    if camera_keys:
        return normalize_cameras({key: key.removeprefix("images.") for key in camera_keys})

    msg = "Unable to derive camera mapping; pass cameras={'images.<stream>': '<obs_camera>'} to export()."
    raise ValueError(msg)


def _camera_keys_from_configs(
    model_config: Mapping[str, Any] | None,
    train_config: Mapping[str, Any] | None,
) -> list[str]:
    for source in (model_config, (train_config or {}).get("policy")):
        if isinstance(source, Mapping):
            keys = source.get("camera_keys")
            if isinstance(keys, list) and keys and all(isinstance(k, str) and k for k in keys):
                return keys
    return []


def _resolve_frame_hw(
    explicit: tuple[int, int] | None,
    train_config: Mapping[str, Any] | None,
) -> tuple[int, int]:
    raw: Any = explicit
    if raw is None and train_config is not None:
        raw = train_config.get("frame_hw")
    if raw is None:
        msg = (
            "Unable to determine frame_hw from flux3_train.json; "
            "pass frame_hw=(H, W) explicitly (e.g. (256, 256) for SO-101 or (360, 640) for DROID)."
        )
        raise ValueError(msg)
    return validate_frame_hw(raw)


def _resolve_sampler(
    explicit: dict[str, str | int | float] | None,
    model_config: Mapping[str, Any] | None,
) -> dict[str, str | int | float]:
    resolved: dict[str, str | int | float] = dict(DEFAULT_SAMPLER)
    if isinstance(model_config, Mapping):
        from_model = {key: model_config[key] for key in SAMPLER_KEYS if model_config.get(key) is not None}
        if from_model:
            resolved.update(validate_sampler(from_model))
    if explicit is not None:
        resolved.update(explicit)
    return resolved


__all__ = ["export_flux3_package"]
