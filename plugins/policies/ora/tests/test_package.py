# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for Ora checkpoint validation, packages, and the engine."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from physicalai.engine import Engine, TrainingEngine
from physicalai.inference.manifest import Manifest

from physicalai_ora_policy_plugin import envs
from physicalai_ora_policy_plugin.engine import OraEngine
from physicalai_ora_policy_plugin.runtime import descriptor as descriptor_mod
from physicalai_ora_policy_plugin.runtime.descriptor import CAMERAS, DecodeSettings

if TYPE_CHECKING:
    from collections.abc import Callable

_EMPTY_CONFIG = {"path": "ora_config.json", "sha256": hashlib.sha256(b"{}").hexdigest()}


def test_engine_reports_what_it_provides() -> None:
    assert Engine.get("ora") is OraEngine
    assert not issubclass(OraEngine, TrainingEngine)
    assert OraEngine.policies() == ["ora"]
    capabilities = OraEngine.capabilities("ora")
    assert capabilities.export_formats == ("openvino", "reference")
    assert capabilities.training_accelerators == ()
    assert OraEngine.environment() is envs.REFERENCE
    assert OraEngine.environment("openvino") is envs.OPENVINO


def test_package_contents(make_checkpoint: Callable[..., Path], tmp_path: Path) -> None:
    checkpoint = make_checkpoint()
    (checkpoint / "modeling_evil.py").write_text("raise SystemExit", encoding="utf-8")
    (checkpoint / "training_args.bin").write_bytes(b"pickle")
    cameras = dict(zip(CAMERAS, ("overview", "left", "right"), strict=True))
    package = OraEngine.export(checkpoint, tmp_path / "package", "reference", cameras=cameras, lockstep=False)

    artifact = package / descriptor_mod.ARTIFACT_NAME
    copied = {path.name for path in (artifact / "model").iterdir()}
    assert {"model.safetensors", "action_tokenizer.pt", "ora_config.json"} <= copied
    assert not {"modeling_evil.py", "training_args.bin"} & copied
    descriptor = descriptor_mod.load_descriptor(artifact)
    assert (descriptor["format"], descriptor["precision"]) == ("reference", "bf16")
    assert descriptor["camera_shapes"] == {camera: [450, 600] for camera in CAMERAS}
    assert set(descriptor["files"]) == copied
    assert DecodeSettings.from_dict(descriptor["decode"]) == DecodeSettings()
    assert envs.match_package_environment(descriptor["environment"], "reference") == envs.REFERENCE
    assert str(tmp_path) not in json.dumps(descriptor)

    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))["model"]
    assert manifest["artifacts"] == {"ora": "ora.ora"}
    assert not manifest.get("postprocessors")
    assert "images.overview" in json.dumps(manifest["input_features"])
    assert Manifest.load(package / "manifest.json").policy.name == "ora"


def test_openvino_package_replaces_the_weights(
    make_checkpoint: Callable[..., Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    def run_job(env: object, _entrypoint: object, method: str, /, **options: Any) -> dict[str, Any]:  # ruff: ignore[any-type]
        calls.append({"env": env, "method": method, **options})
        (Path(options["kwargs"]["output_dir"]) / "openvino_language_model.bin").write_bytes(b"converted")
        return {"precision": "int8"}

    monkeypatch.setattr("physicalai_ora_policy_plugin.engine.run_job", run_job)
    checkpoint = make_checkpoint()
    package = OraEngine.export(checkpoint, tmp_path / "package", interpreter="python", project="ora")

    (call,) = calls
    assert (call["env"], call["method"], call["handler"]) == (envs.OPENVINO, "export", "ora_export_worker")
    assert (call["interpreter"], call["project"]) == ("python", "ora")
    artifact = package / descriptor_mod.ARTIFACT_NAME
    files = {path.name for path in (artifact / "model").iterdir()}
    assert "model.safetensors" not in files
    assert {"openvino_language_model.bin", "action_tokenizer.pt", "config.json"} <= files
    descriptor = descriptor_mod.load_descriptor(artifact)
    assert (descriptor["format"], set(descriptor["files"])) == ("openvino", files)
    weights = hashlib.sha256((checkpoint / "model.safetensors").read_bytes()).hexdigest()
    assert descriptor["conversion"] == {"precision": "int8", "source_sha256": weights}
    assert envs.match_package_environment(descriptor["environment"], "openvino") == envs.OPENVINO
    assert str(tmp_path) not in json.dumps(descriptor)


def test_failed_conversion_leaves_no_package(
    make_checkpoint: Callable[..., Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def run_job(*_args: object, **_options: object) -> None:
        msg = "conversion failed"
        raise RuntimeError(msg)

    monkeypatch.setattr("physicalai_ora_policy_plugin.engine.run_job", run_job)
    with pytest.raises(RuntimeError, match="conversion failed"):
        OraEngine.export(make_checkpoint(), tmp_path / "package", "openvino")
    assert not (tmp_path / "package").exists()


def test_packages_play_five_rows_by_default(make_checkpoint: Callable[..., Path], tmp_path: Path) -> None:
    package = OraEngine.export(make_checkpoint(), tmp_path / "package", "reference", decode={"action_top_k": 5})
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))["model"]
    assert manifest["postprocessors"] == [{"type": "action_chunk_trimmer", "n_action_steps": 5}]
    descriptor = descriptor_mod.load_descriptor(package / descriptor_mod.ARTIFACT_NAME)
    assert descriptor["decode"] == DecodeSettings(action_top_k=5).to_dict()


@pytest.mark.parametrize(
    ("config", "action", "match"),
    [
        ({"architectures": ["Other"]}, None, "Expected a Qwen3_5"),
        ({"ora_precision": None}, None, "ora_precision"),
        ({"ora_precision": "fp8"}, None, "got 'fp8'"),
        ({"ora_norm_stats": {"path": "norm_stats.json", "sha256": "0"}}, None, "norm_stats.json does not match"),
        ({"ora_norm_stats": {"path": "norm_stats.json"}}, None, "norm_stats.json does not match"),
        ({"ora_norm_stats": {}}, None, "norm_stats.json does not match"),
        # A correct digest, but of another file.
        ({"ora_norm_stats": _EMPTY_CONFIG}, None, "norm_stats.json does not match"),
        ({}, {"trained_action_start_offset_steps": 0}, "action contract"),
        ({}, {"action_tokenizer_checkpoint": None}, "does not match the digest"),
    ],
)
def test_unsupported_checkpoints_are_rejected(
    make_checkpoint: Callable[..., Path],
    tmp_path: Path,
    config: dict[str, Any],
    action: dict[str, Any] | None,
    match: str,
) -> None:
    checkpoint = make_checkpoint(action=action, **config)
    with pytest.raises(ValueError, match=match):
        OraEngine.export(checkpoint, tmp_path / "package")
    assert not (tmp_path / "package").exists()


def test_altered_missing_and_linked_files_are_rejected(make_checkpoint: Callable[..., Path], tmp_path: Path) -> None:
    altered = make_checkpoint("altered")
    (altered / "action_tokenizer.pt").write_bytes(b"other")
    with pytest.raises(ValueError, match="does not match the digest"):
        OraEngine.export(altered, tmp_path / "package")

    linked = make_checkpoint("linked")
    (linked / "model.safetensors").rename(tmp_path / "elsewhere")
    with pytest.raises(FileNotFoundError, match=r"model\.safetensors"):
        OraEngine.export(linked, tmp_path / "package")
    (linked / "model.safetensors").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(ValueError, match="symbolic links"):
        OraEngine.export(linked, tmp_path / "package")


def test_existing_outputs_are_not_overwritten(make_checkpoint: Callable[..., Path], tmp_path: Path) -> None:
    kept = tmp_path / "package" / "kept"
    kept.parent.mkdir()
    kept.touch()
    with pytest.raises(FileExistsError):
        OraEngine.export(make_checkpoint(), tmp_path / "package", "reference")
    assert kept.exists()


@pytest.mark.parametrize(
    ("options", "error", "match"),
    [
        ({"backend": "onnx"}, ValueError, "Ora exports"),
        ({"backend": ""}, ValueError, "Ora exports"),
        ({"decode": {"action_top_k": 0}}, ValueError, "action_top_k"),
        ({"decode": {"top_k": 5}}, ValueError, "top_k"),
        ({"precision": "int4"}, TypeError, "precision"),
        ({"cameras": {"base_0_rgb": "overview"}}, ValueError, "one Runtime camera"),
        ({"cameras": dict.fromkeys(CAMERAS, "overview")}, ValueError, "one Runtime camera"),
        (
            {"cameras": dict(zip((*CAMERAS, "extra"), ("a", "b", "c", "d"), strict=True))},
            ValueError,
            "one Runtime camera",
        ),
        ({"camera_shapes": {"base_0_rgb": (480, 640)}}, ValueError, "image sizes"),
        ({"context_tokens": 0}, ValueError, "context_tokens"),
    ],
)
def test_invalid_export_options(
    make_checkpoint: Callable[..., Path],
    tmp_path: Path,
    options: dict[str, Any],
    error: type[Exception],
    match: str,
) -> None:
    with pytest.raises(error, match=match):
        OraEngine.export(make_checkpoint(), tmp_path / "package", **options)


@pytest.mark.parametrize(
    "setting",
    [
        {"action_temperature": 1.5},
        {"text_temperature": -1},
        {"text_temperature": float("nan")},
        {"action_top_k": 0},
        {"max_text_turns": True},
        {"jpeg_quality": 101},
        {"prevent_repeats": "no"},
    ],
)
def test_invalid_decode_settings(setting: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=next(iter(setting))):
        DecodeSettings(**setting)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"format_version": 2}, "Unsupported"),
        ({"policy": "other"}, "Unsupported"),
        ({"format": "pickle"}, "Unknown Ora package format"),
        ({"model_dir": "../outside"}, "escapes"),
        ({"environment": None}, "worker environment"),
        ({"decode": {}}, "decode settings"),
        ({"camera_shapes": {}}, "image sizes"),
        ({"context_tokens": None}, "context_tokens"),
    ],
)
def test_invalid_descriptors_are_rejected(
    make_checkpoint: Callable[..., Path],
    tmp_path: Path,
    change: dict[str, Any],
    match: str,
) -> None:
    artifact = OraEngine.export(make_checkpoint(), tmp_path / "package", "reference") / descriptor_mod.ARTIFACT_NAME
    path = artifact / descriptor_mod.DESCRIPTOR_NAME
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), **change}), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        descriptor_mod.load_descriptor(artifact)
