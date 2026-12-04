# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Write and read Physical AI Runtime packages for GR00T checkpoints.

Layout::

    <package>/
      manifest.json                 Runtime manifest (backend ``gr00t``)
      gr00t_n1d7.gr00t/
        package.json                format, embodiment, I/O mapping, provenance
        model/                      native checkpoint (format ``native``)
        openvino/                   Robotics AI Suite single IR (format ``openvino``)

Packages contain model data and provenance only. Executable code stays in the
installed plugin and its pinned worker environments.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from physicalai.inference.utils import ModalityIoSpec as IoSpec
from physicalai.inference.utils import contained_path

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

POLICY = "gr00t_n1d7"
BACKEND = "gr00t"
ARTIFACT_SUFFIX = ".gr00t"
ARTIFACT_NAME = f"{POLICY}{ARTIFACT_SUFFIX}"
DESCRIPTOR_NAME = "package.json"
RUN_INFO_NAME = "physicalai_run.json"
FORMAT_NATIVE = "native"
FORMAT_OPENVINO = "openvino"
_FORMAT_VERSION = 1
_RESET_CALLBACK = "physicalai_gr00t_policy_plugin.runtime.Gr00tResetCallback"
_NATIVE_FILES = (
    "config.json",
    "model.safetensors.index.json",
    "model-*.safetensors",
    "model.safetensors",
    "processor_config.json",
    "statistics.json",
    "embodiment_id.json",
    "processor/*.json",
    "experiment_cfg/*.json",
    "experiment_cfg/*.yaml",
    RUN_INFO_NAME,
)
_PROCESSOR_FILES = ("processor_config.json", "statistics.json", "embodiment_id.json")


@dataclass(frozen=True)
class BinaryGripper:
    """Send the robot a binary gripper command instead of the model's gripper prediction.

    Runtime applies it to every predicted action: a prediction above *threshold* becomes
    *open_command*, one below it *close_command*. Use it when the model predicts the gripper in a
    different convention than the robot or simulator takes, such as GR00T's released LIBERO
    checkpoints (see :data:`LIBERO_GRIPPER`).

    Attributes:
        threshold: Boundary between closed and open predictions.
        open_command: Command sent for an open prediction.
        close_command: Command sent for a closed prediction.
        key: GR00T action key of the gripper.
    """

    threshold: float
    open_command: float
    close_command: float
    key: str = "gripper"


LIBERO_GRIPPER = BinaryGripper(threshold=0.5, open_command=-1.0, close_command=1.0)
"""GR00T's released LIBERO checkpoints in LIBERO's simulator, as NVIDIA's own evaluation runs them.

The checkpoints learned the gripper from RLDS-converted data, in [0, 1] with 1 = open; LIBERO
takes -1 = open and +1 = close.
"""


def read_run_info(checkpoint: Path) -> dict[str, Any]:
    """Read the plugin's training record next to a native checkpoint.

    Returns:
        The training record, or an empty mapping for checkpoints trained elsewhere.
    """
    from physicalai.engine import read_run  # ruff: ignore[import-outside-top-level]  # Keep package.py Runtime-safe.

    return read_run(checkpoint, filename=RUN_INFO_NAME)


def write_native_package(
    checkpoint: Path,
    output: Path,
    *,
    io: IoSpec,
    run_info: Mapping[str, Any],
    environment: Mapping[str, Any],
    n_action_steps: int | None = None,
    gripper: BinaryGripper | None = None,
) -> Path:
    """Package a native checkpoint for the plugin's PyTorch Runtime path.

    Args:
        checkpoint: Native GR00T checkpoint.
        output: New package directory.
        io: Runtime I/O mapping.
        run_info: Training record of the checkpoint.
        environment: Provenance of the environment that runs the package.
        n_action_steps: Run only the first *n* actions of each predicted chunk.
        gripper: Binary gripper command to send in place of the gripper prediction.

    Returns:
        The completed package directory.
    """

    def populate(artifact: Path) -> dict[str, Any]:
        from physicalai.engine import (  # ruff: ignore[import-outside-top-level]  # Training/packaging only.
            copy_files,
        )

        model_dir = artifact / "model"
        copy_files(checkpoint, model_dir, _NATIVE_FILES)
        if not (model_dir / "config.json").is_file():
            msg = f"No GR00T config.json found in checkpoint {checkpoint}."
            raise FileNotFoundError(msg)
        return {"format": FORMAT_NATIVE, "model_dir": "model", "environment": dict(environment)}

    return _write_package(
        output,
        io=io,
        run_info=run_info,
        populate=populate,
        postprocessors=_postprocessors(io, n_action_steps, gripper),
        sources=(checkpoint,),
    )


def write_openvino_package(
    export: Callable[[Path], dict[str, Any]],
    output: Path,
    *,
    checkpoint: Path,
    io: IoSpec,
    run_info: Mapping[str, Any],
    environment: Mapping[str, Any],
    n_action_steps: int | None = None,
    gripper: BinaryGripper | None = None,
) -> Path:
    """Package an OpenVINO export produced by *export* into ``openvino/``.

    Args:
        export: Callable that writes the Robotics AI Suite single IR into the
            directory it receives and returns the exporter's record.
        output: New package directory.
        checkpoint: Native checkpoint that was exported.
        io: Runtime I/O mapping.
        run_info: Training record of the checkpoint.
        environment: Provenance of the patched environment that exported and runs the package.
        n_action_steps: Run only the first *n* actions of each predicted chunk.
        gripper: Binary gripper command to send in place of the gripper prediction.

    Returns:
        The completed package directory.
    """
    # Check the options before the export runs: it takes minutes.
    postprocessors = _postprocessors(io, n_action_steps, gripper)

    def populate(artifact: Path) -> dict[str, Any]:
        ov_dir = artifact / "openvino"
        result = export(ov_dir)
        _complete_ov_config(checkpoint, ov_dir / "config")
        xml = sorted(path.name for path in ov_dir.glob("*.xml"))
        return {
            "format": FORMAT_OPENVINO,
            "model_dir": "openvino",
            "environment": dict(environment),
            "export": {
                "ir": xml,
                "precision": result.get("precision"),
                "verification": result.get("verification"),
                "llm_lang_tokens": result.get("llm_lang_tokens"),
            },
        }

    return _write_package(
        output,
        io=io,
        run_info=run_info,
        populate=populate,
        postprocessors=postprocessors,
        sources=(checkpoint,),
    )


def load_descriptor(artifact: Path) -> dict[str, Any]:
    """Read and validate ``package.json`` from a Runtime artifact directory.

    Returns:
        The package descriptor.

    Raises:
        FileNotFoundError: If the descriptor is missing.
        ValueError: If the descriptor is invalid.
    """
    path = artifact / DESCRIPTOR_NAME
    if not path.is_file():
        msg = f"GR00T package descriptor not found: {path}"
        raise FileNotFoundError(msg)
    descriptor = json.loads(path.read_text(encoding="utf-8"))
    if descriptor.get("format_version") != _FORMAT_VERSION or descriptor.get("policy") != POLICY:
        msg = f"Unsupported GR00T package descriptor in {path}."
        raise ValueError(msg)
    if descriptor.get("format") not in {FORMAT_NATIVE, FORMAT_OPENVINO}:
        msg = f"Unknown GR00T package format {descriptor.get('format')!r}."
        raise ValueError(msg)
    try:
        contained_path(artifact, descriptor.get("model_dir", ""), kind="dir")
    except ValueError as exc:
        msg = "GR00T package model directory is missing or escapes the artifact."
        raise ValueError(msg) from exc
    environment = descriptor.get("environment")
    if not isinstance(environment, dict) or not isinstance(environment.get("name"), str):
        msg = "GR00T package descriptor does not record its worker environment."
        raise ValueError(msg)  # ruff: ignore[type-check-without-type-error]  # Invalid package content, not a caller type error.
    return descriptor


def _write_package(
    output: Path,
    *,
    io: IoSpec,
    run_info: Mapping[str, Any],
    populate: Callable[[Path], dict[str, Any]],
    postprocessors: list[dict[str, Any]],
    sources: Iterable[Path] = (),
) -> Path:
    from physicalai.engine import (  # ruff: ignore[import-outside-top-level]  # Training/packaging only.
        runtime_package,
    )

    destination = Path(output).expanduser()
    with runtime_package(
        destination,
        policy=POLICY,
        backend=BACKEND,
        artifact=ARTIFACT_NAME,
        created_by="physicalai-gr00t-policy-plugin",
        callbacks=(_RESET_CALLBACK,),
        postprocessors=postprocessors,
        sources=sources,
    ) as artifact:
        details = populate(artifact)
        descriptor = {
            "format_version": _FORMAT_VERSION,
            "policy": POLICY,
            "embodiment_tag": run_info.get("embodiment_tag"),
            "io": io.to_dict(),
            "backbone_source": run_info.get("backbone_source"),
            "backbone_override": bool(run_info.get("backbone_override")),
            "training": dict(run_info),
            **details,
        }
        (artifact / DESCRIPTOR_NAME).write_text(json.dumps(descriptor, indent=2) + "\n", encoding="utf-8")
    return destination


def _postprocessors(io: IoSpec, n_action_steps: int | None, gripper: BinaryGripper | None) -> list[dict[str, Any]]:
    """Describe the Runtime postprocessors for the export options, in manifest form.

    Returns:
        ``type`` component descriptions, applied in order.

    Raises:
        ValueError: If *n_action_steps* is not positive, or *gripper* names an action key that is
            not one column of the I/O mapping.
    """
    specs: list[dict[str, Any]] = []
    if gripper is not None:
        bounds = io.action.get(gripper.key)
        if bounds is None or bounds[1] - bounds[0] != 1:
            msg = f"Gripper key {gripper.key!r} is not a single action column of {sorted(io.action)}."
            raise ValueError(msg)
        specs.append({
            "type": "binary_gripper",
            "index": bounds[0],
            "threshold": gripper.threshold,
            "open_command": gripper.open_command,
            "close_command": gripper.close_command,
        })
    if n_action_steps is not None:
        if n_action_steps < 1:
            msg = f"n_action_steps must be positive, got {n_action_steps}."
            raise ValueError(msg)
        # Runtime's own trimmer, declared like the library's ACT, SmolVLA and Pi0.5 exports.
        specs.append({"type": "action_chunk_trimmer", "n_action_steps": n_action_steps})
    return specs


def _complete_ov_config(checkpoint: Path, config_dir: Path) -> None:
    """Add processor files that the Suite exporter only copies from the checkpoint root.

    Fine-tuned checkpoints keep them under ``processor/``; the single-IR loader
    needs them next to ``config.json``.
    """
    config_dir.mkdir(parents=True, exist_ok=True)
    for name in _PROCESSOR_FILES:
        target = config_dir / name
        if target.is_file():
            continue
        for candidate in (checkpoint / name, checkpoint / "processor" / name):
            if candidate.is_file():
                shutil.copy2(candidate, target)
                break
