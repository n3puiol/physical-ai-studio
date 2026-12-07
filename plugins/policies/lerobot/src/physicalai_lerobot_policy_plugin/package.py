# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Package native LeRobot checkpoints in the Runtime policy-package format."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

from physicalai.engine import copy_files, runtime_package
from physicalai.inference.utils import contained_path

from .policy_support import require_supported_policy, validate_processor_configs

if TYPE_CHECKING:
    from physicalai.engine import Run

_POLICY_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_RESET_CALLBACK = "physicalai_lerobot_policy_plugin.runtime.LeRobotResetCallback"


def package_lerobot_checkpoint(source: Run | str | Path, output_dir: Path) -> Path:
    """Copy a native LeRobot model directory into a Runtime package.

    The native checkpoint remains under ``<policy>.lerobot/pretrained_model``.
    Runtime v0.3 locates the ``.lerobot`` directory through its adapter suffix
    lookup; the manifest also declares that artifact for backend detection.

    Args:
        source: Native ``pretrained_model`` directory, a containing checkpoint
            directory, a run output directory, or a LeRobot Engine ``Run``.
        output_dir: New directory where the package will be created.

    Returns:
        The completed Runtime package directory.
    """
    native_dir = _native_model_directory(source)
    policy_name = require_supported_policy(_policy_name(native_dir))
    # Runtime loads these processors; fail here rather than when the package is loaded.
    validate_processor_configs(native_dir)
    with runtime_package(
        output_dir,
        policy=policy_name,
        backend="lerobot",
        artifact=f"{policy_name}.lerobot",
        created_by="physicalai-lerobot-policy-plugin",
        callbacks=(_RESET_CALLBACK,),
        sources=(native_dir,),
    ) as artifact_dir:
        copy_files(native_dir, artifact_dir / "pretrained_model")
    return Path(output_dir).expanduser().resolve()


def _native_model_directory(source: Run | str | Path) -> Path:
    """Resolve a Run, checkpoint, or run directory to its native model folder.

    Args:
        source: LeRobot Run, checkpoint folder, or model directory.

    Returns:
        Resolved ``pretrained_model`` directory.

    Raises:
        FileNotFoundError: If no native model config is present.
        ValueError: If *source* is invalid or a candidate model folder escapes the source directory.
    """
    from .engine import LeRobotEngine  # ruff: ignore[import-outside-top-level]  # Avoid import cycle with engine.py.

    root = LeRobotEngine.checkpoint_path(source)
    if root.is_file():
        if root.name not in {"config.json", "train_config.json"}:
            msg = f"Expected a LeRobot model directory, got file {root.name!r}."
            raise ValueError(msg)
        root = root.parent
    if not root.is_dir():
        msg = f"LeRobot checkpoint is not a directory: {root}"
        raise ValueError(msg)

    if (root / "config.json").is_file():
        return root
    for rel in ("pretrained_model", "checkpoints/last/pretrained_model"):
        candidate = root / rel
        if candidate.exists() or candidate.is_symlink():
            resolved = contained_path(root, rel, kind="dir", allow_symlinks=True)
            if (resolved / "config.json").is_file():
                return resolved

    msg = f"No native LeRobot config.json found under {root}."
    raise FileNotFoundError(msg)


def _policy_name(native_dir: Path) -> str:
    """Read and validate LeRobot's native policy type from its JSON config.

    Args:
        native_dir: Resolved LeRobot model directory.

    Returns:
        Safe policy type used for the Runtime artifact directory.

    Raises:
        ValueError: If the saved config contains an invalid policy type.
    """
    train_config_path = native_dir / "train_config.json"
    if train_config_path.is_file():
        train_config = _read_json_object(train_config_path)
        if "policy" in train_config:
            policy = train_config["policy"]
            if policy is not None and not isinstance(policy, dict):
                msg = "LeRobot train_config.json field 'policy' must be an object or null."
                raise ValueError(msg)
            if isinstance(policy, dict) and "type" in policy:
                return _validate_policy_name(policy["type"])

    model_config = _read_json_object(native_dir / "config.json")
    if "type" not in model_config:
        msg = "LeRobot config.json is missing its 'type' field."
        raise ValueError(msg)
    return _validate_policy_name(model_config["type"])


def _read_json_object(path: Path) -> dict[str, object]:
    """Read a JSON object from a native LeRobot config file.

    Args:
        path: LeRobot JSON file.

    Returns:
        Parsed JSON object.

    Raises:
        TypeError: If the top-level JSON value is not an object.
    """
    with path.open(encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        msg = f"Expected a JSON object in {path.name}."
        raise TypeError(msg)
    return value


def _validate_policy_name(value: object) -> str:
    """Validate a LeRobot policy type before using it as a directory name.

    Args:
        value: Untrusted config value for the policy type.

    Returns:
        Safe policy name.

    Raises:
        ValueError: If the value does not match the allowed name pattern.
    """
    if not isinstance(value, str) or _POLICY_NAME_RE.fullmatch(value) is None:
        msg = f"LeRobot policy type must match [a-zA-Z0-9_-]{{1,64}}, got {value!r}."
        raise ValueError(msg)
    return value
