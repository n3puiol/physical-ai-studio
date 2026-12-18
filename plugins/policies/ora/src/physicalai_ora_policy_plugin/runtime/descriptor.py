# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Ora package descriptor: constants and validation.

Depends only on Runtime inference utilities, with no ``physicalai.engine``
or ``physicalai.isolate`` dependencies.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Self

from physicalai.inference.utils import ModalityIoSpec as IoSpec
from physicalai.inference.utils import contained_path
from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from pathlib import Path

POLICY = "ora"
BACKEND = "ora"
ARTIFACT_SUFFIX = ".ora"
ARTIFACT_NAME = f"{POLICY}{ARTIFACT_SUFFIX}"
DESCRIPTOR_NAME = "package.json"
FORMAT_REFERENCE = "reference"
FORMAT_OPENVINO = "openvino"
FORMATS = (FORMAT_REFERENCE, FORMAT_OPENVINO)
FORMAT_VERSION = 1

EMBODIMENT = "xdof_bimanual_chunk_rel_eef_rot6d_measured_anchor"
CAMERAS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
MODALITIES = {"left": (0, 10), "right": (10, 20)}
CONTEXT_TOKENS = 131072
_IMAGE_SIZE_RANK = 2


def _is_positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


class DecodeSettings(BaseModel):
    """How Ora picks tokens, and how long it may write before it must act.

    Attributes:
        text_temperature: Sampling temperature for written text; 0 always picks the likeliest token.
        text_top_k: Candidates considered for text when sampling.
        action_temperature: Starting temperature for action tokens, between 0 and 1. The first
            token of a chunk is always the likeliest one.
        action_top_k: Candidates considered for action tokens when sampling.
        max_text_tokens: Longest single text turn.
        max_text_turns: Text turns after which the robot holds its pose until the next observation.
            With 1, the opening plan always uses up the first observation.
        prevent_repeats: Change a token when a whole chunk would repeat the previous one, and
            raise the action temperature until the repetition stops. Upstream's servers do this
            by default, because Ora otherwise tends to copy its last chunk and stall.
        jpeg_quality: Quality of the JPEG round trip upstream applies to every frame; ``None`` skips it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)

    text_temperature: float = Field(default=0.0, ge=0.0)
    text_top_k: int = Field(default=10, ge=1)
    action_temperature: float = Field(default=0.05, ge=0.0, le=1.0)
    action_top_k: int = Field(default=25, ge=1)
    max_text_tokens: int = Field(default=512, ge=1)
    max_text_turns: int = Field(default=4, ge=1)
    prevent_repeats: bool = True
    jpeg_quality: int | None = Field(default=85, ge=1, le=100)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping."""
        return self.model_dump()

    @classmethod
    def from_dict(cls, data: object) -> Self:
        """Build settings from package content.

        Returns:
            Validated settings.

        Raises:
            ValueError: If *data* is not a mapping of exactly the known settings.
        """
        names = set(cls.model_fields)
        if not isinstance(data, Mapping) or set(data) != names:
            msg = f"Ora decode settings must contain exactly {sorted(names)}."
            raise ValueError(msg)
        return cls.model_validate(data)


CAMERA_SHAPES = dict.fromkeys(CAMERAS, (450, 600))
"""Image sizes of upstream's ABC simulation."""


def check_camera_shapes(shapes: object) -> dict[str, tuple[int, int]]:
    """Validate image sizes for Ora's three cameras.

    Returns:
        Ora camera name to ``(height, width)``, in the model's camera order.

    Raises:
        ValueError: If a camera is missing, unknown, or has an invalid size.
    """
    if not isinstance(shapes, Mapping) or set(shapes) != set(CAMERAS):
        msg = f"Ora needs image sizes for exactly these cameras: {list(CAMERAS)}."
        raise ValueError(msg)
    checked: dict[str, tuple[int, int]] = {}
    for camera in CAMERAS:
        size = shapes[camera]
        if (
            not isinstance(size, (list, tuple))
            or len(size) != _IMAGE_SIZE_RANK
            or not all(_is_positive_int(value) for value in size)
        ):
            msg = f"Camera {camera!r} needs a (height, width) size, got {size!r}."
            raise ValueError(msg)
        checked[camera] = (size[0], size[1])
    return checked


def check_io(io: IoSpec) -> IoSpec:
    """Check that an I/O mapping has Ora's fixed cameras and 20-value state and action layout.

    Returns:
        *io*, unchanged.

    Raises:
        ValueError: If the mapping does not fit Ora.
    """
    if tuple(io.cameras) != CAMERAS or len(set(io.cameras.values())) != len(CAMERAS):
        msg = f"Ora needs one Runtime camera for each of {list(CAMERAS)}, in this order; got {io.cameras}."
        raise ValueError(msg)
    if io.state != MODALITIES or io.action != MODALITIES:
        msg = "Ora state and action must be 20 values: left arm in 0-10, right arm in 10-20."
        raise ValueError(msg)
    return io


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
        msg = f"Ora package descriptor not found: {path}"
        raise FileNotFoundError(msg)
    descriptor = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(descriptor, dict):
        msg = f"Expected a JSON object in {path}."
        raise ValueError(msg)  # ruff: ignore[type-check-without-type-error]  # Invalid package content, not a caller type error.
    if descriptor.get("format_version") != FORMAT_VERSION or descriptor.get("policy") != POLICY:
        msg = f"Unsupported Ora package descriptor in {path}."
        raise ValueError(msg)
    if descriptor.get("format") not in FORMATS:
        msg = f"Unknown Ora package format {descriptor.get('format')!r}."
        raise ValueError(msg)
    if not _is_positive_int(descriptor.get("context_tokens")):
        msg = f"Ora package needs a positive context_tokens, got {descriptor.get('context_tokens')!r}."
        raise ValueError(msg)
    check_io(IoSpec.from_dict(descriptor.get("io")))
    check_camera_shapes(descriptor.get("camera_shapes"))
    DecodeSettings.from_dict(descriptor.get("decode"))
    try:
        contained_path(artifact, descriptor.get("model_dir", ""), kind="dir")
    except ValueError as exc:
        msg = "Ora package model directory is missing or escapes the artifact."
        raise ValueError(msg) from exc
    environment = descriptor.get("environment")
    if not isinstance(environment, dict) or not isinstance(environment.get("name"), str):
        msg = "Ora package descriptor does not record its worker environment."
        raise ValueError(msg)  # ruff: ignore[type-check-without-type-error]  # Invalid package content, not a caller type error.
    return descriptor


__all__ = [
    "ARTIFACT_NAME",
    "ARTIFACT_SUFFIX",
    "BACKEND",
    "CAMERAS",
    "CAMERA_SHAPES",
    "CONTEXT_TOKENS",
    "DESCRIPTOR_NAME",
    "EMBODIMENT",
    "FORMATS",
    "FORMAT_OPENVINO",
    "FORMAT_REFERENCE",
    "FORMAT_VERSION",
    "MODALITIES",
    "POLICY",
    "DecodeSettings",
    "IoSpec",
    "check_camera_shapes",
    "check_io",
    "load_descriptor",
]
