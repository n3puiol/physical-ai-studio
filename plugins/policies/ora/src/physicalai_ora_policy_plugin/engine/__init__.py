# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Package Ora checkpoints for Physical AI Runtime.

Upstream has not released training code, so this engine exports only.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from physicalai.engine import Enablement, Engine, run_job

from physicalai_ora_policy_plugin import envs
from physicalai_ora_policy_plugin.envs import FRAMEWORK, OPENVINO, OPENVINO_PROJECT, REFERENCE, WORKER_DIR
from physicalai_ora_policy_plugin.runtime.descriptor import (
    CAMERA_SHAPES,
    CAMERAS,
    CONTEXT_TOKENS,
    FORMAT_OPENVINO,
    FORMAT_REFERENCE,
    MODALITIES,
    POLICY,
    DecodeSettings,
    IoSpec,
)

from .packaging import write_checkpoint_package

if TYPE_CHECKING:
    from collections.abc import Mapping

    from physicalai.engine import Environment, Run

OPENVINO_ENABLEMENT = Enablement(
    name="openvino",
    provides={POLICY: {"export": (FORMAT_OPENVINO,)}},
    upstream=f"{envs.UPSTREAM.repository}@{envs.UPSTREAM.revision} + bundled patches, tree {OPENVINO_PROJECT.tree}",
    env=OPENVINO,
)


class OraEngine(Engine):
    """Package released Ora checkpoints for Runtime."""

    framework: ClassVar[str] = FRAMEWORK
    env: ClassVar[Environment | None] = REFERENCE
    stock_export_formats: ClassVar[tuple[str, ...]] = (FORMAT_REFERENCE,)
    enablements: ClassVar[tuple[Enablement, ...]] = (OPENVINO_ENABLEMENT,)

    @classmethod
    def export(
        cls,
        source: Run | str | Path,
        output_path: str | Path,
        backend: str | None = FORMAT_OPENVINO,
        *,
        cameras: Mapping[str, str] | None = None,
        camera_shapes: Mapping[str, tuple[int, int]] | None = None,
        decode: DecodeSettings | Mapping[str, Any] | None = None,
        context_tokens: int = CONTEXT_TOKENS,
        lockstep: bool = True,
        interpreter: str | Path | None = None,
        project: str | Path | None = None,
        **options: Any,  # ruff: ignore[any-type]  # Rejected below; part of the Engine signature.
    ) -> Path:
        """Package a downloaded Ora checkpoint.

        Args:
            source: Folder of a released checkpoint, such as ``Amazon-FAR/Ora-BF16``.
            output_path: New Runtime package directory.
            backend: ``openvino`` (INT8 on Intel GPUs and CPU) or ``reference`` (plain PyTorch on
                NVIDIA GPUs or CPU: correct but slow).
            cameras: Ora camera name to Runtime camera name; defaults to Ora's own names.
            camera_shapes: Ora camera name to ``(height, width)``; defaults to upstream's simulation.
            decode: Token selection settings, or a mapping of those that differ from the defaults.
            context_tokens: Longest attention history an episode may build up.
            lockstep: Play five rows per prediction, for a robot or simulation that waits for the
                model. If false, run the package with ``AsyncExecution(request_threshold=0.6)``:
                any other schedule repeats some actions and skips others.
            interpreter: User-managed interpreter for the ``openvino`` conversion, instead of the
                managed environment.
            project: Patched Ora checkout used by *interpreter*.
            **options: Not used.

        Returns:
            The Runtime package directory.

        Raises:
            TypeError: If an unknown option is passed.
            ValueError: If *backend* is unknown or a setting is invalid.
        """
        if options:
            msg = f"Unknown Ora export options: {sorted(options)}."
            raise TypeError(msg)
        package_format = FORMAT_OPENVINO if backend is None else backend
        if package_format not in envs.FORMAT_ENVIRONMENTS:
            msg = f"Ora exports {sorted(envs.FORMAT_ENVIRONMENTS)}, got {backend!r}."
            raise ValueError(msg)

        def convert(checkpoint: Path, output: Path) -> dict[str, Any]:
            return run_job(
                OPENVINO,
                WORKER_DIR,
                "export",
                handler="ora_export_worker",
                kwargs={"checkpoint": str(checkpoint), "output_dir": str(output)},
                device="cpu",
                interpreter=interpreter,
                project=project,
            )

        mapping = dict(cameras) if cameras is not None else {camera: camera for camera in CAMERAS}
        return write_checkpoint_package(
            cls.checkpoint_path(source),
            Path(output_path),
            package_format=package_format,
            io=IoSpec(
                cameras={camera: mapping[camera] for camera in (*CAMERAS, *mapping) if camera in mapping},
                state=MODALITIES,
                action=MODALITIES,
            ),
            camera_shapes=camera_shapes if camera_shapes is not None else CAMERA_SHAPES,
            decode=DecodeSettings.model_validate({} if decode is None else decode),
            context_tokens=context_tokens,
            environment=envs.provenance(envs.FORMAT_ENVIRONMENTS[package_format]),
            lockstep=lockstep,
            convert=convert if package_format == FORMAT_OPENVINO else None,
        )

    @classmethod
    def policies(cls) -> list[str]:
        """Return the policy identifiers this engine provides.

        Returns:
            ``["ora"]``.
        """
        return [POLICY]


__all__ = ["OPENVINO", "OPENVINO_ENABLEMENT", "REFERENCE", "OraEngine"]
