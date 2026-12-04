# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Runtime-only StarVLA adapter backed by an isolated ``physicalai.isolate`` worker."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from physicalai.inference.adapters.isolated import RUNTIME_WORKER_KIT, IsolatedRuntimeAdapter, LoadPlan
from physicalai.inference.adapters.registry import adapter_registry
from physicalai.inference.callbacks.base import Callback

from . import environments
from .package import IoSpec, flatten_actions, load_descriptor, package_environment, to_observation

if TYPE_CHECKING:
    import os
    from importlib.resources.abc import Traversable  # nosemgrep  # Python 3.10+ only.
    from pathlib import Path

    from physicalai.inference.model import InferenceModel

    from .openvino_runtime import StarVLAOpenVINOAdapter

_OFFLINE_ENV: dict[str, str] = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}


@adapter_registry.register("starvla", extensions=(".starvla",))
class StarVLARuntimeAdapter(IsolatedRuntimeAdapter):
    """Run packaged StarVLA checkpoints in their framework's isolated CUDA environment."""

    entrypoint: ClassVar[str | os.PathLike[str] | Traversable] = environments.WORKER_DIR
    handler: ClassVar[str | None] = "starvla_infer_worker:InferenceHandler"
    support_paths: ClassVar[tuple[str | os.PathLike[str] | Traversable, ...]] = (RUNTIME_WORKER_KIT,)
    strict_unit_float: ClassVar[bool] = True
    strict_finite: ClassVar[bool] = True

    def default_device(self) -> str:  # ruff: ignore[no-self-use]
        """Use CUDA, as required by the upstream inference implementation.

        Returns:
            CUDA device name.
        """
        return "cuda"

    def prepare_load(self, artifact: Path) -> LoadPlan:
        """Validate descriptor, resolve locked environment, and build worker load kwargs in one pass.

        Returns:
            Single-pass :class:`LoadPlan` for *artifact*.
        """
        resolved = artifact.expanduser().resolve(strict=True)
        descriptor = load_descriptor(resolved)
        io = IoSpec.from_dict(descriptor["io"])
        spec = package_environment(descriptor)
        return LoadPlan(
            env=spec.env,
            load_kwargs={"artifact": str(resolved), "descriptor": descriptor, "device": self.device},
            worker_env=_OFFLINE_ENV,
            descriptor=descriptor,
            io=io,
        )


class StarVLAResetCallback(Callback):
    """Forward Runtime episode resets to a StarVLA adapter (native worker or OpenVINO)."""

    def __init__(self) -> None:
        """Create an unbound callback."""
        self._adapter: StarVLARuntimeAdapter | StarVLAOpenVINOAdapter | None = None

    def on_load(self, model: InferenceModel) -> None:
        """Bind only to this plugin's adapters.

        Raises:
            TypeError: If Runtime loaded a different adapter.
        """
        from .openvino_runtime import (  # ruff: ignore[import-outside-top-level]  # openvino_runtime is optional.
            StarVLAOpenVINOAdapter,
        )

        if not isinstance(model.adapter, (StarVLARuntimeAdapter, StarVLAOpenVINOAdapter)):
            msg = "StarVLA reset callback requires a StarVLA Runtime adapter."
            raise TypeError(msg)
        self._adapter = model.adapter

    def on_reset(self) -> None:
        """Restart the adapter's episode state."""
        if self._adapter is not None:
            self._adapter.reset()


__all__ = ["StarVLAResetCallback", "StarVLARuntimeAdapter", "flatten_actions", "to_observation"]
