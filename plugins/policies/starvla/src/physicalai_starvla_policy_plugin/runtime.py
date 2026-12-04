# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Runtime-only StarVLA adapter backed by an isolated ``physicalai.isolate`` worker."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from physicalai.inference.adapters.isolated import IsolatedRuntimeAdapter
from physicalai.inference.adapters.registry import adapter_registry
from physicalai.inference.callbacks.base import Callback

from . import environments
from .package import IoSpec, flatten_actions, load_descriptor, package_environment, to_observation

if TYPE_CHECKING:
    import os
    from collections.abc import Mapping
    from importlib.resources.abc import Traversable  # nosemgrep  # Python 3.10+ only.
    from pathlib import Path

    import numpy as np
    from physicalai.inference.model import InferenceModel
    from physicalai.isolate import Environment

    from .openvino_runtime import StarVLAOpenVINOAdapter

_OFFLINE_ENV: dict[str, str] = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}


@adapter_registry.register("starvla", extensions=(".starvla",))
class StarVLARuntimeAdapter(IsolatedRuntimeAdapter):
    """Run packaged StarVLA checkpoints in their framework's isolated CUDA environment."""

    entrypoint: ClassVar[str | os.PathLike[str] | Traversable] = environments.WORKER_DIR
    handler: ClassVar[str | None] = "starvla_infer_worker:InferenceHandler"

    def __init__(
        self,
        device: str = "auto",
        *,
        interpreter: str | Path | None = None,
        seed: int | None = None,
        offline: bool = False,
        **kwargs: Any,  # ruff: ignore[any-type]  # Runtime forwards backend-specific options.
    ) -> None:
        """Configure the worker; an explicit interpreter bypasses lock provisioning."""
        super().__init__(device=device, interpreter=interpreter, offline=offline, **kwargs)
        self._seed = seed
        self._calls = 0
        self._io: IoSpec | None = None
        self._pending: tuple[Path, dict[str, Any], IoSpec] | None = None

    def default_device(self) -> str:  # ruff: ignore[no-self-use]
        """Use CUDA, as required by the upstream inference implementation.

        Returns:
            CUDA device name.
        """
        return "cuda"

    def environment(self, artifact: Path) -> Environment:
        """Validate the package descriptor and pins before environment preparation.

        Returns:
            The framework's locked :class:`~physicalai.isolate.Environment`.
        """
        resolved = artifact.expanduser().resolve(strict=True)
        descriptor = load_descriptor(resolved)
        io = IoSpec.from_dict(descriptor["io"])
        spec = package_environment(descriptor)
        self._pending = (resolved, descriptor, io)
        return spec.env

    def worker_env(self, artifact: Path) -> Mapping[str, str]:  # ruff: ignore[no-self-use]
        """Keep Hugging Face and Transformers offline inside the inference worker.

        Returns:
            Offline environment overrides for the worker process.
        """
        del artifact
        return _OFFLINE_ENV

    def load_kwargs(self, artifact: Path) -> dict[str, Any]:
        """Build keyword arguments for ``InferenceHandler.load(...)``.

        Returns:
            Keyword arguments passed to the worker's ``load`` method.
        """
        resolved, descriptor, _ = self._pending_or_load(artifact)
        return {"artifact": str(resolved), "descriptor": descriptor, "device": self.device}

    def on_loaded(self, artifact: Path, info: Any) -> None:  # ruff: ignore[any-type]  # Worker load metadata dict.
        """Commit the validated I/O mapping and reset the per-call seed counter."""
        del info
        _, _, io = self._pending_or_load(artifact)
        self._io = io
        self._calls = 0
        self._pending = None

    def prepare_inputs(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Convert Runtime inputs into ``InferenceHandler.predict(...)`` kwargs.

        Returns:
            Keyword arguments containing ``video``, ``state``, ``task``, and optional ``seed``.

        Raises:
            RuntimeError: If the model has not been loaded.
        """
        if self._worker is None or self._worker.closed or self._io is None:
            msg = "Load a StarVLA package before predicting."
            raise RuntimeError(msg)
        kwargs = to_observation(inputs, self._io)
        if self._seed is not None:
            kwargs["seed"] = self._seed + self._calls
        return kwargs

    def format_outputs(self, result: Any) -> dict[str, np.ndarray]:  # ruff: ignore[any-type]  # Worker predict payload.
        """Flatten named action groups and advance the deterministic seed counter.

        Returns:
            ``{"action": array}`` shaped ``(1, horizon, action_dim)``.

        Raises:
            RuntimeError: If the model has not been loaded.
        """
        if self._io is None:
            msg = "Load a StarVLA package before predicting."
            raise RuntimeError(msg)
        action = flatten_actions(result["actions"], self._io)
        self._calls += 1
        return {"action": action}

    def reset(self) -> None:
        """Reset the deterministic prediction sequence between episodes."""
        self._calls = 0
        super().reset()

    def close(self) -> None:
        """Stop the isolated worker and release adapter state."""
        self._io = None
        self._pending = None
        super().close()

    def _pending_or_load(self, artifact: Path) -> tuple[Path, dict[str, Any], IoSpec]:
        resolved = artifact.expanduser().resolve(strict=True)
        if self._pending is not None and self._pending[0] == resolved:
            return self._pending
        descriptor = load_descriptor(resolved)
        return resolved, descriptor, IoSpec.from_dict(descriptor["io"])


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
