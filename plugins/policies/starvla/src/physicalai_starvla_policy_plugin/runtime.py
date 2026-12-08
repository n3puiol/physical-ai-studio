# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Runtime-only StarVLA adapter backed by an isolated ``physicalai.isolate`` worker."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Self

from physicalai.inference.adapters.base import RuntimeAdapter
from physicalai.inference.adapters.registry import adapter_registry
from physicalai.inference.callbacks.base import Callback

from . import environments
from .package import IoSpec, flatten_actions, load_descriptor, package_environment, to_observation

if TYPE_CHECKING:
    import os
    from importlib.resources.abc import Traversable  # nosemgrep  # Python 3.10+ only.
    from types import TracebackType

    import numpy as np
    from physicalai.isolate import Worker

_OFFLINE_ENV: dict[str, str] = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}


@adapter_registry.register("starvla", extensions=(".starvla",))
class StarVLARuntimeAdapter(RuntimeAdapter):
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
        super().__init__(device=device, **kwargs)
        self._interpreter = interpreter
        self._seed = seed
        self._offline = offline
        self._calls = 0
        self._worker: Worker | None = None
        self._io: IoSpec | None = None

    def default_device(self) -> str:  # ruff: ignore[no-self-use]
        """Use CUDA, as required by the upstream inference implementation.

        Returns:
            CUDA device name.
        """
        return "cuda"

    def load(self, model_path: Path | str) -> None:
        """Validate the package, start an isolated worker, and load the checkpoint atomically."""
        resolved = Path(model_path).expanduser().resolve(strict=True)
        descriptor = load_descriptor(resolved)
        io = IoSpec.from_dict(descriptor["io"])
        spec = package_environment(descriptor)
        raw_accel = (self.device or "auto").split(":", 1)[0].strip().lower()
        accelerator = "auto" if raw_accel == "gpu" else raw_accel
        worker = spec.env.worker(
            self.entrypoint,
            handler=self.handler,
            accelerator=accelerator,
            interpreter=self._interpreter,
            extra_env=_OFFLINE_ENV,
            offline=self._offline,
        )
        try:
            info = worker.call(
                "load",
                artifact=str(resolved),
                descriptor=descriptor,
                device=self.device,
            )
        except BaseException:
            worker.close(force=True)
            raise
        previous = self._worker
        self._worker = worker
        self._io = io
        self.model = info
        self._calls = 0
        if previous is not None:
            previous.close()

    def predict(self, inputs: dict[str, Any]) -> dict[str, np.ndarray]:
        """Run one isolated prediction and return unnormalized actions shaped ``(1, horizon, action_dim)``.

        Returns:
            Dictionary with ``"action"`` array.

        Raises:
            RuntimeError: If the model has not been loaded or its worker is closed.
        """
        if self._worker is None or self._worker.closed or self._io is None:
            msg = "Load a StarVLA package before predicting."
            raise RuntimeError(msg)
        kwargs = to_observation(inputs, self._io)
        if self._seed is not None:
            kwargs["seed"] = self._seed + self._calls
        result = self._worker.call("predict", **kwargs)
        action = flatten_actions(result["actions"], self._io)
        self._calls += 1
        return {"action": action}

    def reset(self) -> None:
        """Reset episode state on the worker and restart the deterministic seed counter."""
        self._calls = 0
        if self._worker is not None and not self._worker.closed:
            self._worker.call("reset")

    def close(self) -> None:
        """Stop the isolated worker and release adapter state."""
        worker = self._worker
        self._worker = None
        self._io = None
        self.model = None
        if worker is not None:
            worker.close()

    def __enter__(self) -> Self:
        """Return this adapter for ``with``-block cleanup."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the isolated worker when leaving a ``with`` block."""
        del exc_type, exc_value, traceback
        self.close()

    @property
    def input_names(self) -> list[str]:
        """Pass Runtime's structured observation through unchanged."""
        return []

    @property
    def output_names(self) -> list[str]:
        """Expose the Runtime action chunk."""
        return ["action"]


class StarVLAResetCallback(Callback):
    """No-op compatibility callback for pre-#507 StarVLA manifests."""

    # InferenceModel.reset() calls adapter.reset() directly since physicalai#507; keep as no-op to avoid double-reset.


__all__ = ["StarVLAResetCallback", "StarVLARuntimeAdapter", "flatten_actions", "to_observation"]
