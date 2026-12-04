# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Runtime adapter for GR00T packages, backed by an isolated worker process.

GR00T cannot be imported in the Runtime process because its pinned
dependencies conflict with Runtime's. The adapter subclasses
:class:`~physicalai.inference.adapters.isolated.IsolatedRuntimeAdapter`,
converts Runtime observations into GR00T modality arrays, sends them over
``physicalai.isolate``'s pickle-free ``PAI1`` channel to a worker in the
package's pinned environment, and flattens the returned action chunk.
"""

from __future__ import annotations

import hashlib
import logging
import os
from importlib import resources  # nosemgrep  # Python 3.10+ only.
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from physicalai.inference.adapters.isolated import IsolatedRuntimeAdapter, ResetCallback
from physicalai.inference.adapters.registry import adapter_registry
from physicalai.inference.utils.observation import extract_images, extract_task, to_hwc_uint8

from . import environments
from .package import ARTIFACT_SUFFIX, BACKEND, FORMAT_OPENVINO, IoSpec, load_descriptor

if TYPE_CHECKING:
    from collections.abc import Mapping
    from importlib.resources.abc import Traversable  # nosemgrep  # Python 3.10+ only.

    from physicalai.isolate import Environment

logger = logging.getLogger(__name__)

_CACHE_ENV = "PHYSICALAI_GR00T_CACHE"


@adapter_registry.register(BACKEND, extensions=(ARTIFACT_SUFFIX,))
class Gr00tRuntimeAdapter(IsolatedRuntimeAdapter):
    """Run native or OpenVINO GR00T packages through a pinned worker process."""

    entrypoint: ClassVar[str | os.PathLike[str] | Traversable] = resources.files(__package__) / "_worker"
    handler: ClassVar[str | None] = "gr00t_infer_worker:InferenceServer"

    def __init__(
        self,
        device: str = "auto",
        *,
        interpreter: str | Path | None = None,
        project: str | Path | None = None,
        seed: int | None = None,
        static_shape: bool = False,
        cache_dir: str | Path | None = None,
        offline: bool = False,
        **kwargs: Any,  # ruff: ignore[any-type]  # Runtime forwards backend-specific options.
    ) -> None:
        """Configure the adapter.

        Args:
            device: ``auto``, a PyTorch device for native packages, or an
                OpenVINO device for OpenVINO packages.
            interpreter: User-managed worker interpreter instead of a managed environment.
            project: Isaac-GR00T checkout used by *interpreter*.
            seed: Draw flow-matching noise from a seeded CPU generator. Calls use
                ``seed + n`` for the n-th prediction since the last reset, so two
                adapters with the same seed see identical noise.
            static_shape: Compile OpenVINO models with static input shapes.
            cache_dir: Writable directory for OpenVINO's compiled-model cache.
                Defaults to a per-package directory in the GR00T cache; the
                package itself is never written.
            offline: Forward ``offline=True`` to ``Environment.prepare()``.
            **kwargs: Additional Runtime options.
        """
        super().__init__(device=device, interpreter=interpreter, offline=offline, **kwargs)
        self._project = project
        self._seed = seed
        self._static_shape = static_shape
        self._cache_dir = cache_dir
        self._calls = 0
        self._io: IoSpec | None = None
        self._pending: tuple[Path, dict[str, Any], IoSpec] | None = None
        self.descriptor: dict[str, Any] | None = None
        self.model_info: dict[str, Any] | None = None

    def environment(self, artifact: Path) -> Environment:
        """Resolve and validate the package's worker environment before preparation.

        Returns:
            The concrete single-profile :class:`~physicalai.isolate.Environment`
            recorded by *artifact*.
        """
        resolved = artifact.expanduser().resolve(strict=True)
        descriptor = load_descriptor(resolved)
        if descriptor.get("backbone_override"):
            logger.warning(
                "GR00T package uses development backbone source %r instead of the upstream default.",
                descriptor.get("backbone_source"),
            )
        io = IoSpec.from_dict(descriptor["io"])
        env = environments.match_package_environment(descriptor["environment"])
        self._pending = (resolved, descriptor, io)
        return env

    def worker_env(self, artifact: Path) -> Mapping[str, str] | None:
        """Pass ``PHYSICALAI_WORKER_PROJECT`` when using a user-managed interpreter.

        Returns:
            Extra worker environment variables, or ``None`` for managed environments.
        """
        del artifact
        project = environments.resolve_project(self._interpreter, self._project)
        return {environments.PROJECT_ENV: str(project)} if project is not None else None

    def load_kwargs(self, artifact: Path) -> dict[str, Any]:
        """Build keyword arguments for ``InferenceServer.load(...)``.

        Returns:
            Keyword arguments passed to the worker's ``load`` method.
        """
        resolved, descriptor, _ = self._pending_or_load(artifact)
        return {
            "format": descriptor["format"],
            "path": str(resolved / descriptor["model_dir"]),
            "embodiment_tag": descriptor["embodiment_tag"],
            "device": self.device,
            "static_shape": self._static_shape,
            "cache_dir": str(self._openvino_cache(resolved)) if descriptor["format"] == FORMAT_OPENVINO else None,
        }

    def on_loaded(self, artifact: Path, info: Any) -> None:  # ruff: ignore[any-type]  # Worker load metadata dict.
        """Validate loaded model modalities before the base adapter swaps the worker in."""
        _, descriptor, io = self._pending_or_load(artifact)
        _check_modalities(io, info)
        self._io = io
        self.descriptor = descriptor
        self.model_info = info
        self._calls = 0
        self._pending = None
        logger.info(
            "Loaded %s GR00T package on %s in %.1fs.",
            descriptor["format"],
            info.get("device"),
            info.get("load_seconds", 0.0),
        )

    def prepare_inputs(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Convert Runtime inputs into ``InferenceServer.predict(...)`` kwargs.

        Returns:
            Keyword arguments containing ``video``, ``state``, ``task``, and optional ``seed``.

        Raises:
            RuntimeError: If the model has not been loaded.
        """
        if self._worker is None or self._worker.closed or self._io is None:
            msg = "GR00T model not loaded. Call load() first."
            raise RuntimeError(msg)
        kwargs = to_gr00t_observation(inputs, self._io)
        if self._seed is not None:
            kwargs["seed"] = self._seed + self._calls
        return kwargs

    def format_outputs(self, result: Any) -> dict[str, np.ndarray]:  # ruff: ignore[any-type]  # Worker predict payload.
        """Advance the deterministic seed counter and flatten per-key actions.

        Returns:
            ``{"action": array}`` with shape ``(1, horizon, action_dim)``.

        Raises:
            RuntimeError: If the model has not been loaded.
        """
        if self._io is None:
            msg = "GR00T model not loaded. Call load() first."
            raise RuntimeError(msg)
        self._calls += 1
        return {"action": flatten_actions(result["actions"], self._io)}

    def reset(self) -> None:
        """Reset worker-side policy state and the deterministic noise sequence."""
        self._calls = 0
        super().reset()

    @property
    def is_openvino(self) -> bool:
        """Whether the loaded package runs the OpenVINO single IR."""
        return bool(self.descriptor and self.descriptor["format"] == FORMAT_OPENVINO)

    def _pending_or_load(self, artifact: Path) -> tuple[Path, dict[str, Any], IoSpec]:
        resolved = artifact.expanduser().resolve(strict=True)
        if self._pending is not None and self._pending[0] == resolved:
            return self._pending
        descriptor = load_descriptor(resolved)
        return resolved, descriptor, IoSpec.from_dict(descriptor["io"])

    def _openvino_cache(self, artifact: Path) -> Path:
        if self._cache_dir is not None:
            return Path(self._cache_dir).expanduser()
        key = hashlib.sha256(str(artifact).encode("utf-8")).hexdigest()[:16]
        configured = os.environ.get(_CACHE_ENV)
        cache_home = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")).expanduser()
        root = Path(configured).expanduser() if configured else cache_home / "physicalai" / "gr00t"
        return root / "openvino-cache" / key


class Gr00tResetCallback(ResetCallback):
    """Forward Runtime episode resets to the GR00T worker.

    Kept under its historical class path so existing GR00T ``manifest.json``
    files continue to load cleanly.
    """


def to_gr00t_observation(inputs: Mapping[str, Any], io: IoSpec) -> dict[str, Any]:
    """Convert a Runtime observation into GR00T modality arrays.

    Accepted image keys are ``images`` (a camera mapping, or the only camera's
    image, as Runtime's ``PolicySource`` sends a single camera), ``images.<camera>``,
    and ``observation.images.<camera>``. The state vector is ``state`` or
    ``observation.state``; the instruction is ``task``.

    Returns:
        ``video`` (``(1, H, W, 3)`` uint8 per key), ``state`` (``(1, D)`` float32
        per key), and ``task``.

    Raises:
        KeyError: If a mapped camera, the state, or the task is missing.
        ValueError: If the state vector is shorter than the mapping requires.
    """
    default_camera = next(iter(io.cameras.values())) if len(io.cameras) == 1 else None
    images = extract_images(inputs, default_camera=default_camera)
    video = {}
    for key, camera in io.cameras.items():
        if camera not in images:
            msg = f"Observation is missing camera {camera!r} for GR00T video key {key!r}."
            raise KeyError(msg)
        video[key] = to_hwc_uint8(images[camera])[np.newaxis]
    raw_state = inputs.get("state", inputs.get("observation.state"))
    if raw_state is None:
        msg = "Observation is missing 'state'."
        raise KeyError(msg)
    vector = np.asarray(raw_state, dtype=np.float32).reshape(-1)
    if vector.size < io.state_dim:
        msg = f"State has {vector.size} values; the GR00T mapping needs {io.state_dim}."
        raise ValueError(msg)
    state = {key: vector[start:end][np.newaxis].copy() for key, (start, end) in io.state.items()}
    return {"video": video, "state": state, "task": extract_task(inputs)}


def flatten_actions(actions: Mapping[str, np.ndarray], io: IoSpec) -> np.ndarray:
    """Place per-key GR00T actions into one flat Runtime action chunk.

    Returns:
        Float32 array with shape ``(1, horizon, action_dim)``.

    Raises:
        KeyError: If an action key is missing.
        ValueError: If an action does not match its mapped width.
    """
    horizon = None
    chunk = None
    for key, (start, end) in io.action.items():
        if key not in actions:
            msg = f"GR00T worker did not return action {key!r}."
            raise KeyError(msg)
        value = np.asarray(actions[key], dtype=np.float32)
        if horizon is None:
            horizon = value.shape[0]
            chunk = np.zeros((horizon, io.action_dim), dtype=np.float32)
        if value.shape != (horizon, end - start):
            msg = f"Action {key!r} has shape {value.shape}, expected {(horizon, end - start)}."
            raise ValueError(msg)
        chunk[:, start:end] = value  # type: ignore[index]
    if chunk is None:
        msg = "The GR00T action mapping is empty."
        raise ValueError(msg)
    return chunk[np.newaxis]


def _check_modalities(io: IoSpec, info: Mapping[str, Any]) -> None:
    for label, expected, actual in (
        ("video", set(io.cameras), set(info.get("video_keys", []))),
        ("state", set(io.state), set(info.get("state_keys", []))),
        ("action", set(io.action), set(info.get("action_keys", []))),
    ):
        if expected != actual:
            msg = f"Package {label} keys {sorted(expected)} do not match the model's {sorted(actual)}."
            raise ValueError(msg)
    for horizon in ("video_horizon", "state_horizon"):
        if info.get(horizon) != 1:
            msg = f"GR00T models with {horizon} {info.get(horizon)} need observation history, which is not supported."
            raise ValueError(msg)
