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

from physicalai.inference.adapters.isolated import (
    RUNTIME_WORKER_KIT,
    IsolatedRuntimeAdapter,
    LoadPlan,
    ResetCallback,
)
from physicalai.inference.adapters.registry import adapter_registry

from . import environments
from .package import ARTIFACT_SUFFIX, BACKEND, FORMAT_OPENVINO, IoSpec, load_descriptor

if TYPE_CHECKING:
    from collections.abc import Mapping
    from importlib.resources.abc import Traversable  # nosemgrep  # Python 3.10+ only.

logger = logging.getLogger(__name__)

_CACHE_ENV = "PHYSICALAI_GR00T_CACHE"


@adapter_registry.register(BACKEND, extensions=(ARTIFACT_SUFFIX,))
class Gr00tRuntimeAdapter(IsolatedRuntimeAdapter):
    """Run native or OpenVINO GR00T packages through a pinned worker process."""

    entrypoint: ClassVar[str | os.PathLike[str] | Traversable] = resources.files(__package__) / "_worker"
    handler: ClassVar[str | None] = "gr00t_infer_worker:InferenceServer"
    support_paths: ClassVar[tuple[str | os.PathLike[str] | Traversable, ...]] = (RUNTIME_WORKER_KIT,)
    video_batch_axis: ClassVar[bool] = True
    single_camera_fallback: ClassVar[bool] = True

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
        super().__init__(
            device=device,
            interpreter=interpreter,
            project=project,
            seed=seed,
            offline=offline,
            **kwargs,
        )
        self._static_shape = static_shape
        self._cache_dir = cache_dir

    def prepare_load(self, artifact: Path) -> LoadPlan:
        """Validate descriptor, resolve environment, and build worker load kwargs in one pass.

        Returns:
            Single-pass :class:`LoadPlan` for *artifact*.

        Raises:
            ValueError: If an external interpreter is configured without a GR00T checkout.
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
        if self._interpreter is not None and self._project is None and not os.environ.get(environments.PROJECT_ENV):
            msg = (
                f"Pass project= or set {environments.PROJECT_ENV} to the Isaac-GR00T checkout "
                f"used by {self._interpreter}."
            )
            raise ValueError(msg)
        return LoadPlan(
            env=env,
            load_kwargs={
                "format": descriptor["format"],
                "path": str(resolved / descriptor["model_dir"]),
                "embodiment_tag": descriptor["embodiment_tag"],
                "device": self.device,
                "static_shape": self._static_shape,
                "cache_dir": (str(self._openvino_cache(resolved)) if descriptor["format"] == FORMAT_OPENVINO else None),
            },
            descriptor=descriptor,
            io=io,
        )

    def validate_loaded(self, plan: LoadPlan, info: Any) -> None:  # ruff: ignore[any-type, no-self-use]  # Worker load metadata dict.
        """Validate loaded model modalities before the base adapter swaps the worker in."""
        if plan.io is not None:
            _check_modalities(plan.io, info)
        logger.info(
            "Loaded %s GR00T package on %s in %.1fs.",
            plan.descriptor["format"],
            info.get("device"),
            info.get("load_seconds", 0.0),
        )

    @property
    def model_info(self) -> dict[str, Any] | None:
        """Worker metadata returned by ``InferenceServer.load()``."""
        return self.model

    @property
    def is_openvino(self) -> bool:
        """Whether the loaded package runs the OpenVINO single IR."""
        return bool(self.descriptor and self.descriptor["format"] == FORMAT_OPENVINO)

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
