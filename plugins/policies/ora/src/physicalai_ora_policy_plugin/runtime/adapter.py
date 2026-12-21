# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Runtime adapter for Ora packages, backed by an isolated worker process.

Ora cannot be imported in the Runtime process because its pinned dependencies conflict with
Runtime's. The adapter sends each observation over ``physicalai.isolate``'s pickle-free ``PAI1``
channel to a worker in the package's pinned environment, and turns the returned relative chunk
into absolute targets on Runtime's timeline.

Ora remembers the whole episode, so call ``reset()`` between episodes.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from physicalai import isolate
from physicalai.inference.adapters.base import RuntimeAdapter
from physicalai.inference.adapters.registry import adapter_registry
from physicalai.inference.utils import split_observation

from physicalai_ora_policy_plugin import envs

from .actions import ACTION_DIM, CHUNK_STEPS, ActionWindow, anchor_actions
from .descriptor import (
    ARTIFACT_SUFFIX,
    BACKEND,
    CAMERAS,
    EMBODIMENT,
    MODALITIES,
    IoSpec,
    check_camera_shapes,
    load_descriptor,
)

if TYPE_CHECKING:
    from importlib.resources.abc import Traversable  # nosemgrep  # Python 3.10+ only.

logger = logging.getLogger(__name__)


@adapter_registry.register(BACKEND, extensions=(ARTIFACT_SUFFIX,))
class OraRuntimeAdapter(RuntimeAdapter):
    """Run Ora packages through a pinned worker process."""

    entrypoint: ClassVar[str | os.PathLike[str] | Traversable] = envs.WORKER_DIR
    handler: ClassVar[str] = "ora_infer_worker:InferenceServer"

    def __init__(
        self,
        device: str = "auto",
        *,
        interpreter: str | Path | None = None,
        project: str | Path | None = None,
        seed: int | None = None,
        offline: bool = False,
        **kwargs: Any,  # ruff: ignore[any-type]  # Runtime forwards backend-specific options.
    ) -> None:
        """Configure the adapter.

        Args:
            device: ``auto`` or a device name understood by the package's backend.
            interpreter: User-managed worker interpreter instead of a managed environment.
            project: Ora checkout used by *interpreter*.
            seed: Sample tokens from a generator seeded at every reset, so replaying an episode
                gives the same actions.
            offline: Forward ``offline=True`` to ``Environment.prepare()``.
            **kwargs: Additional Runtime options.
        """
        super().__init__(device, **kwargs)
        self._interpreter: str | Path | None = interpreter
        self._project: str | Path | None = project
        self._seed: int | None = seed
        self._offline = offline
        self._worker: isolate.Worker | None = None
        self.io: IoSpec | None = None
        self._camera_shapes: dict[str, tuple[int, int]] = {}
        self._window = ActionWindow()
        self._task_done = False
        self._interrupted = False

    def load(self, model_path: Path | str) -> None:
        """Validate the package, start its pinned worker, load the policy, and swap atomically.

        Raises:
            ValueError: If the package descriptor is invalid, its environment does not match
                the installed plugin, or an external interpreter is missing its Ora checkout.
        """
        resolved = Path(model_path).expanduser().resolve(strict=True)
        descriptor = load_descriptor(resolved)
        io = IoSpec.from_dict(descriptor["io"])
        env = envs.match_package_environment(descriptor["environment"], descriptor["format"])
        if self._interpreter is not None:
            if self._project is None and not os.environ.get(envs.PROJECT_ENV):
                msg = f"Pass project= or set {envs.PROJECT_ENV} to the Ora checkout used by {self._interpreter}."
                raise ValueError(msg)
            logger.warning(
                "Using external interpreter %s; skipping uv.lock verification for environment %r.",
                self._interpreter,
                env.name or "default",
            )

        worker = env.worker(
            self.entrypoint,
            handler=self.handler,
            accelerator="auto",
            interpreter=self._interpreter,
            project=self._project,
            offline=self._offline,
            # Packages are complete, so the worker never needs the Hugging Face Hub.
            extra_env={"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
            capture_stderr=True,
            log_label=type(self).__name__,
        )
        try:
            load_info = self._invoke_worker(
                worker,
                "load",
                format=descriptor["format"],
                path=str(resolved / descriptor["model_dir"]),
                embodiment=EMBODIMENT,
                cameras=list(CAMERAS),
                decode=descriptor["decode"],
                context_tokens=descriptor["context_tokens"],
                device=self.device,
                seed=self._seed,
            )
            _check_contract(load_info)
        except BaseException:
            worker.close()
            raise

        previous = self._worker
        self._worker = worker
        self.io = io
        self._camera_shapes = check_camera_shapes(descriptor["camera_shapes"])
        self._start_episode()
        if previous is not None and previous is not worker:
            previous.close()

        logger.info(
            "Loaded %s Ora package on %s in %.1fs.",
            descriptor["format"],
            load_info.get("device"),
            load_info.get("load_seconds", 0.0),
        )

    def predict(self, inputs: dict[str, Any]) -> dict[str, np.ndarray]:
        """Predict from one observation, continuing the current episode.

        Returns:
            ``action``: absolute targets ``(1, 10, 20)`` whose first row belongs to this observation.

        Raises:
            RuntimeError: If no worker is loaded, the worker fails, or an earlier prediction of this
                episode failed.
            TypeError: If the worker returns something other than a mapping.
        """
        if self._worker is None or self._worker.closed or self.io is None:
            msg = f"{type(self).__name__} is not loaded. Call load() first."
            raise RuntimeError(msg)
        if self._interrupted:
            msg = "An earlier prediction failed, so Ora's history may not match the robot. Call reset() first."
            raise RuntimeError(msg)
        observation = split_observation(inputs, self.io)
        _check_frames(observation["video"], self._camera_shapes)
        state = np.concatenate([observation["state"][arm][0] for arm in MODALITIES])

        # Until the new rows are stored, the worker's history is ahead of the pending actions.
        self._interrupted = True
        result = self._invoke_worker(
            self._worker,
            "predict",
            video=observation["video"],
            state=state,
            task=observation["task"],
        )
        if not isinstance(result, Mapping) or "actions" not in result:
            msg = f"Ora worker predict() must return a mapping with 'actions', got {type(result).__name__}."
            raise TypeError(msg)

        for text in result.get("text", ()):
            logger.info("Ora: %s", text)
        done = bool(result.get("task_done"))
        if done and not self._task_done:
            logger.info("Ora reports the task is done; holding the last target until reset or a new task.")
        self._task_done = done
        relative = result["actions"]
        if relative is None and not done:
            logger.warning("Ora wrote text without choosing an action; holding the last target.")
        rows = None if relative is None else anchor_actions(relative, state)
        action = self._window.push(rows, state)[np.newaxis]
        self._interrupted = False
        return {"action": action}

    def reset(self) -> None:
        """Start a new episode: forget its history, its pending actions, and whether it was done."""
        self._interrupted = True
        if self._worker is not None and not self._worker.closed:
            self._invoke_worker(self._worker, "reset")
        self._start_episode()

    def close(self) -> None:
        """Close the active worker if running (idempotent)."""
        worker = self._worker
        self._worker = None
        self.io = None
        self._start_episode()
        if worker is not None:
            worker.close()

    def default_device(self) -> str:  # ruff: ignore[no-self-use]  # RuntimeAdapter override.
        """Return ``"auto"`` so device selection happens inside the isolated worker."""
        return "auto"

    @property
    def task_done(self) -> bool:
        """Whether Ora declared the current task finished."""
        return self._task_done

    @property
    def input_names(self) -> list[str]:
        """Empty list so ``InferenceModel`` passes full observations through."""
        return []

    @property
    def output_names(self) -> list[str]:
        """Default output tensor names."""
        return ["action"]

    def _start_episode(self) -> None:
        self._window.reset()
        self._task_done = False
        self._interrupted = False

    def _invoke_worker(self, worker: isolate.Worker, method: str, /, **kwargs: Any) -> Any:  # ruff: ignore[any-type]
        try:
            return worker.call(method, **kwargs)
        except isolate.WorkerError as exc:
            msg = f"{type(self).__name__} worker failed in {method}(): {exc.error}: {exc.detail}"
            raise RuntimeError(msg) from exc


def _check_contract(info: Mapping[str, Any]) -> None:
    """Check that the loaded checkpoint has the timing and layout this adapter implements.

    Raises:
        ValueError: If the checkpoint differs.
    """
    expected = {"action_steps": CHUNK_STEPS, "action_start_offset": CHUNK_STEPS, "action_dim": ACTION_DIM}
    actual = {key: info.get(key) for key in expected}
    if actual != expected:
        msg = f"This plugin supports Ora checkpoints with {expected}, got {actual}."
        raise ValueError(msg)


def _check_frames(video: Mapping[str, np.ndarray], shapes: Mapping[str, tuple[int, int]]) -> None:
    for camera, frame in video.items():
        if frame.shape[:2] != shapes[camera]:
            msg = (
                f"Camera {camera!r} sent a {frame.shape[0]}x{frame.shape[1]} image, but this package was exported "
                f"for {shapes[camera][0]}x{shapes[camera][1]}. Resize the image, or export with camera_shapes."
            )
            raise ValueError(msg)


__all__ = ["OraRuntimeAdapter"]
