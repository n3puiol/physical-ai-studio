# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Serve Ora inference requests inside a ``physicalai.isolate.Worker``.

Package formats:

- ``reference``: plain PyTorch and Transformers (``reference`` environment);
- ``openvino``: an exported INT8 model on an Intel GPU or on CPU (``openvino`` environment).
"""

from __future__ import annotations

import importlib
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import ora_patches as patches
from ora_turns import TurnLoop

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np

# Imported on demand: each needs packages that only its own environment has.
_BACKENDS = {
    "openvino": ("backend_openvino", "OpenVinoBackend"),
    "reference": ("backend_reference", "ReferenceBackend"),
}


class InferenceServer:
    """Hold one loaded Ora policy and serve ``isolate.Worker`` RPC calls."""

    def __init__(self) -> None:
        """Create a server with no policy loaded."""
        self.turns: TurnLoop | None = None

    def load(
        self,
        ctx: Any,
        format: str,  # ruff: ignore[builtin-argument-shadowing]  # Matches package descriptor field.
        path: str,
        embodiment: str,
        cameras: list[str],
        decode: dict[str, Any],
        context_tokens: int,
        device: str = "auto",
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Load a package's model.

        Returns:
            The action timing and layout, which the host checks.

        Raises:
            NotImplementedError: If *format* has no backend yet.
        """
        if format not in _BACKENDS:
            msg = f"The {format!r} backend for Ora is not implemented yet. Export with one of {sorted(_BACKENDS)}."
            raise NotImplementedError(msg)
        started = time.monotonic()
        patches.add_checkout(ctx)
        patches.guard_remote_code()
        module, name = _BACKENDS[format]
        backend = getattr(importlib.import_module(module), name)(  # nosemgrep  # Fixed names above.
            Path(path),
            embodiment=embodiment,
            cameras=cameras,
            decode=decode,
            context_tokens=context_tokens,
            device=device,
            seed=seed,
        )
        self.turns = TurnLoop(backend, int(decode["max_text_turns"]), decode["jpeg_quality"])
        return {
            "device": backend.device,
            "load_seconds": time.monotonic() - started,
            "action_steps": backend.action_steps,
            "action_start_offset": backend.action_start_offset,
            "action_dim": backend.action_dim,
        }

    def predict(self, video: Mapping[str, np.ndarray], state: np.ndarray, task: str) -> dict[str, Any]:
        """Answer one observation.

        Returns:
            ``actions``, ``text`` and ``task_done``.

        Raises:
            RuntimeError: If no policy is loaded.
        """
        if self.turns is None:
            msg = "Load an Ora package before predicting."
            raise RuntimeError(msg)
        return self.turns.predict(video, state, task)

    def reset(self) -> None:
        """Start a new episode if a policy is loaded."""
        if self.turns is not None:
            self.turns.reset()
