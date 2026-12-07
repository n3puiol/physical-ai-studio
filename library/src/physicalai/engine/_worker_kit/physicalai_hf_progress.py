# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Hugging Face ``Trainer`` progress and cancellation bridge for isolated workers.

Runs inside isolated plugin environments on Python 3.10+ with standard-library
top-level imports and zero ``physicalai`` imports.
"""

from __future__ import annotations

import math
from typing import Any


def _finite_metrics(logs: Any) -> dict[str, float]:  # ruff: ignore[any-type]
    return {
        name: float(value)
        for name, value in (logs or {}).items()
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    }


def _check_cancel(
    ctx: Any,  # ruff: ignore[any-type]
    state: dict[str, Any] | None,
    control: Any,  # ruff: ignore[any-type]
    step: int | None,
) -> None:
    if ctx.cancelled.is_set():
        if state is not None:
            state["cancelled_step"] = step
        control.should_training_stop = True


def _make_progress_callback(
    callback_base: type,
    ctx: Any,  # ruff: ignore[any-type]
    state: dict[str, Any] | None,
) -> type:
    class _ProgressCallback(callback_base):  # type: ignore[misc,valid-type]
        def __init__(self) -> None:
            self.metrics: dict[str, float] = {}
            self.pending: tuple[int, int | None] | None = None
            self.last_emitted: int | None = None

        def flush(self) -> None:
            if self.pending is not None:
                step, total = self.pending
                ctx.progress(step, total, dict(self.metrics))
                self.last_emitted = step
                self.pending = None

        def on_log(
            self,
            args: Any,  # ruff: ignore[any-type]
            train_state: Any,  # ruff: ignore[any-type]
            control: Any,  # ruff: ignore[any-type]
            logs: Any = None,  # ruff: ignore[any-type]
            **kwargs: Any,  # ruff: ignore[any-type]
        ) -> Any:  # ruff: ignore[any-type]
            del args, kwargs
            self.metrics.update(_finite_metrics(logs))
            if self.pending is not None:
                self.flush()
            else:
                self._emit_direct_log(train_state)
            raw_step = getattr(train_state, "global_step", None)
            step = int(raw_step) if raw_step is not None else self.last_emitted
            _check_cancel(ctx, state, control, step)
            return control

        def _emit_direct_log(self, train_state: Any) -> None:  # ruff: ignore[any-type]
            raw_step = getattr(train_state, "global_step", None)
            step = int(raw_step) if raw_step is not None else 0
            if step <= 0 or step == self.last_emitted:
                return
            max_steps = getattr(train_state, "max_steps", None)
            total = int(max_steps) if max_steps else None
            ctx.progress(step, total, dict(self.metrics))
            self.last_emitted = step
            if state is not None:
                state["global_step"] = step

        def on_step_end(
            self,
            args: Any,  # ruff: ignore[any-type]
            train_state: Any,  # ruff: ignore[any-type]
            control: Any,  # ruff: ignore[any-type]
            **kwargs: Any,  # ruff: ignore[any-type]
        ) -> Any:  # ruff: ignore[any-type]
            del args, kwargs
            self.flush()
            step = int(train_state.global_step)
            if state is not None:
                state["global_step"] = step
            max_steps = getattr(train_state, "max_steps", None)
            self.pending = (step, int(max_steps) if max_steps else None)
            _check_cancel(ctx, state, control, step)
            return control

        def on_train_end(
            self,
            args: Any,  # ruff: ignore[any-type]
            train_state: Any,  # ruff: ignore[any-type]
            control: Any,  # ruff: ignore[any-type]
            **kwargs: Any,  # ruff: ignore[any-type]
        ) -> Any:  # ruff: ignore[any-type]
            del args, train_state, kwargs
            self.flush()
            return control

    return _ProgressCallback


def install_hf_progress(
    trainer_cls: type,
    ctx: Any,  # ruff: ignore[any-type]  # Isolate WorkerContext.
    *,
    callback_base: type | None = None,
    state: dict[str, Any] | None = None,
) -> type:
    """Wrap a Hugging Face ``Trainer`` class to emit ``ctx.progress`` and honor cancellation.

    Transformers invokes ``on_log`` after ``on_step_end`` for the same step, so a
    step's event is held until its metrics arrive (at ``on_log``, the next step,
    or ``on_train_end``). If ``on_log`` fires without a preceding ``on_step_end``,
    the logged step is emitted once as well.

    Args:
        trainer_cls: Base ``Trainer`` class (or subclass) to wrap.
        ctx: Worker execution context providing ``progress(...)`` and ``cancelled``.
        callback_base: Optional ``TrainerCallback`` base class; defaults to lazily
            importing ``transformers.TrainerCallback``.
        state: Optional mutable mapping updated with ``global_step`` and
            ``cancelled_step``.

    Returns:
        A ``trainer_cls`` subclass that installs the progress callback in ``__init__``.
    """
    if callback_base is None:
        from transformers import TrainerCallback  # ruff: ignore[import-outside-top-level]

        callback_base = TrainerCallback

    callback_cls = _make_progress_callback(callback_base, ctx, state)

    class _ProgressTrainer(trainer_cls):  # type: ignore[misc,valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:  # ruff: ignore[any-type]
            super().__init__(*args, **kwargs)
            self.add_callback(callback_cls())

    return _ProgressTrainer


__all__ = ["install_hf_progress"]
