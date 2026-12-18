# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Turn Ora's delayed, relative action chunks into targets Runtime can play on time.

Ora predicts five rows that start five steps *after* the observation, as motion relative to
the pose measured *at* the observation. Runtime plays row 0 of a chunk at the observation's own
step. `anchor_actions` makes the rows absolute and `ActionWindow` puts them at the right step.

Both use the same 20 values, left arm first: position (3), the first two columns of the
rotation matrix (6), and gripper (1, where 0 is open and 1 is closed).
"""

from __future__ import annotations

import numpy as np

ARM_DIM = 10
ARM_COUNT = 2
ACTION_DIM = ARM_COUNT * ARM_DIM
CHUNK_STEPS = 5
"""Rows in one Ora prediction, and steps between its observation and its first row."""
WINDOW_STEPS = 2 * CHUNK_STEPS

_POSITION = slice(0, 3)
_ROTATION = slice(3, 9)
_GRIPPER = 9
_MIN_NORM = 1e-6


def rot6d_to_matrix(rot6d: np.ndarray) -> np.ndarray:
    """Convert two rotation-matrix columns, ``(..., 6)``, to matrices, ``(..., 3, 3)``.

    The columns need not be exactly orthonormal; the result is.

    Returns:
        Rotation matrices.

    Raises:
        ValueError: If the columns are zero or parallel, so they define no rotation.
    """
    values = np.asarray(rot6d, dtype=np.float64)
    first, second = values[..., :3], values[..., 3:]
    norm = np.linalg.norm(first, axis=-1, keepdims=True)
    if not (norm > _MIN_NORM).all():
        msg = "A 6D rotation starts with a zero vector."
        raise ValueError(msg)
    x = first / norm
    y = second - np.sum(x * second, axis=-1, keepdims=True) * x
    norm = np.linalg.norm(y, axis=-1, keepdims=True)
    if not (norm > _MIN_NORM).all():
        msg = "A 6D rotation has parallel or zero vectors."
        raise ValueError(msg)
    y /= norm
    return np.stack([x, y, np.cross(x, y)], axis=-1)


def matrix_to_rot6d(matrix: np.ndarray) -> np.ndarray:
    """Return the first two columns of ``(..., 3, 3)`` rotation matrices as ``(..., 6)``."""
    return np.concatenate([matrix[..., :, 0], matrix[..., :, 1]], axis=-1)


def anchor_actions(relative: np.ndarray, state: np.ndarray) -> np.ndarray:
    """Apply predicted motion to the pose measured when the observation was taken.

    Position deltas and rotations are expressed in the shared station frame, so a rotation is
    applied on the left: ``goal = delta @ measured``. Grippers are already absolute.

    Args:
        relative: Ora's decoded chunk, ``(steps, 20)``.
        state: The 20-value state sent with the same observation.

    Returns:
        Absolute float32 targets, ``(steps, 20)``.

    Raises:
        ValueError: If a shape is wrong or a value is not finite.
    """
    relative = np.asarray(relative, dtype=np.float64)
    state = np.asarray(state, dtype=np.float64)
    if relative.ndim != 2 or relative.shape[1] != ACTION_DIM or state.shape != (ACTION_DIM,):  # ruff: ignore[magic-value-comparison]
        msg = f"Expected actions (steps, {ACTION_DIM}) and state ({ACTION_DIM},), got {relative.shape}, {state.shape}."
        raise ValueError(msg)
    if not np.isfinite(relative).all() or not np.isfinite(state).all():
        msg = "Ora actions and state must be finite."
        raise ValueError(msg)
    goal = np.empty_like(relative)
    for arm in range(ARM_COUNT):
        columns = slice(arm * ARM_DIM, (arm + 1) * ARM_DIM)
        delta, measured = relative[:, columns], state[columns]
        rotation = rot6d_to_matrix(delta[:, _ROTATION]) @ rot6d_to_matrix(measured[_ROTATION])
        goal[:, columns] = np.concatenate(
            [delta[:, _POSITION] + measured[_POSITION], matrix_to_rot6d(rotation), delta[:, _GRIPPER, None]],
            axis=-1,
        )
    return goal.astype(np.float32)


class ActionWindow:
    """Line Ora's delayed chunks up with Runtime's action queue.

    Every prediction returns ten rows that start at its own observation: the five rows still
    due from the previous prediction, then the five new ones. This stays on time only if
    predictions are five steps apart, as Ora was trained: ``AsyncExecution(request_threshold=0.6)``,
    or playing only the first five rows when the robot waits for the model.
    """

    def __init__(self) -> None:
        """Create an empty window."""
        self._due: np.ndarray | None = None

    def reset(self) -> None:
        """Forget the rows still due."""
        self._due = None

    def push(self, rows: np.ndarray | None, state: np.ndarray) -> np.ndarray:
        """Add one prediction and return the rows to play from its observation onward.

        Args:
            rows: Five absolute target rows, or ``None`` to hold the last target.
            state: The measured state. The first prediction of an episode holds it until its
                own rows are due.

        Returns:
            Float32 targets, ``(10, 20)``.

        Raises:
            ValueError: If *rows* has the wrong shape.
        """
        due = self._due
        if due is None:
            due = np.tile(np.asarray(state, dtype=np.float32), (CHUNK_STEPS, 1))
        new = np.tile(due[-1], (CHUNK_STEPS, 1)) if rows is None else np.asarray(rows, dtype=np.float32)
        if new.shape != (CHUNK_STEPS, ACTION_DIM):
            msg = f"Expected a ({CHUNK_STEPS}, {ACTION_DIM}) action chunk, got {new.shape}."
            raise ValueError(msg)
        self._due = new
        return np.concatenate([due, new])


__all__ = [
    "ACTION_DIM",
    "CHUNK_STEPS",
    "WINDOW_STEPS",
    "ActionWindow",
    "anchor_actions",
    "matrix_to_rot6d",
    "rot6d_to_matrix",
]
