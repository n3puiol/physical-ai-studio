# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for Ora's action math and its timing on Runtime's real action queue."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml
from physicalai.runtime import ChunkedActionQueue

from physicalai_ora_policy_plugin.runtime.actions import (
    ACTION_DIM,
    CHUNK_STEPS,
    WINDOW_STEPS,
    ActionWindow,
    anchor_actions,
    matrix_to_rot6d,
    rot6d_to_matrix,
)

_CONFIG = Path(__file__).parents[1] / "configs" / "runtime_async.yaml"
IDENTITY = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]


def _about_z(degrees: float) -> np.ndarray:
    cos, sin = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
    return np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])


def _about_x(degrees: float) -> np.ndarray:
    cos, sin = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
    return np.array([[1.0, 0.0, 0.0], [0.0, cos, -sin], [0.0, sin, cos]])


def test_rotation_round_trip_repairs_noisy_columns() -> None:
    matrix = _about_z(30) @ _about_x(50)
    np.testing.assert_allclose(rot6d_to_matrix(matrix_to_rot6d(matrix)), matrix, atol=1e-12)
    noisy = rot6d_to_matrix(matrix_to_rot6d(matrix) * 1.3 + 0.01)
    np.testing.assert_allclose(noisy @ noisy.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(noisy) == pytest.approx(1.0)


@pytest.mark.parametrize("bad", [np.zeros(6), np.array([1.0, 0, 0, 2.0, 0, 0])])
def test_undefined_rotations_are_rejected(bad: np.ndarray) -> None:
    with pytest.raises(ValueError, match="6D rotation"):
        rot6d_to_matrix(bad)


def test_motion_is_applied_in_the_station_frame() -> None:
    measured = _about_x(90)
    arm = [0.5, 0.2, 1.0, *matrix_to_rot6d(measured), 0.3]
    state = np.array([*arm, *arm], dtype=np.float32)
    still = [0.0, 0.0, 0.0, *IDENTITY, 0.0]
    moved = [0.1, 0.0, -0.1, *matrix_to_rot6d(_about_z(90)), 1.0]
    goal = anchor_actions(np.array([[*still, *moved]]), state)
    assert goal.dtype == np.float32
    np.testing.assert_allclose(goal[0, :9], state[:9], atol=1e-6)
    assert goal[0, 9] == pytest.approx(0.0)  # The gripper is a target, not a change.
    np.testing.assert_allclose(goal[0, 10:13], [0.6, 0.2, 0.9], atol=1e-6)
    # The predicted rotation goes on the left; the two orders differ for these axes.
    np.testing.assert_allclose(goal[0, 13:19], matrix_to_rot6d(_about_z(90) @ measured), atol=1e-6)
    assert goal[0, 19] == pytest.approx(1.0)


def test_invalid_actions_are_rejected() -> None:
    state = np.array([0, 0, 0, *IDENTITY, 0] * 2, dtype=np.float32)
    with pytest.raises(ValueError, match="Expected actions"):
        anchor_actions(np.zeros((5, 7)), state)
    with pytest.raises(ValueError, match="finite"):
        anchor_actions(np.full((5, ACTION_DIM), np.nan), state)


def _rows(first_step: int) -> np.ndarray:
    return np.repeat(np.arange(first_step, first_step + CHUNK_STEPS, dtype=np.float32)[:, None], ACTION_DIM, axis=1)


def test_window_starts_at_the_observation_and_holds() -> None:
    window = ActionWindow()
    state = np.full(ACTION_DIM, -1.0, dtype=np.float32)
    first = window.push(_rows(5), state)
    assert first.shape == (WINDOW_STEPS, ACTION_DIM)
    np.testing.assert_array_equal(first[:, 0], [-1] * 5 + [5, 6, 7, 8, 9])
    np.testing.assert_array_equal(window.push(_rows(10), state)[:, 0], np.arange(5, 15))
    np.testing.assert_array_equal(window.push(None, state)[:, 0], [10, 11, 12, 13, 14] + [14] * 5)
    window.reset()
    np.testing.assert_array_equal(window.push(None, state)[:, 0], [-1] * 10)


def _play(latency: int, threshold: float, steps: int = 80) -> tuple[set[int], int]:
    """Drive Runtime's queue by AsyncExecution's request rule; each row holds the step it is for.

    Returns:
        Differences between played and intended steps, and the number of steps without an action.
    """
    queue, window = ChunkedActionQueue(), ActionWindow()
    state = np.zeros(ACTION_DIM, dtype=np.float32)
    minimum = max(1, int(WINDOW_STEPS * threshold))
    queue.push_chunk(window.push(_rows(5), state))
    step, held, errors, request = 0, 0, set(), None
    for tick in range(steps):
        if request is not None and tick >= request[0]:
            chunk = request[2]
            queue.push_chunk(chunk, offset=min(max(queue.total_pops - request[1], 0), len(chunk) - 1))
            request = None
        if queue.below_threshold(minimum) and request is None:
            request = (tick + latency, queue.total_pops, window.push(_rows(step + 5), state))
        action = queue.pop()
        if action is None:
            held += 1
            continue
        if step >= CHUNK_STEPS:
            errors.add(int(action[0]) - step)
        step += 1
    return errors, held


@pytest.mark.parametrize("latency", [1, 3, 4, 5])
def test_shipped_async_settings_play_every_row_on_time(latency: int) -> None:
    runtime = yaml.safe_load(_CONFIG.read_text(encoding="utf-8"))["runtime"]
    execution = runtime["action_source"]["init_args"]["execution"]
    assert runtime["fps"] == pytest.approx(30.0)
    assert execution["class_path"] == "physicalai.runtime.AsyncExecution"
    assert _play(latency, execution["init_args"]["request_threshold"]) == ({0}, 0)


def test_default_async_threshold_is_not_good_enough() -> None:
    """Guards the reason the config exists."""
    assert any(_play(latency, 0.5) != ({0}, 0) for latency in (1, 3, 4, 5))


def test_lockstep_plays_every_row_on_time() -> None:
    window, state = ActionWindow(), np.zeros(ACTION_DIM, dtype=np.float32)
    played = np.concatenate([window.push(_rows(step + 5), state)[:CHUNK_STEPS, 0] for step in range(0, 40, 5)])
    np.testing.assert_array_equal(played[CHUNK_STEPS:], np.arange(CHUNK_STEPS, 40))
