# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Ora adapter, using a stand-in worker in a real isolated process."""

from __future__ import annotations

import json
import logging
import sys
from contextlib import closing
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from physicalai.inference.model import InferenceModel
from physicalai.isolate import Environment
from physicalai.runtime import ChunkedActionQueue, SyncExecution

from physicalai_ora_policy_plugin import envs
from physicalai_ora_policy_plugin.engine import OraEngine
from physicalai_ora_policy_plugin.runtime import adapter as adapter_mod
from physicalai_ora_policy_plugin.runtime.descriptor import ARTIFACT_NAME, CAMERAS, DESCRIPTOR_NAME

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

# Moves both hands by 1 cm per prediction in x. The task selects what else happens.
_STANDIN_WORKER = """
import numpy as np

class InferenceServer:
    def load(self, format, path, embodiment, cameras, decode, context_tokens, device="auto", seed=None):
        self.calls = 0
        return {"device": "cpu", "load_seconds": 0.0, "action_steps": 5, "action_dim": 20,
                "action_start_offset": 0 if seed == 13 else 5}

    def predict(self, video, state, task):
        assert list(video) == ["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"]
        assert state.shape == (20,) and state.dtype == np.float32
        if task == "crash":
            raise ValueError("boom")
        self.calls += 1
        if task == "finish":
            return {"actions": None, "text": ["All done."], "task_done": True}
        arm = [0.01 * self.calls, 0, 0, 1, 0, 0, 0, 1, 0, 1]
        return {"actions": np.tile(np.array([*arm, *arm], np.float32), (5, 1)), "text": [], "task_done": False}

    def reset(self):
        self.calls = 0
"""
_STATE = np.array([0.5, 0.2, 1.0, 1, 0, 0, 0, 1, 0, 0] * 2, dtype=np.float32)


def _observation(task: str = "stack", size: tuple[int, int] = (450, 600)) -> dict[str, Any]:
    return {
        "images": {camera: np.zeros((*size, 3), np.uint8) for camera in CAMERAS},
        "state": _STATE,
        "task": task,
    }


@pytest.fixture
def package(make_checkpoint: Callable[..., Path], tmp_path: Path) -> Path:
    return OraEngine.export(make_checkpoint(), tmp_path / "package", "reference")


@pytest.fixture
def options(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Point the adapter at the stand-in worker.

    Returns:
        Adapter constructor options.
    """
    worker_dir = tmp_path / "worker"
    worker_dir.mkdir()
    (worker_dir / "ora_infer_worker.py").write_text(_STANDIN_WORKER, encoding="utf-8")
    monkeypatch.setattr(adapter_mod.OraRuntimeAdapter, "entrypoint", worker_dir)
    real_match = envs.match_package_environment

    def match(record: dict[str, Any], package_format: str) -> Environment:
        # This interpreter does not have the `ora` distribution that the environment verifies.
        env = real_match(record, package_format)
        return Environment(source=env.source, profile=env.profile, name=env.name, owner=env.owner)

    monkeypatch.setattr(envs, "match_package_environment", match)
    return {"interpreter": sys.executable, "project": tmp_path}


def test_episode_through_the_adapter(
    package: Path,
    options: dict[str, Any],
    caplog: pytest.LogCaptureFixture,
) -> None:
    with closing(adapter_mod.OraRuntimeAdapter(**options)) as adapter:
        adapter.load(package / ARTIFACT_NAME)
        first = adapter.predict(_observation())["action"]
        second = adapter.predict(_observation())["action"]
        assert first.shape == (1, 10, 20)
        assert first.dtype == np.float32
        # Hold the measured pose, then 5 steps of the first prediction, then the second.
        np.testing.assert_allclose(first[0, :, 0], [0.5] * 5 + [0.51] * 5, atol=1e-6)
        np.testing.assert_allclose(second[0, :, 10], [0.51] * 5 + [0.52] * 5, atol=1e-6)

        with caplog.at_level(logging.INFO):
            done = adapter.predict(_observation("finish"))["action"]
        assert adapter.task_done
        assert "All done." in caplog.text
        np.testing.assert_allclose(done[0, :, 0], [0.52] * 10, atol=1e-6)

        adapter.reset()
        assert not adapter.task_done
        np.testing.assert_array_equal(adapter.predict(_observation())["action"], first)

        with pytest.raises(RuntimeError, match=r"predict\(\): ValueError: boom"):
            adapter.predict(_observation("crash"))
        with pytest.raises(RuntimeError, match=r"Call reset\(\) first"):
            adapter.predict(_observation())
        adapter.reset()
        np.testing.assert_array_equal(adapter.predict(_observation())["action"], first)
        worker = adapter._worker
    assert worker is not None
    assert worker.closed
    with pytest.raises(RuntimeError, match="not loaded"):
        adapter.predict(_observation())


def test_default_package_with_default_execution(package: Path, options: dict[str, Any]) -> None:
    """Every prediction's rows play exactly once, in every episode."""
    with InferenceModel(package, **options) as model:
        assert model.chunk_size == 5
        for _ in range(2):
            model.reset()
            execution, queue = SyncExecution(), ChunkedActionQueue()
            execution.start(model, queue)
            execution.warmup(_observation())
            played = []
            for _ in range(15):
                execution.maybe_request(_observation())
                action = queue.pop()
                assert action is not None
                played.append(action[0])
            np.testing.assert_allclose(played, [0.5] * 5 + [0.51] * 5 + [0.52] * 5, atol=1e-6)
        worker = model.adapter._worker
    assert worker.closed


def test_wrong_image_size_is_rejected(package: Path, options: dict[str, Any]) -> None:
    with closing(adapter_mod.OraRuntimeAdapter(**options)) as adapter:
        adapter.load(package / ARTIFACT_NAME)
        with pytest.raises(ValueError, match="480x640 image, but this package was exported for 450x600"):
            adapter.predict(_observation(size=(480, 640)))
        adapter.predict(_observation())  # Ora never saw the rejected image, so the episode continues.


def test_arm_order_does_not_depend_on_the_package(package: Path, options: dict[str, Any]) -> None:
    path = package / ARTIFACT_NAME / DESCRIPTOR_NAME
    descriptor = json.loads(path.read_text(encoding="utf-8"))
    descriptor["io"]["state"] = dict(reversed(descriptor["io"]["state"].items()))
    path.write_text(json.dumps(descriptor), encoding="utf-8")
    observation = _observation()
    observation["state"] = _STATE.copy()
    observation["state"][10] = 0.9  # The right hand is somewhere else.
    with closing(adapter_mod.OraRuntimeAdapter(**options)) as adapter:
        adapter.load(package / ARTIFACT_NAME)
        action = adapter.predict(observation)["action"]
    np.testing.assert_allclose(action[0, 0, [0, 10]], [0.5, 0.9], atol=1e-6)


def test_failed_load_keeps_the_previous_policy(package: Path, options: dict[str, Any]) -> None:
    with closing(adapter_mod.OraRuntimeAdapter(**options)) as adapter:
        adapter.load(package / ARTIFACT_NAME)
        worker = adapter._worker
        adapter._seed = 13  # The stand-in reports another action offset for this seed.
        with pytest.raises(ValueError, match="action_start_offset"):
            adapter.load(package / ARTIFACT_NAME)
        assert adapter._worker is worker
        assert worker is not None
        assert not worker.closed


def test_external_interpreter_needs_a_checkout(package: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(envs.PROJECT_ENV, raising=False)
    with pytest.raises(ValueError, match="Ora checkout"):
        adapter_mod.OraRuntimeAdapter(interpreter="/opt/ora/bin/python").load(package / ARTIFACT_NAME)
