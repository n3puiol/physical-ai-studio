# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Observation mappings and IsolatedRuntimeAdapter lifecycle with a real tiny worker process."""

import dataclasses
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from physicalai.inference import InferenceModel
from physicalai.inference.adapters.isolated import LoadPlan
from physicalai.isolate import Environment

from physicalai_starvla_policy_plugin import openvino_runtime, runtime
from physicalai_starvla_policy_plugin.package import ARTIFACT, IoSpec

_STANDIN_INFER_WORKER = """
from __future__ import annotations

import os
import numpy as np


class InferenceHandler:
    def __init__(self) -> None:
        self.mapping = None
        self.env_seen = None
        self.resets = 0

    def load(self, artifact: str, descriptor: dict, device: str) -> dict:
        del artifact, device
        self.mapping = descriptor["io"]["action"]
        self.env_seen = {
            "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"),
            "TRANSFORMERS_OFFLINE": os.environ.get("TRANSFORMERS_OFFLINE"),
        }
        return {"env": self.env_seen}

    def predict(
        self,
        video: dict[str, np.ndarray],
        state: dict[str, np.ndarray],
        task: str,
        seed: int | None = None,
    ) -> dict:
        del video, state, task
        value = 0 if seed is None else seed
        return {
            "actions": {
                key: np.full((2, end - start), value, dtype=np.float32)
                for key, (start, end) in self.mapping.items()
            },
        }

    def reset(self) -> dict:
        self.resets += 1
        return {}
"""


@pytest.fixture
def observation() -> dict:
    return {
        "images": {"front": np.zeros((8, 9, 3), np.uint8)},
        "observation.images.wrist": np.ones((3, 8, 9), np.float32),
        "state": np.array([0.1, 0.2], np.float32),
        "task": ["pick"],
    }


def test_observation(io: IoSpec, observation: dict) -> None:
    result = runtime.to_observation(observation, io)
    assert result["video"]["video.wrist"].shape == (8, 9, 3)
    assert result["video"]["video.wrist"].max() == 255
    np.testing.assert_allclose(result["state"]["state.arm"], [[0.1, 0.2]])
    assert result["task"] == "pick"


@pytest.mark.parametrize("field", ["state", "task", "images"])
def test_missing_observation(io: IoSpec, observation: dict, field: str) -> None:
    del observation[field]
    with pytest.raises((KeyError, ValueError)):
        runtime.to_observation(observation, io)


@pytest.mark.parametrize("task", [None, 123, ["a", "b"]])
def test_invalid_task_raises_value_error(io: IoSpec, observation: dict, task: object) -> None:
    observation["task"] = task
    with pytest.raises(ValueError, match="task instruction string"):
        runtime.to_observation(observation, io)


@pytest.mark.parametrize("image", [np.zeros((2, 2)), np.full((2, 2, 3), np.nan), np.full((2, 2, 3), 2.0)])
def test_bad_image(io: IoSpec, observation: dict, image: np.ndarray) -> None:
    observation["images"]["front"] = image
    with pytest.raises(ValueError, match=r"images|Images"):
        runtime.to_observation(observation, io)


def test_action_mapping(io: IoSpec) -> None:
    result = runtime.flatten_actions({"action.arm": np.ones((2, 2)), "action.gripper": np.full((2, 1), 9)}, io)
    assert result.shape == (1, 2, 3)
    np.testing.assert_array_equal(result[0, 0], [9, 1, 1])
    with pytest.raises(ValueError, match="horizons"):
        runtime.flatten_actions({"action.arm": np.zeros((1, 2)), "action.gripper": np.zeros((2, 1))}, io)
    with pytest.raises(ValueError, match="shape or values"):
        runtime.flatten_actions({"action.arm": np.full((2, 2), np.nan), "action.gripper": np.zeros((2, 1))}, io)


@pytest.fixture
def standin_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    worker_dir = tmp_path / "standin_worker"
    worker_dir.mkdir()
    (worker_dir / "starvla_infer_worker.py").write_text(_STANDIN_INFER_WORKER, encoding="utf-8")
    monkeypatch.setattr(runtime.StarVLARuntimeAdapter, "entrypoint", worker_dir)
    original_prepare_load = runtime.StarVLARuntimeAdapter.prepare_load

    def plan_without_package(self: runtime.StarVLARuntimeAdapter, artifact: Path) -> LoadPlan:
        # Clear package verification only because the host test venv does not install `starvla`.
        plan = original_prepare_load(self, artifact)
        env = plan.env
        return dataclasses.replace(
            plan,
            env=Environment(
                source=env.source,
                profile=env.profile,
                name=env.name,
                owner=env.owner,
                distribution=env.distribution,
                package=None,
            ),
        )

    monkeypatch.setattr(runtime.StarVLARuntimeAdapter, "prepare_load", plan_without_package)
    return worker_dir


def test_runtime_manifest_load_predict_reset(package: Path, standin_worker: Path, observation: dict) -> None:
    del standin_worker
    model = InferenceModel(package, device="cuda", seed=10, interpreter=sys.executable)
    try:
        assert model.adapter.model == {"env": {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}}
        first = model(observation)["action"]
        second = model(observation)["action"]
        assert first.shape == (1, 2, 3)
        assert first.max() == 10
        assert second.max() == 11
        model.reset()
        np.testing.assert_array_equal(first, model(observation)["action"])
        model.reset()
        assert model.predict_action_chunk(observation).shape == (2, 3)
    finally:
        model.close()
    assert model.adapter._worker is None


def test_packages_with_other_pins_are_refused_before_prepare(
    package: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    descriptor_path = package / ARTIFACT / "package.json"
    data = json.loads(descriptor_path.read_text())
    data["environment"]["lock_sha256"] = "0" * 64
    descriptor_path.write_text(json.dumps(data))
    monkeypatch.setattr(Environment, "prepare", pytest.fail)

    with pytest.raises(ValueError, match="pins differ"):
        runtime.StarVLARuntimeAdapter().load(package / ARTIFACT)


def test_reset_callback_accepts_both_native_and_openvino_adapters() -> None:
    for adapter in (runtime.StarVLARuntimeAdapter(), openvino_runtime.StarVLAOpenVINOAdapter()):
        callback = runtime.StarVLAResetCallback()
        callback.on_load(SimpleNamespace(adapter=adapter))
        callback.on_reset()
    with pytest.raises(TypeError, match="StarVLA Runtime adapter"):
        runtime.StarVLAResetCallback().on_load(SimpleNamespace(adapter=object()))
