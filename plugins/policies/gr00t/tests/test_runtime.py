# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit and stand-in-process tests for the GR00T IsolatedRuntimeAdapter."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from physicalai.inference.adapters.isolated import IsolatedRuntimeAdapter, LoadPlan, ResetCallback
from physicalai.inference.utils import pack_action_chunk, split_observation
from physicalai.isolate import Environment

from physicalai_gr00t_policy_plugin import environments, package, runtime
from physicalai_gr00t_policy_plugin.package import IoSpec

SPEC = IoSpec(
    cameras={"image": "front", "wrist_image": "wrist"},
    state={"x": (0, 1), "gripper": (1, 3)},
    action={"x": (0, 1), "gripper": (1, 2)},
)


_STANDIN_INFER_WORKER = """
from __future__ import annotations

import os
import numpy as np


class InferenceServer:
    def __init__(self) -> None:
        self.load_args = None
        self.resets = 0
        self.seeds = []

    def load(
        self,
        format: str,
        path: str,
        embodiment_tag: str,
        device: str = "auto",
        static_shape: bool = False,
        cache_dir: str | None = None,
    ) -> dict:
        self.load_args = {
            "format": format,
            "path": path,
            "embodiment_tag": embodiment_tag,
            "device": device,
            "static_shape": static_shape,
            "cache_dir": cache_dir,
            "project": os.environ.get("PHYSICALAI_WORKER_PROJECT"),
            "pgid": os.getpgid(0),
        }
        action_keys = ["x", "y"] if embodiment_tag == "bad_modalities" else ["x", "gripper"]
        return {
            "device": "CPU" if format == "openvino" else "cuda",
            "load_seconds": 0.1,
            "video_keys": ["image", "wrist_image"],
            "state_keys": ["x", "gripper"],
            "action_keys": action_keys,
            "video_horizon": 1,
            "state_horizon": 1,
            "load_args": self.load_args,
        }

    def predict(
        self,
        video: dict[str, np.ndarray],
        state: dict[str, np.ndarray],
        task: str,
        seed: int | None = None,
    ) -> dict:
        self.seeds.append(seed)
        seed_val = float(-1 if seed is None else seed)
        # Encode seed in x and reset count in gripper so host tests can verify both over PAI1.
        return {
            "actions": {
                "x": np.full((2, 1), seed_val, dtype=np.float32),
                "gripper": np.full((2, 1), float(self.resets), dtype=np.float32),
            },
            "latency_seconds": 0.01,
        }

    def reset(self) -> None:
        self.resets += 1
"""


def _write_artifact(
    root: Path,
    *,
    fmt: str = "native",
    embodiment_tag: str = "libero_sim",
    env_record: dict[str, Any] | None = None,
    backbone_override: bool = True,
) -> Path:
    model_dir = "openvino" if fmt == "openvino" else "model"
    (root / model_dir).mkdir(parents=True, exist_ok=True)
    default_env = environments.OPENVINO if fmt == "openvino" else environments.NATIVE
    descriptor = {
        "format_version": 1,
        "policy": "gr00t_n1d7",
        "format": fmt,
        "model_dir": model_dir,
        "embodiment_tag": embodiment_tag,
        "io": SPEC.to_dict(),
        "environment": env_record if env_record is not None else environments.provenance(default_env),
        "backbone_source": "Qwen/Qwen3-VL-2B-Instruct",
        "backbone_override": backbone_override,
    }
    (root / package.DESCRIPTOR_NAME).write_text(json.dumps(descriptor), encoding="utf-8")
    return root


def _standin_adapter_class(tmp_path: Path) -> type[runtime.Gr00tRuntimeAdapter]:
    worker_dir = tmp_path / "standin_worker"
    worker_dir.mkdir(exist_ok=True)
    (worker_dir / "gr00t_infer_worker.py").write_text(_STANDIN_INFER_WORKER, encoding="utf-8")

    class _StandInAdapter(runtime.Gr00tRuntimeAdapter):
        entrypoint = worker_dir

        def prepare_load(self, artifact: Path) -> LoadPlan:
            # Clear package verification only because the host test venv does not install `gr00t`.
            plan = super().prepare_load(artifact)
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

    return _StandInAdapter


def test_runtime_observations_become_gr00t_modalities() -> None:
    front = np.full((4, 5, 3), 7, dtype=np.uint8)
    wrist_chw = np.full((3, 4, 5), 0.5, dtype=np.float32)
    observation = split_observation(
        {
            "images": {"front": front},
            "observation.images.wrist": wrist_chw,
            "state": np.array([0.1, 0.2, 0.3], dtype=np.float64),
            "task": ["stack the cups"],
        },
        SPEC,
        video_batch_axis=True,
        single_camera_fallback=True,
    )
    assert observation["video"]["image"].shape == (1, 4, 5, 3)
    np.testing.assert_array_equal(observation["video"]["image"][0], front)
    assert observation["video"]["wrist_image"].dtype == np.uint8
    assert observation["video"]["wrist_image"].shape == (1, 4, 5, 3)
    assert int(observation["video"]["wrist_image"].max()) == 128
    np.testing.assert_allclose(observation["state"]["gripper"], [[0.2, 0.3]])
    assert observation["state"]["x"].dtype == np.float32
    assert observation["task"] == "stack the cups"


def test_a_single_camera_image_feeds_the_only_mapped_camera() -> None:
    spec = IoSpec(cameras={"image": "front"}, state=SPEC.state, action=SPEC.action)
    front = np.full((1, 4, 5, 3), 9, dtype=np.uint8)
    observation = split_observation(
        {"images": front, "state": np.zeros((1, 3)), "task": ["t"]},
        spec,
        video_batch_axis=True,
        single_camera_fallback=True,
    )
    np.testing.assert_array_equal(observation["video"]["image"], front)


@pytest.mark.parametrize(
    ("inputs", "error", "match"),
    [
        ({"images": {"front": np.zeros((2, 2, 3), np.uint8)}, "state": np.zeros(3), "task": "t"}, KeyError, "wrist"),
        ({"images": np.zeros((2, 2, 3), np.uint8), "state": np.zeros(3), "task": "t"}, KeyError, "front"),
        (
            {"images": {"front": np.zeros((2, 2, 3), np.uint8), "wrist": np.zeros((2, 2, 3), np.uint8)}, "task": "t"},
            KeyError,
            "state",
        ),
        (
            {
                "images": {"front": np.zeros((2, 2, 3), np.uint8), "wrist": np.zeros((2, 2, 3), np.uint8)},
                "state": np.zeros(2),
                "task": "t",
            },
            ValueError,
            "needs 3",
        ),
    ],
)
def test_incomplete_observations_are_rejected(inputs: dict, error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        split_observation(inputs, SPEC, video_batch_axis=True, single_camera_fallback=True)


def test_actions_are_flattened_by_their_modality_slices() -> None:
    chunk = pack_action_chunk(
        {"gripper": np.full((4, 1), 9.0, dtype=np.float32), "x": np.arange(4, dtype=np.float32)[:, None]},
        SPEC,
    )
    assert chunk.shape == (1, 4, 2)
    np.testing.assert_array_equal(chunk[0, :, 0], [0, 1, 2, 3])
    np.testing.assert_array_equal(chunk[0, :, 1], [9, 9, 9, 9])
    with pytest.raises(ValueError, match="expected"):
        pack_action_chunk({"x": np.zeros((4, 1)), "gripper": np.zeros((4, 2))}, SPEC)


def test_adapter_declarations_and_load_guard() -> None:
    assert issubclass(runtime.Gr00tRuntimeAdapter, IsolatedRuntimeAdapter)
    assert issubclass(runtime.Gr00tResetCallback, ResetCallback)
    assert runtime.Gr00tRuntimeAdapter.entrypoint == environments.WORKER_DIR
    assert runtime.Gr00tRuntimeAdapter.handler == "gr00t_infer_worker:InferenceServer"

    adapter = runtime.Gr00tRuntimeAdapter()
    assert adapter.input_names == []
    assert adapter.output_names == ["action"]
    assert adapter.default_device() == "auto"
    with pytest.raises(RuntimeError, match="not loaded"):
        adapter.predict({})


def test_standin_worker_lifecycle_seed_replay_and_reset_callback(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    artifact = _write_artifact(tmp_path / package.ARTIFACT_NAME)
    checkout = tmp_path / "checkout"
    adapter_cls = _standin_adapter_class(tmp_path)
    adapter = adapter_cls(interpreter=sys.executable, project=checkout, seed=10)

    try:
        with caplog.at_level(logging.WARNING):
            adapter.load(artifact)
        assert "development backbone source" in caplog.text
        assert adapter.model_info is not None
        load_args = adapter.model_info["load_args"]
        assert load_args["format"] == "native"
        assert load_args["path"] == str((artifact / "model").resolve())
        assert load_args["embodiment_tag"] == "libero_sim"
        assert load_args["project"] == str(checkout)
        assert load_args["pgid"] != os.getpgid(0)

        observation = {
            "images": {"front": np.zeros((2, 2, 3), np.uint8), "wrist": np.zeros((2, 2, 3), np.uint8)},
            "state": np.zeros(3, np.float32),
            "task": "stack the cups",
        }
        first = adapter.predict(observation)
        second = adapter.predict(observation)
        callback = runtime.Gr00tResetCallback()
        callback.on_load(SimpleNamespace(adapter=adapter))  # type: ignore[arg-type]
        callback.on_reset()
        after_reset = adapter.predict(observation)

        assert first["action"].shape == (1, 2, 2)
        np.testing.assert_array_equal(first["action"][0, :, 0], [10.0, 10.0])
        np.testing.assert_array_equal(second["action"][0, :, 0], [11.0, 11.0])
        np.testing.assert_array_equal(after_reset["action"][0, :, 0], [10.0, 10.0])
        np.testing.assert_array_equal(first["action"][0, :, 1], [0.0, 0.0])
        np.testing.assert_array_equal(after_reset["action"][0, :, 1], [1.0, 1.0])

        worker = adapter._worker
        assert worker is not None
        assert not worker.closed
    finally:
        adapter.close()
    assert worker.closed
    with pytest.raises(RuntimeError, match="not loaded"):
        adapter.predict(observation)


def test_modality_mismatch_closes_worker_atomically(tmp_path: Path) -> None:
    good = _write_artifact(tmp_path / "good.gr00t")
    bad = _write_artifact(tmp_path / "bad.gr00t", embodiment_tag="bad_modalities")
    adapter_cls = _standin_adapter_class(tmp_path)

    # First load failing leaves no active worker.
    fresh = adapter_cls(interpreter=sys.executable, project=tmp_path / "checkout")
    with pytest.raises(ValueError, match="action keys"):
        fresh.load(bad)
    assert fresh._worker is None
    assert fresh.descriptor is None

    # Failed reload preserves the previously loaded worker and descriptor.
    loaded = adapter_cls(interpreter=sys.executable, project=tmp_path / "checkout")
    try:
        loaded.load(good)
        previous_worker = loaded._worker
        with pytest.raises(ValueError, match="action keys"):
            loaded.load(bad)
        assert loaded._worker is previous_worker
        assert previous_worker is not None
        assert not previous_worker.closed
        assert loaded.descriptor is not None
        assert loaded.descriptor["embodiment_tag"] == "libero_sim"
    finally:
        loaded.close()


def test_openvino_compile_cache_is_kept_outside_the_package(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact = _write_artifact(tmp_path / package.ARTIFACT_NAME, fmt="openvino", backbone_override=False)
    monkeypatch.setenv("PHYSICALAI_GR00T_CACHE", str(tmp_path / "cache"))
    adapter_cls = _standin_adapter_class(tmp_path)

    adapter = adapter_cls(interpreter=sys.executable, project=tmp_path / "checkout")
    try:
        adapter.load(artifact)
        assert adapter.model_info is not None
        load_args = adapter.model_info["load_args"]
        cache_dir = Path(load_args["cache_dir"])
        assert load_args["format"] == "openvino"
        assert cache_dir.is_relative_to(tmp_path / "cache" / "openvino-cache")
        assert not cache_dir.is_relative_to(artifact)
        assert adapter.is_openvino
    finally:
        adapter.close()

    explicit = adapter_cls(
        interpreter=sys.executable,
        project=tmp_path / "checkout",
        cache_dir=tmp_path / "explicit",
    )
    try:
        explicit.load(artifact)
        assert explicit.model_info is not None
        assert explicit.model_info["load_args"]["cache_dir"] == str(tmp_path / "explicit")
    finally:
        explicit.close()


def test_packages_built_from_other_pins_are_refused_before_prepare(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact = _write_artifact(
        tmp_path / package.ARTIFACT_NAME,
        env_record={"name": "default", "key": "0" * 64},
    )
    monkeypatch.setattr(Environment, "prepare", pytest.fail)

    with pytest.raises(ValueError, match="different environment"):
        runtime.Gr00tRuntimeAdapter().load(artifact)


def test_legacy_pre_port_package_matches_environment_and_loads(tmp_path: Path) -> None:
    legacy_identity = {
        "format": 2,
        "framework": "gr00t",
        "name": "default",
        "python": "3.10",
        "extras": {"cu128": []},
        "source": environments.NATIVE.source.identity(),
    }
    legacy_key = hashlib.sha256(
        json.dumps(legacy_identity, sort_keys=True, separators=(",", ":")).encode("utf-8"),
    ).hexdigest()
    artifact = _write_artifact(
        tmp_path / package.ARTIFACT_NAME,
        env_record={"name": "default", "key": legacy_key},
    )
    adapter_cls = _standin_adapter_class(tmp_path)
    adapter = adapter_cls(interpreter=sys.executable, project=tmp_path / "checkout")
    try:
        adapter.load(artifact)
        assert adapter.descriptor is not None
    finally:
        adapter.close()


def test_user_managed_environment_still_requires_its_gr00t_checkout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact = _write_artifact(tmp_path / package.ARTIFACT_NAME)
    monkeypatch.delenv("PHYSICALAI_WORKER_PROJECT", raising=False)
    adapter = runtime.Gr00tRuntimeAdapter(interpreter="/opt/gr00t/bin/python")

    with pytest.raises(ValueError, match="Isaac-GR00T checkout"):
        adapter.load(artifact)
