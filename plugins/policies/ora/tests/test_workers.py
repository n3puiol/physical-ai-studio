# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for worker modules that need neither Ora nor its environment."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

from physicalai_ora_policy_plugin.runtime.descriptor import DecodeSettings

_WORKER_DIR = Path(__file__).resolve().parents[1] / "src" / "physicalai_ora_policy_plugin" / "worker"


@pytest.fixture
def workers(monkeypatch: pytest.MonkeyPatch) -> dict[str, ModuleType]:
    """Import worker modules the way ``isolate.Worker`` does.

    Returns:
        The imported worker modules by name.
    """
    monkeypatch.syspath_prepend(str(_WORKER_DIR))
    return {name: importlib.import_module(name) for name in ("ora_patches", "ora_turns", "ora_infer_worker")}


class _ScriptedBackend:
    """Answers turns from a list and records what it was asked."""

    def __init__(self, turns: ModuleType, script: list[str]) -> None:
        self._turns, self._script = turns, script
        self.asked: list[tuple[str | None, bool]] = []
        self.resets = 0

    def turn(self, _frames: Any, _state: Any, *, instruction: str | None, force_text: bool) -> Any:  # ruff: ignore[any-type]
        self.asked.append((instruction, force_text))
        answer = self._script.pop(0)
        if answer == "act":
            return self._turns.TurnResult(actions=np.zeros((5, 20), np.float32))
        return self._turns.TurnResult(text=answer, task_done=answer == "done")

    def reset(self) -> None:
        self.resets += 1


def _loop(workers: dict[str, ModuleType], script: list[str], max_text_turns: int = 4) -> tuple[Any, _ScriptedBackend]:
    backend = _ScriptedBackend(workers["ora_turns"], script)
    return workers["ora_turns"].TurnLoop(backend, max_text_turns, None), backend


def test_plans_first_then_acts_on_the_same_observation(workers: dict[str, ModuleType]) -> None:
    loop, backend = _loop(workers, ["plan", "act", "act", "new plan", "act"])
    first = loop.predict({}, np.zeros(20), "stack")
    assert first["text"] == ["plan"]
    assert first["actions"].shape == (5, 20)
    assert loop.predict({}, np.zeros(20), "stack")["text"] == []
    assert loop.predict({}, np.zeros(20), "unstack")["text"] == ["new plan"]
    assert backend.asked == [("stack", True), (None, False), (None, False), ("unstack", True), (None, False)]


def test_stops_asking_after_too_much_text(workers: dict[str, ModuleType]) -> None:
    loop, backend = _loop(workers, ["a", "b", "act"], max_text_turns=2)
    result = loop.predict({}, np.zeros(20), "stack")
    assert (result["actions"], result["text"], result["task_done"]) == (None, ["a", "b"], False)
    assert len(backend.asked) == 2


def test_finished_task_stays_finished_until_a_new_one(workers: dict[str, ModuleType]) -> None:
    loop, backend = _loop(workers, ["done", "plan", "act"])
    assert loop.predict({}, np.zeros(20), "stack")["task_done"]
    assert loop.predict({}, np.zeros(20), "stack")["task_done"]
    assert len(backend.asked) == 1
    assert backend.resets == 0
    result = loop.predict({}, np.zeros(20), "unstack")
    assert result["actions"] is not None
    assert backend.resets == 1
    assert backend.asked[1] == ("unstack", True)


def _pick_chunk(picker: Any, scores: np.ndarray) -> list[int]:  # ruff: ignore[any-type]
    codes: list[int] = []
    for _ in range(5):
        codes.append(picker.action(scores, codes))
    picker.finish_chunk(codes)
    return codes


def test_repeated_chunks_are_broken_up(workers: dict[str, ModuleType]) -> None:
    decode = DecodeSettings(action_temperature=0.0).to_dict()
    picker = workers["ora_turns"].TokenPicker(decode, 5)
    scores = np.zeros(4096)
    scores[7], scores[9] = 100.0, 90.0  # Far apart, so sampling at any temperature still picks 7.
    assert _pick_chunk(picker, scores) == [7, 7, 7, 7, 7]
    # The last token is changed first; changing it ends the exact repeat, so the guard stays there.
    assert _pick_chunk(picker, scores) == [7, 7, 7, 7, 9]
    assert picker.temperature == pytest.approx(0.1)
    # One position earlier now, where this chunk still matches the previous one.
    assert _pick_chunk(picker, scores) == [7, 7, 7, 9, 7]
    assert picker.temperature == pytest.approx(0.2)

    other = np.zeros(4096)
    other[11] = 100.0
    assert _pick_chunk(picker, other) == [11] * 5
    assert picker.temperature == pytest.approx(0.1)
    picker.reset()
    assert picker.temperature == pytest.approx(0.0)
    assert _pick_chunk(picker, scores) == [7, 7, 7, 7, 7]


def test_repeats_are_allowed_when_the_guard_is_off(workers: dict[str, ModuleType]) -> None:
    decode = DecodeSettings(action_temperature=0.0, prevent_repeats=False).to_dict()
    picker = workers["ora_turns"].TokenPicker(decode, 5)
    scores = np.eye(1, 4096, 7)[0]
    assert _pick_chunk(picker, scores) == _pick_chunk(picker, scores) == [7] * 5


def test_sampling_is_seeded_and_limited_to_top_k(workers: dict[str, ModuleType]) -> None:
    decode = DecodeSettings(action_temperature=1.0, action_top_k=3, prevent_repeats=False).to_dict()
    scores = np.array([0.0, 1.0, 1.1, 1.2] + [0.0] * 50)
    picker = workers["ora_turns"].TokenPicker(decode, 5, seed=3)
    first = [_pick_chunk(picker, scores) for _ in range(40)]
    picker.reset()
    assert [_pick_chunk(picker, scores) for _ in range(40)] == first
    assert {code for chunk in first for code in chunk[1:]} == {1, 2, 3}
    assert {chunk[0] for chunk in first} == {3}  # The first token is never sampled.


def test_jpeg_round_trip_keeps_shape_and_changes_little(workers: dict[str, ModuleType]) -> None:
    frame = np.tile(np.arange(0, 240, dtype=np.uint8)[:, None, None], (1, 64, 3))
    result = workers["ora_turns"].jpeg_round_trip(frame, 85)
    assert (result.shape, result.dtype) == (frame.shape, np.uint8)
    assert np.abs(result.astype(int) - frame).max() < 8


def test_inference_server_loads_predicts_and_resets(
    workers: dict[str, ModuleType],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded: list[Any] = []

    class _Backend(_ScriptedBackend):
        device, action_steps, action_start_offset, action_dim = "GPU", 5, 5, 20

        def __init__(self, path: Path, **options: Any) -> None:  # ruff: ignore[any-type]
            super().__init__(workers["ora_turns"], ["plan", "act"])
            loaded.extend([self, path, options])

    module = ModuleType("backend_openvino")
    module.OpenVinoBackend = _Backend  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "backend_openvino", module)
    monkeypatch.setattr(workers["ora_patches"], "add_checkout", loaded.append)
    monkeypatch.setattr(workers["ora_patches"], "guard_remote_code", lambda: loaded.append("guarded"))

    server = workers["ora_infer_worker"].InferenceServer()
    with pytest.raises(ValueError, match="Unknown Ora package format 'onnx'"):
        server.load("ctx", "onnx", "model", "embodiment", [], {}, 1)
    with pytest.raises(RuntimeError, match="Load an Ora package"):
        server.predict({}, np.zeros(20), "stack")
    assert not loaded

    decode = DecodeSettings(jpeg_quality=None).to_dict()
    info = server.load("ctx", "openvino", "model", "two arms", ["base"], decode, 9, device="gpu", seed=3)
    assert {**info, "load_seconds": 0} == {
        "device": "GPU",
        "load_seconds": 0,
        "action_steps": 5,
        "action_start_offset": 5,
        "action_dim": 20,
    }
    ctx, guarded, backend, path, options = loaded
    assert (ctx, guarded, path) == ("ctx", "guarded", Path("model"))
    assert options == {
        "embodiment": "two arms",
        "cameras": ["base"],
        "decode": decode,
        "context_tokens": 9,
        "device": "gpu",
        "seed": 3,
    }
    result = server.predict({}, np.zeros(20), "stack")
    assert (result["actions"].shape, result["text"], result["task_done"]) == ((5, 20), ["plan"], False)
    server.reset()
    assert backend.resets == 1


def test_worker_needs_the_ora_checkout(
    workers: dict[str, ModuleType],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    add_checkout = workers["ora_patches"].add_checkout
    for project in (None, tmp_path):
        with pytest.raises(RuntimeError, match="must name the Ora checkout"):
            add_checkout(SimpleNamespace(project=project))
    (tmp_path / "ora").mkdir()
    (tmp_path / "ora" / "__init__.py").touch()
    monkeypatch.setattr(sys, "path", [*sys.path])
    assert add_checkout(SimpleNamespace(project=str(tmp_path))) == tmp_path
    assert sys.path[-1] == str(tmp_path)


@pytest.mark.parametrize(
    "config",
    [
        {"arch_source": ".", "class_path": "os:system"},
        {"arch_source": ".", "tokenizers": [{"class_path": "evil.module:Config"}]},
        {"arch_source": "someone/else"},
        {},
    ],
)
def test_checkpoints_cannot_choose_imports(
    workers: dict[str, ModuleType],
    tmp_path: Path,
    config: dict[str, Any],
) -> None:
    (tmp_path / "ora_config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported Ora configuration"):
        workers["ora_patches"].load_policy(tmp_path, "embodiment")


def test_remote_code_is_refused(workers: dict[str, ModuleType], monkeypatch: pytest.MonkeyPatch) -> None:
    dynamic = pytest.importorskip("transformers.dynamic_module_utils")
    auto = importlib.import_module("transformers.models.auto.configuration_auto")
    for module in (dynamic, auto):
        # Restored after the test.
        monkeypatch.setattr(module, "get_class_from_dynamic_module", dynamic.get_class_from_dynamic_module)
    workers["ora_patches"].guard_remote_code()
    for module in (dynamic, auto):
        with pytest.raises(RuntimeError, match="disabled by Physical AI"):
            module.get_class_from_dynamic_module("x.Y", "repo")


def test_remote_code_guard_fails_closed(workers: dict[str, ModuleType], monkeypatch: pytest.MonkeyPatch) -> None:
    name = "transformers.dynamic_module_utils"
    monkeypatch.setitem(sys.modules, name, ModuleType(name))
    with pytest.raises(AttributeError, match="get_class_from_dynamic_module"):
        workers["ora_patches"].guard_remote_code()
