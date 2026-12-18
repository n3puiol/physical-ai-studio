# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for the shared turn core, the OpenVINO backend and the export worker, without a real model."""

from __future__ import annotations

import importlib
import xml.etree.ElementTree as ET  # ruff: ignore[suspicious-xml-etree-import]  # Reads only files made here.
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

from physicalai_ora_policy_plugin.runtime.descriptor import DecodeSettings

_WORKER_DIR = Path(__file__).resolve().parents[1] / "src" / "physicalai_ora_policy_plugin" / "worker"
# A tiny vocabulary: text, then eight action codes, then the "done" token.
_THINK, _END, _NEWLINE, _WORD, _ACTION, _DONE = 0, 1, 2, 3, 4, 12


@pytest.fixture
def workers(monkeypatch: pytest.MonkeyPatch) -> dict[str, ModuleType]:
    """Import worker modules the way ``isolate.Worker`` does.

    Returns:
        The imported worker modules by name.
    """
    monkeypatch.syspath_prepend(str(_WORKER_DIR))
    names = ("ora_turns", "backend_base", "backend_openvino", "ora_export_worker")
    return {name: importlib.import_module(name) for name in names}


def _scripted(base: ModuleType, turns: ModuleType, script: list[int]) -> Any:  # ruff: ignore[any-type]
    """Build a backend whose model picks the scripted tokens and logs what it is fed.

    Returns:
        The backend; ``fed`` holds ``(tokens, positions)`` per model call.
    """

    class Scripted(base.TokenBackend):  # type: ignore[name-defined]
        def __init__(self) -> None:
            self._torch, self._script = SimpleNamespace(inference_mode=nullcontext), list(script)
            self._think, self._end, self._newline, self._done = _THINK, _END, _NEWLINE, _DONE
            self._action_start, self._action_end, self._chunk_tokens = _ACTION, _DONE, 5
            self._context_tokens, self._max_text_tokens = 60, 10
            self._picker = turns.TokenPicker(DecodeSettings(action_temperature=0.0).to_dict(), 5)
            self._stats = SimpleNamespace(action=None)
            self._adapter = SimpleNamespace(
                _finalize_action=lambda tokens, *_args, **_options: SimpleNamespace(actions=np.array(tokens)),
                processor=SimpleNamespace(tokenizer=SimpleNamespace(decode=lambda tokens, **_options: str(tokens))),
            )
            self.fed: list[tuple[list[int], list[int]]] = []
            self.reset()

        @property
        def attention_tokens(self) -> int:
            return len(self.history)

        def _clear_history(self) -> None:
            self.history: list[int] = []
            self.kept: list[int] = []

        def _prepare(self, *_args: object) -> tuple[dict[str, Any], Any]:  # ruff: ignore[unused-self]
            return {"input_ids": [90, 91, 92]}, np.tile(np.arange(3), (3, 1))

        def _embed_prompt(self, input_ids: list[int]) -> list[int]:  # ruff: ignore[unused-self]
            return input_ids

        def _embed_tokens(self, tokens: tuple[int, ...]) -> list[int]:  # ruff: ignore[unused-self]
            return list(tokens)

        def _forward(self, embeddings: list[int], positions: np.ndarray) -> np.ndarray:
            self.fed.append((embeddings, positions[0].tolist()))
            self.history = [*self.history, *embeddings]
            scores = np.zeros(13, np.float32)
            if self._script and embeddings[-1] != _NEWLINE:
                scores[self._script.pop(0)] = 1.0
            return scores

        def _keep_turn(self) -> None:
            self.kept = self.history

        def _evict_turn(self) -> None:
            self.history = self.kept

    return Scripted()


def _turn(backend: Any, *, force_text: bool = False) -> Any:  # ruff: ignore[any-type]
    return backend.turn({}, np.zeros(20), instruction=None, force_text=force_text)


def test_text_turns_stay_and_action_turns_are_evicted(workers: dict[str, ModuleType]) -> None:
    codes = [_ACTION + code for code in (1, 2, 3, 4, 5)]
    # The route after the observation is forced to text, so the first scripted choice is ignored.
    backend = _scripted(workers["backend_base"], workers["ora_turns"], [_DONE, _WORD, _END, *codes, *codes[::-1]])
    assert _turn(backend, force_text=True).text == str([_THINK, _WORD])
    plan = [90, 91, 92, _THINK, _WORD, _END, _NEWLINE]
    assert backend.history == plan

    backend.fed.clear()
    assert _turn(backend).actions.tolist() == codes
    assert backend.history == plan
    # The observation starts after the plan, and the last code closes the turn in one step.
    assert backend.fed[0] == ([90, 91, 92], [7, 8, 9])
    assert backend.fed[1:] == [
        *(([code], [10 + slot]) for slot, code in enumerate(codes[:4])),
        ([codes[4], _END, _NEWLINE], [14, 15, 16]),
    ]

    backend.fed.clear()
    assert _turn(backend).actions.tolist() == codes[::-1]
    assert backend.fed[0][1] == [7, 8, 9]  # The evicted turn left no gap in the positions.


def test_task_done_and_full_history(workers: dict[str, ModuleType]) -> None:
    backend = _scripted(workers["backend_base"], workers["ora_turns"], [_DONE])
    result = _turn(backend)
    assert (result.task_done, result.actions) == (True, None)
    backend.history = [_WORD] * 50
    with pytest.raises(RuntimeError, match="Reset to start a new episode"):
        _turn(backend)
    backend.reset()
    assert backend.attention_tokens == 0


def test_history_leaves_room_for_the_longest_answer(workers: dict[str, ModuleType]) -> None:
    backend = _scripted(workers["backend_base"], workers["ora_turns"], [_ACTION] * 5)
    backend._max_text_tokens = 2  # Shorter than the five action tokens.
    backend.history = [_WORD] * 51
    with pytest.raises(RuntimeError, match="may need 61 tokens"):
        _turn(backend)
    backend.history = [_WORD] * 50
    assert _turn(backend).actions is not None


class _State:
    def __init__(self, name: str) -> None:
        self.name, self.value = name, np.zeros((1, 4, 0, 2))

    @property
    def state(self) -> Any:  # ruff: ignore[any-type]
        return SimpleNamespace(data=self.value)

    @state.setter
    def state(self, value: np.ndarray) -> None:
        self.value = value

    def reset(self) -> None:
        self.value = np.zeros((1, 4, 0, 2))


def test_eviction_restores_attention_states(workers: dict[str, ModuleType]) -> None:
    backend = workers["backend_openvino"].OpenVinoBackend.__new__(workers["backend_openvino"].OpenVinoBackend)
    key, value = _State("cache_params.past.key.0x"), _State("cache_params.past.value.0x")
    backend._ov = SimpleNamespace(Tensor=np.array)
    backend._model = SimpleNamespace(reset_state=lambda: [state.reset() for state in (key, value)])
    backend._attention = [key, value]
    backend._clear_history()

    def add(tokens: int) -> None:
        backend._tokens += tokens
        for state in backend._attention:
            state.value = np.concatenate([state.value, np.full((1, 4, tokens, 2), tokens)], axis=2)

    add(3)
    backend._evict_turn()  # Nothing kept yet.
    assert (backend.attention_tokens, key.value.shape[2]) == (0, 0)
    add(5)
    backend._keep_turn()
    for tokens in (7, 2):
        add(tokens)
        backend._evict_turn()
        assert backend.attention_tokens == 5
        assert np.array_equal(value.value, np.full((1, 4, 5, 2), 5))


def test_reference_eviction_matches_one_masked_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cache must act as if evicted turns were masked out of attention but still in the recurrent state."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers", minversion="5.15")
    monkeypatch.syspath_prepend(str(_WORKER_DIR))
    reference = importlib.import_module("backend_reference").ReferenceBackend
    config = transformers.Qwen3_5TextConfig(
        vocab_size=50,
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        layer_types=["linear_attention", "full_attention"] * 2,
        initializer_range=0.2,  # Large enough for attention to change the scores.
    )
    torch.manual_seed(0)
    model = transformers.Qwen3_5ForCausalLM(config).eval()
    backend = reference.__new__(reference)
    backend._torch, backend.device, backend._text_config, backend._attention_layers = torch, "cpu", config, [1, 3]
    backend._model = SimpleNamespace(model=SimpleNamespace(language_model=model.model), lm_head=model.lm_head)
    backend._clear_history()

    # Turns of (tokens, kept?): text, two actions, text, action. Each turn is fed in two steps.
    turns = [(5, True), (4, False), (3, False), (4, True), (4, False)]
    embeddings = torch.randn(1, sum(size for size, _ in turns), 32)
    positions, visible, scores = [], torch.zeros(20, 20, dtype=torch.bool), []
    start, kept = 0, []
    with torch.inference_mode():
        for size, keep in turns:
            turn = list(range(start, start + size))
            positions.append(np.tile(np.arange(len(kept), len(kept) + size), (3, 1)))
            scores += [
                backend._forward(embeddings[:, turn[part]], positions[-1][:, part])
                for part in (slice(0, 2), slice(2, size))
            ]
            for row in turn:
                visible[row, [*kept, *range(start, row + 1)]] = True
            start += size
            if keep:
                kept += turn
                backend._keep_turn()
            else:
                backend._evict_turn()
            assert backend.attention_tokens == len(kept)

        def single_pass(mask: Any) -> np.ndarray:  # ruff: ignore[any-type]
            hidden = model.model(
                inputs_embeds=embeddings,
                attention_mask={"full_attention": mask[None, None], "linear_attention": None},
                position_ids=torch.from_numpy(np.concatenate(positions, axis=1))[:, None],
                use_cache=False,
            ).last_hidden_state
            return model.lm_head(hidden)[0].numpy()

        ends = [1, 4, 6, 8, 10, 11, 13, 15, 17, 19]
        np.testing.assert_allclose(single_pass(visible)[ends], np.stack(scores), atol=1e-5)
        assert not np.allclose(single_pass(torch.ones_like(visible).tril())[ends], np.stack(scores), atol=0.1)


def test_position_interpolation(workers: dict[str, ModuleType]) -> None:
    interpolation = workers["backend_openvino"].interpolation
    table = np.arange(16.0)  # A 4 x 4 table whose value at (row, column) is 4 * row + column.
    indices, weights = interpolation(4, 4, 4)
    assert np.allclose((table[indices] * weights).sum(0), table)
    indices, weights = interpolation(2, 7, 4)
    expected = 4 * np.array([0.0, 3.0])[:, None] + np.linspace(0, 3, 7)
    assert np.allclose((table[indices] * weights).sum(0), expected.ravel(), atol=1e-6)


@pytest.mark.parametrize(
    ("devices", "requested", "expected"),
    [
        ({"CPU": "INTEGRATED"}, "auto", "CPU"),
        ({"CPU": "INTEGRATED", "GPU": "INTEGRATED"}, "auto", "GPU"),
        ({"CPU": "INTEGRATED", "GPU.0": "INTEGRATED", "GPU.1": "DISCRETE"}, "auto", "GPU.1"),
        ({"CPU": "INTEGRATED", "GPU.0": "INTEGRATED", "GPU.1": "DISCRETE"}, "xpu:0", "GPU.0"),
        ({"CPU": "INTEGRATED", "GPU": "INTEGRATED"}, "cpu", "CPU"),
    ],
)
def test_device_selection(
    workers: dict[str, ModuleType],
    devices: dict[str, str],
    requested: str,
    expected: str,
) -> None:
    core = SimpleNamespace(available_devices=list(devices), get_property=lambda name, _key: f"Type.{devices[name]}")
    assert workers["backend_openvino"].select_device(core, requested) == expected


def test_missing_device_is_reported(workers: dict[str, ModuleType]) -> None:
    core = SimpleNamespace(available_devices=["CPU"])
    for requested in ("gpu", "cuda:0", "xpu:1"):
        with pytest.raises(ValueError, match=r"available: \['CPU'\]"):
            workers["backend_openvino"].select_device(core, requested)


def test_gates_must_be_found_in_full_precision(workers: dict[str, ModuleType]) -> None:
    def model(precision: str) -> SimpleNamespace:
        names = {"layers.0/SoftPlus,layers.0/Add": "f32", "layers.1/SoftPlus": precision, "layers.0/MatMul": "f16"}
        infos = [
            {"originalLayersNames": SimpleNamespace(value=name), "runtimePrecision": SimpleNamespace(value=value)}
            for name, value in names.items()
        ]
        return SimpleNamespace(get_ops=lambda: [SimpleNamespace(get_rt_info=lambda info=info: info) for info in infos])

    check = workers["backend_openvino"].check_gate_precision
    for precision in ("f32", "u8"):
        check(model(precision), 2)
    for precision in ("f16", "bf16"):
        with pytest.raises(RuntimeError, match=f"in {precision} instead of f32"):
            check(model(precision), 2)
    with pytest.raises(RuntimeError, match="Found 2 of Ora's 3 decay gates"):
        check(model("f32"), 3)


def _write_graph(path: Path, kinds: dict[str, str], edges: list[tuple[str, str]]) -> None:
    root = ET.Element("net")
    layers, links = ET.SubElement(root, "layers"), ET.SubElement(root, "edges")
    for key, kind in kinds.items():
        layer = ET.SubElement(layers, "layer", {"id": key, "name": f"{kind}_{key}", "type": kind})
        ET.SubElement(layer, "data")
        ET.SubElement(layer, "output")
    for start, stop in edges:
        ET.SubElement(links, "edge", {"from-layer": start, "to-layer": stop})
    ET.ElementTree(root).write(path)


_GATE = {"0": "MatMul", "1": "Const", "2": "Add", "3": "SoftPlus", "4": "Multiply", "5": "Multiply", "6": "Transpose"}
_GATE_EDGES = [("0", "2"), ("1", "2"), ("2", "3"), ("3", "5"), ("4", "5"), ("5", "6"), ("1", "6"), ("6", "7")]


def test_only_the_gate_is_marked_fp32(workers: dict[str, ModuleType], tmp_path: Path) -> None:
    path = tmp_path / "model.xml"
    _write_graph(path, {**_GATE, "7": "Loop", "8": "Sigmoid"}, [*_GATE_EDGES, ("8", "7")])
    for _ in range(2):  # Marking twice changes nothing.
        assert workers["ora_export_worker"].keep_gates_in_fp32(path) == 1
        root = ET.parse(path).getroot()  # ruff: ignore[suspicious-xml-element-tree-usage]
        layers = root.findall("layers/layer")
        marks = {layer.attrib["id"]: layer.findall("rt_info/attribute") for layer in layers}
        assert {key for key, value in marks.items() if value} == {"2", "3", "4", "5", "6"}
        assert all(len(value) <= 1 for value in marks.values())
        assert [item.tag for item in layers[3]] == ["data", "rt_info", "output"]


@pytest.mark.parametrize(
    ("extra", "edges", "match"),
    [
        ({"7": "Loop", "8": "Loop"}, [], "one decay gate for each of the 2"),
        ({"7": "Loop", "8": "Result"}, [("3", "8")], "Unexpected use"),
    ],
)
def test_unexpected_graphs_are_refused(
    workers: dict[str, ModuleType],
    tmp_path: Path,
    extra: dict[str, str],
    edges: list[tuple[str, str]],
    match: str,
) -> None:
    path = tmp_path / "model.xml"
    _write_graph(path, {**_GATE, **extra}, [*_GATE_EDGES, *edges])
    with pytest.raises(RuntimeError, match=match):
        workers["ora_export_worker"].keep_gates_in_fp32(path)


def test_language_model_scores_the_last_token(workers: dict[str, ModuleType]) -> None:
    ov = pytest.importorskip("openvino")
    ops = pytest.importorskip("openvino.opset13")
    hidden = ops.parameter([-1, -1, 4], np.float32)
    weights = np.arange(12, dtype=np.float32).reshape(3, 4)
    logits = ops.matmul(hidden, weights, transpose_a=False, transpose_b=True)
    logits.output(0).set_names({"logits"})
    model = ov.Model([logits], [hidden])
    workers["ora_export_worker"].score_last_token(model)
    inputs = np.random.default_rng(0).random((1, 6, 4), dtype=np.float32)
    result = ov.Core().compile_model(model, "CPU")(inputs)[0]
    assert result.shape == (1, 1, 3)
    assert np.allclose(result[0, 0], inputs[0, -1] @ weights.T)
