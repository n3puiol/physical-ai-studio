# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""OpenVINO backend (prototype): environment pins, packaging, adapter dispatch and worker-side overrides.

None of these tests needs a GPU, OpenVINO, flux-action or the network. The end-to-end smoke test with real
exports lives in ``test_openvino_smoke.py`` (opt-in).
"""

from __future__ import annotations

import json
import sys
import tomllib
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from physicalai.inference import InferenceModel
from physicalai.isolate import environment_record

from physicalai_flux3_policy_plugin import engine, envs
from physicalai_flux3_policy_plugin.engine import packaging
from physicalai_flux3_policy_plugin.runtime.adapter import Flux3RuntimeAdapter
from physicalai_flux3_policy_plugin.runtime.descriptor import normalize_openvino_device

_OV_WORKER = Path(str(envs.OPENVINO_WORKER_DIR))
_PIN = "aea7863fbbbda1e282fa7bde2054e290bf09b3f8"


def _make_standalone(directory: Path, camera_keys: tuple[str, ...] = ("images.scene", "images.wrist")) -> Path:
    directory.mkdir(parents=True)
    config = {"action_dim": 6, "n_action_steps": 3, "camera_keys": list(camera_keys), "video_vae_id": "/vae"}
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (directory / "model.safetensors").write_bytes(b"fake")
    (directory / "manifest.json").write_text("{}", encoding="utf-8")
    return directory


def _fake_export(calls: list[dict[str, Any]]) -> Any:
    def run_job(env: object, entrypoint: object, method: str, **kwargs: Any) -> dict[str, Any]:
        calls.append({"env": env, "entrypoint": entrypoint, "method": method, **kwargs})
        out = Path(kwargs["kwargs"]["output_dir"])
        config = {"action_dim": 6, "camera_keys": ["images.scene", "images.wrist"], "video_vae_id": "/vae"}
        (out / "config.json").write_text(json.dumps(config), encoding="utf-8")
        (out / "openvino.json").write_text("{}", encoding="utf-8")
        (out / "dit_step.xml").write_text("<net/>", encoding="utf-8")
        return {"shapes": {"text_length": 320}, "verification": {"chunk": {}}, "versions": {"openvino": "x"}}

    return run_job


def _openvino_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(packaging, "run_job", _fake_export([]))
    standalone = _make_standalone(tmp_path / "standalone")
    return engine.Flux3Engine.export(standalone, tmp_path / "pkg", backend="openvino", frame_hw=(160, 160))


class _FakeWorker:
    def __init__(self, log: list[tuple[str, dict[str, Any]]]) -> None:
        self.log = log
        self.closed = False

    def call(self, method: str, **kwargs: Any) -> Any:
        self.log.append((method, kwargs))
        if method == "load":
            return {"camera_order": ["images.scene", "images.wrist"], "action_dim": 6, "device": kwargs["device"]}
        if method == "predict":
            return {"action": np.full((1, 1, 6), 0.5, dtype=np.float32)}
        return None

    def close(self) -> None:
        self.closed = True


class _FakeEnv:
    def __init__(self) -> None:
        self.spawned: list[tuple[object, dict[str, Any]]] = []
        self.log: list[tuple[str, dict[str, Any]]] = []

    def worker(self, entrypoint: object, **kwargs: Any) -> _FakeWorker:
        self.spawned.append((entrypoint, kwargs))
        return _FakeWorker(self.log)


# ------------------------------------------------------------------------------------- environment
def test_openvino_environment_pins_the_same_flux_action_without_natten_or_cuda() -> None:
    assert envs.OPENVINO_ENV.name == "openvino"
    assert envs.OPENVINO_ENV.accelerators == ("cpu",)
    assert envs.OPENVINO_ENV.package == "flux-action"
    env_dir = Path(str(envs.OPENVINO_ENV.source.path))
    assert env_dir.parts[-2:] == ("envs", "openvino")
    lock = tomllib.loads((env_dir / "uv.lock").read_text(encoding="utf-8"))
    packages = {package["name"]: package for package in lock["package"]}
    assert packages["flux-action"]["source"]["git"].endswith(f"#{_PIN}")
    assert packages["openvino"]["version"] == "2026.5.1"
    assert "nncf" in packages
    assert packages["torch"]["version"].endswith("+cpu")
    assert "natten" not in packages
    assert not any(name.startswith("nvidia-") for name in packages)
    assert _OV_WORKER.is_dir()
    assert {path.name for path in _OV_WORKER.glob("*.py")} == {
        "flux3_ov_export.py",
        "flux3_ov_infer.py",
        "flux3_ov_model.py",
        "flux3_ov_overrides.py",
        "flux3_ov_precision.py",
        "flux3_ov_weights.py",
    }


def test_engine_advertises_openvino_export() -> None:
    assert "openvino" in engine.Flux3Engine.capabilities("flux3_action").export_formats


# --------------------------------------------------------------------------------------- packaging
def test_openvino_export_runs_the_openvino_worker_and_writes_the_descriptor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(packaging, "run_job", _fake_export(calls))
    standalone = _make_standalone(tmp_path / "standalone")
    pkg = engine.Flux3Engine.export(
        standalone,
        tmp_path / "pkg",
        backend="openvino",
        frame_hw=(160, 160),
        weights="int4_sym",
        sampler={"num_inference_steps": 2},
        text_encoder_id="/qwen",
    )

    (call,) = calls
    assert call["env"] is envs.OPENVINO_ENV
    assert call["entrypoint"] == envs.OPENVINO_WORKER_DIR
    assert call["method"] == "export"
    assert call["handler"] == "flux3_ov_export"
    assert call["accelerator"] == "cpu"
    kwargs = call["kwargs"]
    assert kwargs["model_dir"] == str(standalone.resolve())
    assert "checkpoint" not in kwargs
    assert kwargs["frame_hw"] == [160, 160]
    assert kwargs["weights"] == "int4_sym"
    assert kwargs["vae_weights"] == "fp16"
    assert kwargs["verify"] is True
    assert kwargs["sampler"]["num_inference_steps"] == 2

    artifact = pkg / "flux3_action.flux3"
    descriptor = json.loads((artifact / "package.json").read_text(encoding="utf-8"))
    assert descriptor["format"] == "openvino"
    assert descriptor["model_dir"] == "openvino"
    assert descriptor["environment"] == environment_record(envs.OPENVINO_ENV, accelerator="cpu")
    assert descriptor["cameras"] == {"images.scene": "scene", "images.wrist": "wrist"}
    assert descriptor["sampler"]["num_inference_steps"] == 2
    assert descriptor["text_encoder_id"] == "/qwen"
    assert descriptor["export"]["weights"] == "int4_sym"
    assert descriptor["export"]["video_vae_id"] == "/vae"
    assert descriptor["export"]["shapes"] == {"text_length": 320}
    assert not (artifact / "model").exists()
    manifest = json.loads((pkg / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["model"]["artifacts"] == {"flux3": "flux3_action.flux3"}


def test_openvino_export_of_a_training_checkpoint_converts_it_in_the_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(packaging, "run_job", _fake_export(calls))
    step = tmp_path / "run" / "step-10"
    step.mkdir(parents=True)
    (step / "COMPLETE").write_text("", encoding="utf-8")
    engine.Flux3Engine.export(
        tmp_path / "run",
        tmp_path / "pkg",
        backend="openvino",
        frame_hw=(256, 256),
        cameras={"scene": "top", "wrist": "wrist"},
        dtype="float32",
    )
    kwargs = calls[0]["kwargs"]
    assert kwargs["checkpoint"] == str(step.resolve())
    assert kwargs["checkpoint_dtype"] == "float32"
    assert "model_dir" not in kwargs


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"weights": "int3"}, "DiT weights"),
        ({"vae_weights": "int4_sym"}, "VAE weights"),
        ({"compile_vae": True}, "options"),
        ({"dtype": "float16"}, "dtype"),
    ],
)
def test_openvino_export_rejects_bad_options_before_running_the_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, options: dict[str, Any], error: str
) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        pytest.fail("the worker must not start")

    monkeypatch.setattr(packaging, "run_job", fail)
    standalone = _make_standalone(tmp_path / "standalone")
    with pytest.raises(ValueError, match=error):
        engine.Flux3Engine.export(standalone, tmp_path / "pkg", backend="openvino", frame_hw=(1, 1), **options)
    with pytest.raises(ValueError, match="native or openvino"):
        engine.Flux3Engine.export(standalone, tmp_path / "pkg", backend="onnx", frame_hw=(1, 1))


# ------------------------------------------------------------------------------------------ adapter
@pytest.mark.parametrize(
    ("device", "expected"),
    [
        ("auto", "auto"),
        ("cpu", "CPU"),
        ("CPU", "CPU"),
        ("gpu", "GPU"),
        ("GPU.1", "GPU.1"),
        ("xpu", "GPU"),
        ("xpu:2", "GPU.2"),
    ],
)
def test_normalize_openvino_device(device: str, expected: str) -> None:
    assert normalize_openvino_device(device) == expected


@pytest.mark.parametrize("device", ["cuda", "cuda:0", "mps", "GPU.x", "CPU.0", "NPU"])
def test_normalize_openvino_device_rejects_non_openvino_devices(device: str) -> None:
    with pytest.raises(ValueError, match="OpenVINO devices"):
        normalize_openvino_device(device)


def test_adapter_runs_openvino_packages_in_the_openvino_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    artifact = _openvino_package(tmp_path, monkeypatch) / "flux3_action.flux3"
    env = _FakeEnv()
    adapter = Flux3RuntimeAdapter(
        device="xpu:1",
        seed=3,
        env_override=env,  # type: ignore[arg-type]
        cache_dir=tmp_path / "cache",
        activations_scale_factor=8,
        text_encoder_id="/local/qwen",
    )
    adapter.load(artifact)

    ((entrypoint, spawn),) = env.spawned
    assert entrypoint == envs.OPENVINO_WORKER_DIR
    assert spawn["handler"] == "flux3_ov_infer:InferenceServer"
    assert spawn["accelerator"] == "cpu"
    method, load = env.log[0]
    assert method == "load"
    assert load["model_dir"] == str((artifact / "openvino").resolve())
    assert load["device"] == "GPU.1"
    assert load["seed"] == 3
    assert load["cache_dir"] == str((tmp_path / "cache").resolve())
    assert load["activations_scale_factor"] == pytest.approx(8.0)
    assert load["inference_precision"] is None
    assert load["text_encoder_id"] == "/local/qwen"
    assert load["frame_hw"] == [160, 160]
    assert adapter.model["device"] == "GPU.1"

    out = adapter.predict({
        "images": {"scene": np.zeros((8, 8, 3), np.uint8), "wrist": np.zeros((8, 8, 3), np.uint8)},
        "state": np.zeros(6, np.float32),
        "task": "pick",
    })
    assert out["action"].shape == (1, 1, 6)
    adapter.close()


def test_adapter_default_openvino_cache_is_outside_the_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    artifact = _openvino_package(tmp_path, monkeypatch) / "flux3_action.flux3"
    monkeypatch.setenv("PHYSICALAI_FLUX3_CACHE", str(tmp_path / "cache-root"))
    env = _FakeEnv()
    Flux3RuntimeAdapter(env_override=env).load(artifact)  # type: ignore[arg-type]
    load = env.log[0][1]
    assert load["device"] == "auto"  # the worker picks GPU when OpenVINO sees one, else CPU
    assert Path(load["cache_dir"]).parent == tmp_path / "cache-root" / "openvino-cache"


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"device": "cuda"}, "OpenVINO devices"),
        ({"video_vae_id": "/vae"}, "video_vae_id"),
        ({"compile": True}, "compile"),
    ],
)
def test_adapter_rejects_native_only_settings_for_openvino_packages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kwargs: dict[str, Any], error: str
) -> None:
    artifact = _openvino_package(tmp_path, monkeypatch) / "flux3_action.flux3"
    env = _FakeEnv()
    with pytest.raises(ValueError, match=error):
        Flux3RuntimeAdapter(env_override=env, **kwargs).load(artifact)  # type: ignore[arg-type]
    assert not env.spawned


def test_adapter_validates_openvino_options_and_package_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match="inference_precision"):
        Flux3RuntimeAdapter(inference_precision="int8")
    with pytest.raises(ValueError, match="activations_scale_factor"):
        Flux3RuntimeAdapter(activations_scale_factor=0)

    artifact = _openvino_package(tmp_path, monkeypatch) / "flux3_action.flux3"
    package_json = artifact / "package.json"
    descriptor = json.loads(package_json.read_text(encoding="utf-8"))
    # An OpenVINO package that claims the native environment is refused before any worker starts.
    native = {**descriptor, "environment": environment_record(envs.ENV, accelerator="cuda")}
    package_json.write_text(json.dumps(native), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        Flux3RuntimeAdapter(device="CPU").load(artifact)
    package_json.write_text(json.dumps({**descriptor, "format": "onnx"}), encoding="utf-8")
    with pytest.raises(ValueError, match="format"):
        Flux3RuntimeAdapter(device="CPU").load(artifact)


def test_inference_model_passes_auto_through_for_openvino_packages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pkg = _openvino_package(tmp_path, monkeypatch)
    env = _FakeEnv()
    with InferenceModel(pkg, env_override=env) as model:
        assert model.device == "auto"
        action = model.select_action({
            "images": {"scene": np.zeros((8, 8, 3), np.uint8), "wrist": np.zeros((8, 8, 3), np.uint8)},
            "state": np.zeros(6, np.float32),
            "task": "pick",
        })
    assert action.shape == (6,)
    assert env.log[0][1]["device"] == "auto"


# -------------------------------------------------------------------------------- worker overrides
@pytest.fixture
def overrides(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    monkeypatch.syspath_prepend(str(_OV_WORKER))
    monkeypatch.delitem(sys.modules, "flux3_ov_overrides", raising=False)
    import flux3_ov_overrides

    return flux3_ov_overrides


def _windowed_reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, kernel: tuple[int, ...], causal: tuple[bool, ...]
) -> torch.Tensor:
    """Loop-per-query NATTEN semantics: windows clamp inward at borders; causal axes look back only."""
    spatial = q.shape[1:-2]
    out = torch.empty_like(q)
    for index in np.ndindex(*spatial):
        ranges = []
        for axis, position in enumerate(index):
            size, width = spatial[axis], kernel[axis]
            if causal[axis]:
                ranges.append(range(max(0, position - width + 1), position + 1))
            else:
                start = min(max(position - width // 2, 0), size - width)
                ranges.append(range(start, start + width))
        neighbors = [tuple(item) for item in np.array(np.meshgrid(*ranges, indexing="ij")).reshape(len(spatial), -1).T]
        keys = torch.stack([k[(0, *n)] for n in neighbors])  # (n, heads, d)
        values = torch.stack([v[(0, *n)] for n in neighbors])
        scores = torch.einsum("hd,nhd->hn", q[(0, *index)], keys) * q.shape[-1] ** -0.5
        out[(0, *index)] = torch.einsum("hn,nhd->hd", scores.softmax(-1), values)
    return out


@pytest.mark.parametrize(
    ("shape", "kernel", "causal"),
    [
        ((1, 7, 9, 2, 8), (5, 5), (False, False)),
        ((1, 5, 6, 1, 4), (5, 3), (False, False)),
        ((1, 6, 5, 5, 2, 4), (5, 5, 5), (True, False, False)),
    ],
)
def test_neighborhood_attention_matches_natten_window_semantics(
    overrides: types.ModuleType, shape: tuple[int, ...], kernel: tuple[int, ...], causal: tuple[bool, ...]
) -> None:
    generator = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(*shape, generator=generator, dtype=torch.float64) for _ in range(3))
    got = overrides.neighborhood_attention(q.float(), k.float(), v.float(), kernel, list(causal))
    want = _windowed_reference(q, k, v, kernel, causal)
    assert torch.allclose(got.double(), want, atol=1e-5)


def test_neighborhood_attention_with_a_whole_input_window_is_dense_attention(overrides: types.ModuleType) -> None:
    generator = torch.Generator().manual_seed(1)
    q, k, v = (torch.randn(2, 5, 7, 3, 16, generator=generator) for _ in range(3))
    got = overrides.na2d(q, k, v, kernel_size=[5, 7], attention_kwargs={"backend": "ignored"})
    flat = [t.reshape(2, 35, 3, 16).transpose(1, 2) for t in (q, k, v)]
    want = torch.nn.functional.scaled_dot_product_attention(*flat).transpose(1, 2).reshape(q.shape)
    assert torch.allclose(got, want, atol=1e-5)


def test_neighborhood_attention_rejects_kernels_larger_than_the_input(overrides: types.ModuleType) -> None:
    q = torch.zeros(1, 4, 8, 1, 4)
    with pytest.raises(ValueError, match="larger than the input"):
        overrides.na2d(q, q, q, kernel_size=[5, 5])


def test_natten_stub_registers_drop_in_functions(overrides: types.ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("natten", "natten.functional", "natten.backends"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    overrides._install_natten_stub()
    from natten import backends, functional

    assert functional.na2d is overrides.na2d
    assert functional.na3d is overrides.na3d
    assert backends.can_run_cutlass_fna(None, None, None) is False


def test_rope_passthrough_returns_its_input(overrides: types.ModuleType) -> None:
    table = torch.randn(1, 1, 3, 8, 2, 2)
    assert overrides.RopePassthrough()(table) is table


@pytest.fixture
def infer_worker(monkeypatch: pytest.MonkeyPatch, overrides: types.ModuleType) -> types.ModuleType:
    monkeypatch.setitem(sys.modules, "flux3_ov_model", types.ModuleType("flux3_ov_model"))  # needs flux-action
    monkeypatch.delitem(sys.modules, "flux3_ov_infer", raising=False)
    import flux3_ov_infer

    return flux3_ov_infer


@pytest.mark.parametrize(
    ("requested", "available", "expected"),
    [
        ("auto", ["CPU", "GPU"], "GPU"),
        ("auto", ["CPU", "GPU.0", "GPU.1"], "GPU"),
        ("auto", ["CPU"], "CPU"),
        ("GPU.1", ["CPU", "GPU.0", "GPU.1"], "GPU.1"),
        ("GPU.0", ["CPU", "GPU"], "GPU.0"),
        ("xpu:1", ["CPU", "GPU.0", "GPU.1"], "GPU.1"),
        ("cpu", ["CPU"], "CPU"),
    ],
)
def test_worker_resolves_openvino_devices(
    infer_worker: types.ModuleType, requested: str, available: list[str], expected: str
) -> None:
    assert infer_worker.resolve_device(requested, available) == expected


def test_worker_rejects_devices_openvino_does_not_report(infer_worker: types.ModuleType) -> None:
    with pytest.raises(ValueError, match="not available"):
        infer_worker.resolve_device("GPU", ["CPU"])
    with pytest.raises(ValueError, match="Unsupported"):
        infer_worker.resolve_device("cuda", ["CPU"])


def test_worker_compile_config_defaults_and_overflow_guard(infer_worker: types.ModuleType) -> None:
    assert infer_worker.compile_config("GPU") == {"INFERENCE_PRECISION_HINT": "f16"}
    assert infer_worker.compile_config("GPU.1") == {"INFERENCE_PRECISION_HINT": "f16"}
    assert infer_worker.compile_config("CPU") == {"INFERENCE_PRECISION_HINT": "f32"}
    assert infer_worker.compile_config("GPU", inference_precision="f32", activations_scale_factor=8) == {
        "INFERENCE_PRECISION_HINT": "f32",
        "ACTIVATIONS_SCALE_FACTOR": 8.0,
    }
    with pytest.raises(ValueError, match="precision"):
        infer_worker.compile_config("GPU", inference_precision="int8")


# ------------------------------------------------------------------------------- export weight stages
@pytest.fixture
def weights_io(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    monkeypatch.syspath_prepend(str(_OV_WORKER))
    monkeypatch.delitem(sys.modules, "flux3_ov_weights", raising=False)
    import flux3_ov_weights

    return flux3_ov_weights


def _prepared_names(depth: int = 2, joint_depth: int = 3) -> list[str]:
    """Parameter names of upstream's packed ``BF16InferenceDiT`` (streams video, video_cond, action, action_cond)."""
    streams = ("action", "action_cond", "video", "video_cond")
    block = ("in_proj_weight", "attn_out.weight", "mlp_out.weight", "norm.query_norm.scale", "norm.key_norm.scale")
    names = [f"emb_in.{name}.weight" for name in streams]
    names += [
        "txt_in.weight",
        *(f"{mlp}.{layer}.weight" for mlp in ("time_in", "vector_in") for layer in ("in_layer", "out_layer")),
    ]
    names += [
        f"{group}.{name}.lin.weight"
        for group in ("early_stream_modulations", "single_stream_modulations")
        for name in (*streams, "txt")
    ]
    names += [
        f"content_mode_blocks.{name}.{index}.{part}" for name in streams for index in range(depth) for part in block
    ]
    names += [f"txt_mode_blocks.{index}.{part}" for index in range(depth) for part in block]
    names += [f"single_blocks.{index}.{part}" for index in range(joint_depth) for part in block]
    names += [
        f"final_layer.{name}.{part}"
        for name in ("action", "video")
        for part in ("linear.weight", "adaLN_modulation.1.weight")
    ]
    return names


def test_graph_parameters_split_the_prepared_dit_between_the_three_graphs(weights_io: types.ModuleType) -> None:
    names = _prepared_names()
    selected = {
        graph: set(weights_io.graph_parameters(names, graph, "action"))
        for graph in ("dit_text", "dit_observation", "dit_step")
    }

    assert set().union(*selected.values()) == set(names)
    # Only the timestep embedder is read by two graphs (the text graph embeds timestep 0).
    assert selected["dit_text"] & selected["dit_step"] == {name for name in names if name.startswith("time_in.")}
    assert not selected["dit_text"] & selected["dit_observation"]
    assert not selected["dit_observation"] & selected["dit_step"]
    assert "content_mode_blocks.video_cond.1.in_proj_weight" in selected["dit_observation"]
    assert "content_mode_blocks.video.1.in_proj_weight" in selected["dit_step"]
    assert "early_stream_modulations.action_cond.lin.weight" in selected["dit_text"]
    assert "early_stream_modulations.action.lin.weight" in selected["dit_step"]
    # Stream names are matched whole: "action" does not select the "action_cond" stream.
    assert not any("action_cond" in name for name in selected["dit_step"])
    with pytest.raises(ValueError, match="not a DiT graph"):
        weights_io.graph_prefixes("vae_encoder", "action")


def test_storage_dtype_keeps_the_checkpoint_precision_for_compressed_formats(weights_io: types.ModuleType) -> None:
    assert weights_io.storage_dtype("int8_asym", torch.bfloat16) == torch.bfloat16
    assert weights_io.storage_dtype("int4_sym", torch.float32) == torch.float32
    assert weights_io.storage_dtype("fp16", torch.bfloat16) == torch.float16
    assert weights_io.storage_dtype("fp32", torch.bfloat16) == torch.float32


def test_parameter_dtype_keeps_scales_and_non_matmul_weights_in_float32(weights_io: types.ModuleType) -> None:
    half = torch.bfloat16
    assert weights_io.parameter_dtype("single_blocks.0.in_proj_weight", (21504, 3072), half) == half
    assert weights_io.parameter_dtype("single_blocks.0.norm.query_norm.scale", (128,), half) == torch.float32
    assert weights_io.parameter_dtype("time_in.in_layer.weight", (3072, 256), half) == torch.float32
    final = "final_layer.video.adaLN_modulation.1.weight"
    assert weights_io.parameter_dtype(final, (6144, 3072), half) == torch.float32
    assert weights_io.parameter_dtype("final_layer.video.linear.weight", (96, 3072), half) == half


class _Block(torch.nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.q_proj = torch.nn.Linear(width, width, bias=False)
        self.k_proj = torch.nn.Linear(width, width, bias=False)
        self.v_proj = torch.nn.Linear(width, width, bias=False)
        self.mlp_in = torch.nn.Linear(width, 2 * width, bias=False)
        self.scale = torch.nn.Parameter(torch.ones(width))

    def pack(self) -> None:  # as upstream pack_input_projection
        packed = torch.cat((self.q_proj.weight, self.k_proj.weight, self.v_proj.weight, self.mlp_in.weight))
        self.in_proj_weight = torch.nn.Parameter(packed, requires_grad=False)
        del self.q_proj, self.k_proj, self.v_proj, self.mlp_in

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(x * self.scale, self.in_proj_weight)


class _Toy(torch.nn.Module):
    def __init__(self, width: int = 8) -> None:
        super().__init__()
        self.emb_in = torch.nn.ModuleDict({"video": torch.nn.Linear(3, width, bias=False)})
        self.blocks = torch.nn.ModuleList(_Block(width) for _ in range(2))


def _toy_checkpoint(path: Path, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    from safetensors.torch import save_file

    torch.manual_seed(0)
    state = {key: value.to(dtype) for key, value in _Toy().state_dict().items()}
    for key, value in state.items():
        state[key] = value + 0.01 * torch.randn_like(value.float()).to(dtype)  # scales differ from 1
    save_file({f"dit.{key}": value for key, value in state.items()} | {"dit.step": torch.tensor([3])}, str(path))
    return state


def test_checkpoint_weights_read_packed_projections_at_the_requested_dtype(
    weights_io: types.ModuleType, tmp_path: Path
) -> None:
    state = _toy_checkpoint(tmp_path / "model.safetensors", torch.bfloat16)
    weights = weights_io.CheckpointWeights(tmp_path / "model.safetensors")

    assert weights.dtype() == torch.bfloat16  # integer tensors are ignored
    assert weights.in_channels() == {"video": 3}
    assert "blocks.0.q_proj.weight" in weights.keys()
    packed = weights.tensor("blocks.1.in_proj_weight", torch.bfloat16)
    parts = [state[f"blocks.1.{name}.weight"] for name in ("q_proj", "k_proj", "v_proj", "mlp_in")]
    assert torch.equal(packed, torch.cat(parts))
    assert weights.tensor("blocks.1.scale", torch.float16).dtype == torch.float16


def test_weight_slots_load_upcast_and_free_per_graph(weights_io: types.ModuleType, tmp_path: Path) -> None:
    state = _toy_checkpoint(tmp_path / "model.safetensors", torch.bfloat16)
    weights = weights_io.CheckpointWeights(tmp_path / "model.safetensors")
    with torch.device("meta"):
        model = _Toy()
    for block in model.blocks:
        block.pack()
    slots = weights_io.WeightSlots(model)

    assert set(slots.names) == {
        "emb_in.video.weight",
        *(f"blocks.{i}.{p}" for i in (0, 1) for p in ("scale", "in_proj_weight")),
    }
    assert slots.loaded_bytes() == 0
    assert not any(param.is_meta for param in model.parameters())
    slots.load(weights, ["blocks.0.in_proj_weight", "blocks.0.scale"], torch.bfloat16)
    assert slots.loaded_bytes() == 5 * 8 * 8 * 2 + 8 * 4  # bfloat16 matrix, float32 scale, nothing else

    x = torch.randn(2, 8)
    expected = torch.nn.functional.linear(
        x * state["blocks.0.scale"].float(),
        torch.cat([state[f"blocks.0.{name}.weight"] for name in ("q_proj", "k_proj", "v_proj", "mlp_in")]).float(),
    )
    with torch.no_grad():
        got = model.blocks[0](x)
    assert got.dtype == torch.float32  # computed in float32 from bfloat16 storage
    torch.testing.assert_close(got, expected)
    with pytest.raises(RuntimeError, match=r"blocks\.1\.scale.*does not load it"):
        model.blocks[1](x)

    slots.unload(["blocks.0.in_proj_weight"])
    assert slots.loaded_bytes() == 8 * 4
    slots.unload()
    assert slots.loaded_bytes() == 0


def test_weight_slots_reject_checkpoint_shape_mismatches(weights_io: types.ModuleType, tmp_path: Path) -> None:
    _toy_checkpoint(tmp_path / "model.safetensors", torch.float32)
    weights = weights_io.CheckpointWeights(tmp_path / "model.safetensors")
    with torch.device("meta"):
        model = _Toy(width=4)  # narrower than the checkpoint
    for block in model.blocks:
        block.pack()
    slots = weights_io.WeightSlots(model)
    with pytest.raises(ValueError, match="checkpoint shape"):
        slots.load(weights, ["blocks.0.scale"], torch.float32)


def test_replay_returns_recorded_outputs_in_order(weights_io: types.ModuleType) -> None:
    first, second = {"x": torch.zeros(1)}, {"x": torch.ones(1)}
    run = weights_io.replay({"dit_text": [first, second]}, "dit_text")
    assert run({}) is first
    assert run({}) is second
    with pytest.raises(RuntimeError, match="more often"):
        run({})


def test_worker_reports_its_resident_memory(infer_worker: types.ModuleType) -> None:
    report = infer_worker.InferenceServer().memory(None)
    if Path("/proc/self/status").is_file():
        assert 0 < report["rss_gb"] <= report["peak_rss_gb"]


def test_worker_times_wrapped_calls_with_any_arguments(infer_worker: types.ModuleType) -> None:
    server = infer_worker.InferenceServer()
    timed = server._timed("text_encoder", lambda caption, **kwargs: (caption, kwargs))
    assert timed("pick", fixed_length=320) == ("pick", {"fixed_length": 320})
    assert server.timings(None)["text_encoder"]["calls"] == 1


# ------------------------------------------------------------------------------- float16 overflow guard
def test_residual_stream_ops_are_kept_float32_after_saving(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    ov = pytest.importorskip("openvino")
    from openvino import opset13 as ops

    monkeypatch.syspath_prepend(str(_OV_WORKER))
    monkeypatch.delitem(sys.modules, "flux3_ov_precision", raising=False)
    import flux3_ov_precision

    hidden = 8
    rng = np.random.default_rng(0)
    x = ops.parameter([1, 4, hidden], np.float32, name="x")
    gate = ops.parameter([1, 1, hidden], np.float32, name="gate")
    stream = x
    for block in range(2):  # pre-norm blocks: x + gate * linear((1 + scale) * norm(x))
        normalized = ops.mvn(stream, np.array([-1]), True, 1e-6, "inside_sqrt")
        modulated = ops.multiply(normalized, ops.constant(rng.random((1, 1, hidden), dtype=np.float32)))
        modulated.set_friendly_name(f"modulated{block}")
        projected = ops.matmul(modulated, ops.constant(rng.random((hidden, hidden), dtype=np.float32)), False, False)
        projected.set_friendly_name(f"projected{block}")
        gated = ops.multiply(gate, projected)
        gated.set_friendly_name(f"gated{block}")
        stream = ops.add(stream, gated)
        stream.set_friendly_name(f"residual{block}")
    model = ov.Model([ops.result(stream)], [x, gate])

    assert flux3_ov_precision.keep_residual_stream_f32(model, hidden) == 6  # 2 norms, 2 adds, 2 gates
    ov.save_model(model, tmp_path / "toy.xml")
    keep = {
        op.get_friendly_name()
        for op in ov.Core().read_model(tmp_path / "toy.xml").get_ordered_ops()
        if "DisablePrecisionConversion_0" in op.get_rt_info()
    }
    assert {"residual0", "residual1", "gated0", "gated1"} <= keep
    assert not keep & {"modulated0", "modulated1", "projected0", "projected1"}  # matmuls and their inputs: f16
