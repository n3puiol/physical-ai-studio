# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Export a FLUX 3 standalone policy to OpenVINO IRs inside the OpenVINO worker environment.

Handler ``flux3_ov_export:export`` of the plugin's ``openvino`` environment. Loads the checkpoint with
upstream ``FluxActionPolicy`` on the CPU, applies :mod:`flux3_ov_overrides`, records the exact tensors a
prediction feeds the prepared DiT (by running upstream's own prediction path once on a synthetic
observation), and exports the four graphs of :mod:`flux3_ov_model` with those shapes. The OpenVINO outputs
are then checked against the float32 PyTorch graphs, graph by graph and for one whole action chunk.
Imports nothing from ``physicalai``.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import flux3_ov_model as graphs
import flux3_ov_overrides as overrides

WEIGHT_FORMATS = ("int8_asym", "int4_sym", "fp16", "fp32")
VAE_WEIGHT_FORMATS = ("fp16", "int8_asym", "fp32")
METADATA_FILE = "openvino.json"
_SAMPLER_KEYS = frozenset({
    "sampler",
    "num_inference_steps",
    "sampler_shift",
    "guidance_scale",
    "guidance_scale_action",
})
_CAPTION = "pick up the object and place it in the bin"


def export(
    ctx: Any,
    *,
    output_dir: str,
    model_dir: str | None = None,
    checkpoint: str | None = None,
    checkpoint_dtype: str = "bfloat16",
    frame_hw: list[int] | tuple[int, int] = (256, 256),
    sampler: dict[str, Any] | None = None,
    video_vae_id: str | None = None,
    weights: str = "int8_asym",
    vae_weights: str = "fp16",
    verify: bool = True,
    verify_device: str = "CPU",
    offline: bool = True,
) -> dict[str, Any]:
    """Export one FLUX 3 policy to ``output_dir`` (IRs, ``config.json`` and ``openvino.json``).

    Args:
        ctx: Worker context (runs ``flux-action export-checkpoint`` for a training checkpoint).
        output_dir: Destination directory, created if needed.
        model_dir: Standalone export (``config.json``, ``model.safetensors``, ``manifest.json``).
        checkpoint: Training ``step-N`` checkpoint, exported to a standalone directory first.
        checkpoint_dtype: ``export-checkpoint`` dtype for *checkpoint*.
        frame_hw: Camera frame size the Runtime adapter resizes observations to.
        sampler: Sampler settings the package runs with (allowlisted keys).
        video_vae_id: Override of the checkpoint's ``video_vae_id``.
        weights: DiT weight format: ``int8_asym`` (default), ``int4_sym`` (group 128), ``fp16`` or ``fp32``.
        vae_weights: Video VAE encoder weight format: ``fp16`` (default), ``int8_asym`` or ``fp32``.
        verify: Compare the OpenVINO graphs with the float32 PyTorch graphs on *verify_device*.
        verify_device: OpenVINO device of the verification run.
        offline: Force ``HF_HUB_OFFLINE=1``.

    Returns:
        Export metadata, also written to ``openvino.json``.

    Raises:
        ValueError: If the arguments are inconsistent or a weight format is unknown.
    """
    if weights not in WEIGHT_FORMATS:
        msg = f"Unknown DiT weight format {weights!r}; expected one of {WEIGHT_FORMATS}."
        raise ValueError(msg)
    if vae_weights not in VAE_WEIGHT_FORMATS:
        msg = f"Unknown VAE weight format {vae_weights!r}; expected one of {VAE_WEIGHT_FORMATS}."
        raise ValueError(msg)
    if (model_dir is None) == (checkpoint is None):
        msg = "Pass exactly one of model_dir (standalone export) or checkpoint (training step-N)."
        raise ValueError(msg)
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    overrides.apply()

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    staging: Path | None = None
    if checkpoint is not None:
        staging = out.parent / f".{out.name}-standalone"
        shutil.rmtree(staging, ignore_errors=True)
        command = ["python", "-m", "flux_action.cli", "export-checkpoint", "--checkpoint", checkpoint]
        ctx.run_subprocess([*command, "--output", str(staging), "--dtype", checkpoint_dtype])
        model_dir = str(staging)
    try:
        return _export(
            Path(str(model_dir)),
            out,
            frame_hw=(int(frame_hw[0]), int(frame_hw[1])),
            sampler=sampler or {},
            video_vae_id=video_vae_id,
            weights=weights,
            vae_weights=vae_weights,
            verify_device=verify_device if verify else None,
        )
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)


def _export(  # ruff: ignore[too-many-locals]
    model_dir: Path,
    out: Path,
    *,
    frame_hw: tuple[int, int],
    sampler: dict[str, Any],
    video_vae_id: str | None,
    weights: str,
    vae_weights: str,
    verify_device: str | None,
) -> dict[str, Any]:
    import openvino as ov
    import torch
    from flux_action.models.text_encoder import CTX_DIM, MockTextEncoder
    from flux_action.models.video_vae import load_video_vae
    from flux_action.policy import FluxActionPolicy

    started = time.monotonic()
    config_name = "config.native.json" if (model_dir / "config.native.json").is_file() else "config.json"
    raw_config = json.loads((model_dir / config_name).read_text(encoding="utf-8"))
    vae_spec = video_vae_id or raw_config.get("video_vae_id")
    if not vae_spec:
        msg = "The checkpoint names no video_vae_id; pass video_vae_id to the export."
        raise ValueError(msg)
    vae_module = load_video_vae(vae_spec, compile_model=False).module.float().eval()
    context_dim = int(raw_config.get("dit_config", {}).get("context_in_dim", CTX_DIM))
    # The export needs no text encoder: contexts are inputs, and a stand-in gives them their shapes.
    policy = FluxActionPolicy.from_pretrained(
        model_dir,
        video_vae=graphs.Float32VideoVAE(vae_module),
        text_encoder=MockTextEncoder(context_dim),
        device="cpu",
    )
    for key, value in sampler.items():
        if key in _SAMPLER_KEYS and value is not None:
            setattr(policy.config, key, value)
    policy.config.single_frame_encode = True
    dit = graphs.prepared_dit(policy.dit, policy.config)
    rope = graphs.rope_embedder(policy.config)
    policy.dit = dit
    policy.dtype_ = torch.float32
    action_key = f"x_{policy.modality}"

    captured = _capture_sample_inputs(policy, frame_hw)
    modules = {
        graphs.DIT_TEXT: graphs.TextGraph(dit),
        graphs.DIT_OBSERVATION: graphs.ObservationGraph(dit),
        graphs.DIT_STEP: graphs.StepGraph(dit),
        graphs.VAE_ENCODER: graphs.VaeEncoderGraph(vae_module),
    }
    feeds: dict[str, dict[str, torch.Tensor]] = {}

    def recorded(name: str) -> graphs.GraphRunner:
        run = graphs.torch_runner(modules[name], graphs.GRAPH_IO[name])

        def record(feed: Any) -> dict[str, torch.Tensor]:
            feeds.setdefault(name, {key: value.clone() for key, value in feed.items()})
            return run(feed)

        return record

    policy.dit = graphs.PreparedGraphDiT(
        text=recorded(graphs.DIT_TEXT),
        observation=recorded(graphs.DIT_OBSERVATION),
        step=recorded(graphs.DIT_STEP),
        rope=rope,
        action_key=action_key,
    )
    policy._prepared_text_cache.clear()
    reference = graphs.sample_prepared(policy, **_clone(captured))
    canvas_hw = tuple(policy.config.canvas_hw)
    generator = torch.Generator().manual_seed(0)
    feeds[graphs.VAE_ENCODER] = {"frame": torch.rand(1, 3, *canvas_hw, generator=generator) * 2 - 1}

    ir: dict[str, dict[str, Any]] = {}
    for name in graphs.GRAPHS:
        model = _convert(modules[name], feeds[name], graphs.GRAPH_IO[name])
        model = _compress(model, vae_weights if name == graphs.VAE_ENCODER else weights)
        # Weights are compressed explicitly; keep every other constant (sinusoid frequencies, norms) float32.
        ov.save_model(model, out / f"{name}.xml", compress_to_fp16=_fp16_on_save(name, weights, vae_weights))
        ir[name] = {
            "xml": f"{name}.xml",
            "inputs": {port.get_any_name(): list(port.get_partial_shape().to_shape()) for port in model.inputs},
            "outputs": [port.get_any_name() for port in model.outputs],
        }
        del model
    (out / "config.json").write_text(json.dumps(raw_config, indent=2) + "\n", encoding="utf-8")

    step_feed = feeds[graphs.DIT_STEP]
    metadata: dict[str, Any] = {
        "format_version": 1,
        "graphs": ir,
        "weights": {"dit": weights, "vae_encoder": vae_weights},
        "shapes": {
            "canvas_hw": list(canvas_hw),
            "text_length": int(step_feed["txt"].shape[1]),
            "video_tokens": int(step_feed["video"].shape[1]),
            "video_cond_tokens": int(step_feed["video_cond_encoded"].shape[1]),
            "action_tokens": int(step_feed["action"].shape[1]),
            "action_cond_tokens": int(step_feed["action_cond_encoded"].shape[1]),
        },
        "inference_profile": policy.config.inference_profile,
        "versions": _versions(),
        "export_seconds": None,
    }
    if verify_device is not None:
        metadata["verification"] = _verify(
            out,
            feeds,
            modules,
            policy,
            captured,
            reference,
            rope,
            action_key,
            verify_device,
        )
    metadata["export_seconds"] = round(time.monotonic() - started, 1)
    (out / METADATA_FILE).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def _capture_sample_inputs(policy: Any, frame_hw: tuple[int, int]) -> dict[str, Any]:
    """Run upstream's prediction path once and keep what it hands ``_sample_prepared``.

    The shapes (and token layouts and position ids) the graphs are exported with are then exactly the ones
    the policy produces at inference, for either inference profile.

    Returns:
        ``_sample_prepared`` keyword arguments.
    """
    import torch

    captured: dict[str, Any] = {}

    def capture(**kwargs: Any) -> dict[str, torch.Tensor]:
        captured.update(_clone(kwargs))
        return {key: torch.zeros_like(value) for key, value in kwargs["flow"].items()}

    config = policy.config
    generator = torch.Generator().manual_seed(0)
    batch: dict[str, Any] = {
        "task": [_CAPTION],
        "state": torch.randn(1, config.action_dim, generator=generator) * 0.1,
    }
    for key in config.camera_keys:
        batch[key] = torch.randint(0, 256, (1, 3, *frame_hw), generator=generator, dtype=torch.uint8)
    policy._inference_prepared = True
    policy._sample_prepared = capture
    try:
        with torch.no_grad():
            policy.predict_action_chunk(batch)
    finally:
        del policy._sample_prepared
    captured["batch"] = batch
    return captured


def _clone(values: dict[str, Any]) -> dict[str, Any]:
    import torch

    def clone(value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            return value.clone()
        if isinstance(value, dict):
            return {key: clone(item) for key, item in value.items()}
        if isinstance(value, tuple):
            return tuple(clone(item) for item in value)
        return value

    return {key: clone(value) for key, value in values.items() if key != "batch"}


def _convert(module: Any, feed: dict[str, Any], names: tuple[tuple[str, ...], tuple[str, ...]]) -> Any:
    """``torch.export`` (non-strict) then ``ov.convert_model``, with the graph's names and static input shapes.

    Returns:
        The converted ``ov.Model``.

    Raises:
        RuntimeError: If the converted model's inputs or outputs do not match *names*.
    """
    import openvino as ov
    import torch

    inputs, outputs = names
    with torch.no_grad():
        program = torch.export.export(module.eval(), tuple(feed[name] for name in inputs), strict=False)
        model = ov.convert_model(program)
    if len(model.inputs) != len(inputs) or len(model.outputs) != len(outputs):
        msg = f"Converted graph has {len(model.inputs)} inputs / {len(model.outputs)} outputs, expected {names}."
        raise RuntimeError(msg)
    for port, name in zip(model.inputs, inputs, strict=True):
        port.get_tensor().set_names({name})
    for port, name in zip(model.outputs, outputs, strict=True):
        port.get_tensor().set_names({name})
    # Static shapes: each package serves one canvas, chunk, history and text length.
    model.reshape({name: ov.PartialShape(list(feed[name].shape)) for name in inputs})
    return model


def _compress(model: Any, weights: str) -> Any:
    """Compress MatMul/Gather weights with NNCF (``int8_asym``, ``int4_sym`` g128); other formats pass through.

    Returns:
        The (possibly) compressed model.
    """
    if weights not in {"int8_asym", "int4_sym"}:
        return model
    import nncf

    if weights == "int8_asym":
        return nncf.compress_weights(model, mode=nncf.CompressWeightsMode.INT8_ASYM)
    # Input projections with fewer or odd channels (96 latent channels, the action/state widths) cannot use
    # groups of 128: NNCF shrinks their groups (down to 32) or leaves them to its INT8 backup mode.
    return nncf.compress_weights(
        model,
        mode=nncf.CompressWeightsMode.INT4_SYM,
        group_size=128,
        ratio=1.0,
        advanced_parameters=nncf.AdvancedCompressionParameters(
            group_size_fallback_mode=nncf.GroupSizeFallbackMode.ADJUST,
        ),
    )


def _fp16_on_save(name: str, weights: str, vae_weights: str) -> bool:
    # The DiT keeps float32 constants unless fp16 weights were asked for; the VAE's in-graph RoPE tables are
    # constant-folded from small positions, so fp16 costs it nothing measurable.
    return (vae_weights if name == graphs.VAE_ENCODER else weights) == "fp16"


def _verify(
    out: Path,
    feeds: dict[str, dict[str, Any]],
    modules: dict[str, Any],
    policy: Any,
    captured: dict[str, Any],
    reference: dict[str, Any],
    rope: Any,
    action_key: str,
    device: str,
) -> dict[str, Any]:
    """Compare the saved IRs with the float32 PyTorch graphs on *device* (float32 inference precision).

    Returns:
        Per-graph and whole-chunk error statistics.
    """
    import openvino as ov

    core = ov.Core()
    precision = {"INFERENCE_PRECISION_HINT": "f32"}
    runners = {}
    report: dict[str, Any] = {"device": device, "inference_precision": "f32", "graphs": {}}
    for name in graphs.GRAPHS:
        compiled = core.compile_model(out / f"{name}.xml", device, precision)
        runners[name] = graphs.openvino_runner(compiled, graphs.GRAPH_IO[name])
        want = graphs.torch_runner(modules[name], graphs.GRAPH_IO[name])(feeds[name])
        got = runners[name](feeds[name])
        report["graphs"][name] = {key: _stats(got[key], want[key]) for key in want}
    # The step graph once more with committed (RTC) action tokens, which take the timestep-0 modulation.
    feed = dict(feeds[graphs.DIT_STEP])
    committed = feed["action_committed"].clone()
    committed[:, : max(1, committed.shape[1] // 4)] = 1.0
    feed["action_committed"] = committed
    want = graphs.torch_runner(modules[graphs.DIT_STEP], graphs.GRAPH_IO[graphs.DIT_STEP])(feed)
    got = runners[graphs.DIT_STEP](feed)
    report["graphs"][f"{graphs.DIT_STEP}[committed]"] = {key: _stats(got[key], want[key]) for key in want}

    policy.dit = graphs.PreparedGraphDiT(
        text=runners[graphs.DIT_TEXT],
        observation=runners[graphs.DIT_OBSERVATION],
        step=runners[graphs.DIT_STEP],
        rope=rope,
        action_key=action_key,
    )
    policy._prepared_text_cache.clear()
    chunk = graphs.sample_prepared(policy, **_clone(captured))
    report["chunk"] = {key: _stats(chunk[key], reference[key]) for key in reference}
    return report


def _stats(got: Any, want: Any) -> dict[str, float]:
    diff = (got.float() - want.float()).abs()
    scale = float(want.float().abs().max())
    return {
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "max_abs_ref": scale,
        "cosine": float(
            (got.flatten().double() @ want.flatten().double())
            / max(float(got.double().norm() * want.double().norm()), 1e-30),
        ),
    }


def _versions() -> dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version

    found = {}
    for name in ("openvino", "nncf", "torch", "flux-action", "transformers"):
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            continue
    return found
