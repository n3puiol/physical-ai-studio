# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Export a FLUX 3 standalone policy to OpenVINO IRs inside the OpenVINO worker environment.

Handler ``flux3_ov_export:export`` of the plugin's ``openvino`` environment. Builds upstream
``FluxActionPolicy`` with its DiT on the meta device, applies :mod:`flux3_ov_overrides`, records the exact
tensors a prediction feeds the prepared DiT (by running upstream's own prediction path on a synthetic
observation), and exports the four graphs of :mod:`flux3_ov_model` with those shapes.

Memory: the export works one graph at a time and never holds the DiT in float32 or in full. Each DiT graph
loads only its own weights from ``model.safetensors`` at the checkpoint's precision (``fp16``/``fp32``
packages: at that precision) and upcasts them inside the graph (:mod:`flux3_ov_weights`); its PyTorch
reference outputs are computed, the graph is converted, compressed and saved, its weights are freed, and only
then is the saved IR compiled to compare it with those outputs. The reference prediction and the whole-chunk
check run in two passes (text and observation graphs up to the first denoising step, then the step graph
with their outputs replayed), so peak memory is set by the step graph alone (about 3 bytes per parameter of
a bfloat16 checkpoint for ``int8_asym``). Peak RSS per stage is recorded in ``openvino.json``.
Imports nothing from ``physicalai``.
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import time
from functools import partial
from pathlib import Path
from typing import Any

import flux3_ov_model as graphs
import flux3_ov_overrides as overrides
import flux3_ov_precision as precision
import flux3_ov_weights as weights_io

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
_F32 = {"INFERENCE_PRECISION_HINT": "f32"}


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
    import torch
    from flux_action.config import PolicyConfig
    from flux_action.models.text_encoder import CTX_DIM, MockTextEncoder
    from flux_action.policy import FluxActionPolicy, _verify_policy_manifest  # ruff: ignore[import-private-name]

    started = time.monotonic()
    memory: dict[str, float] = {}
    config_name = "config.native.json" if (model_dir / "config.native.json").is_file() else "config.json"
    raw_config = json.loads((model_dir / config_name).read_text(encoding="utf-8"))
    vae_spec = video_vae_id or raw_config.get("video_vae_id")
    if not vae_spec:
        msg = "The checkpoint names no video_vae_id; pass video_vae_id to the export."
        raise ValueError(msg)
    _verify_policy_manifest(model_dir, config_name)  # what FluxActionPolicy.from_pretrained checks
    checkpoint = weights_io.CheckpointWeights(model_dir / "model.safetensors")
    vae_module = _load_vae_encoder(vae_spec)
    context_dim = int(raw_config.get("dit_config", {}).get("context_in_dim", CTX_DIM))
    # The PyTorch DiT is never materialized: the policy keeps it on the meta device (as from_pretrained does
    # before loading) and each graph below loads only its own weights. The export needs no text encoder
    # either: contexts are inputs, and a stand-in gives them their shapes.
    policy = FluxActionPolicy(
        PolicyConfig(**raw_config),
        video_vae=graphs.Float32VideoVAE(vae_module),
        text_encoder=MockTextEncoder(context_dim),
        _restore=True,
    ).eval()
    for key, value in sampler.items():
        if key in _SAMPLER_KEYS and value is not None:
            setattr(policy.config, key, value)
    policy.config.single_frame_encode = True
    rope = graphs.rope_embedder(policy.config)
    action_key = f"x_{policy.modality}"
    policy.dit = _graph_dit({}, rope, action_key)  # its host anchor places the solver state on the CPU
    policy.dtype_ = torch.float32
    captured = _capture_sample_inputs(policy, frame_hw)
    memory["capture"] = weights_io.peak_rss_gb()

    run = _Run(policy, captured, rope, action_key, out, verify_device, {}, {}, memory)
    canvas_hw = tuple(policy.config.canvas_hw)
    generator = torch.Generator().manual_seed(0)
    vae_feed = {"frame": torch.rand(1, 3, *canvas_hw, generator=generator) * 2 - 1}
    policy.frozen.video_vae = None  # the observations are encoded; the reference passes reuse their latents
    _export_graph(
        run,
        graphs.VAE_ENCODER,
        graphs.VaeEncoderGraph(vae_module),
        {graphs.VAE_ENCODER: vae_feed},
        vae_weights,
    )
    del vae_module
    weights_io.release_memory()
    memory[graphs.VAE_ENCODER] = weights_io.peak_rss_gb()

    reference, step_feed = _export_dit(run, checkpoint, weights_io.storage_dtype(weights, checkpoint.dtype()), weights)
    (out / "config.json").write_text(json.dumps(raw_config, indent=2) + "\n", encoding="utf-8")

    metadata: dict[str, Any] = {
        "format_version": 1,
        "graphs": run.ir,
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
        # Ops each graph keeps in float32 under a float16 inference precision (flux3_ov_precision).
        "float16_guard": {"residual_stream_float32_ops": run.float32_ops},
        "versions": _versions(),
        "export_seconds": None,
    }
    if verify_device is not None:
        metadata["verification"] = {
            "device": verify_device,
            "inference_precision": "f32",
            "graphs": run.checks,
            "chunk": _verify_chunk(run, reference),
        }
        memory["verification"] = weights_io.peak_rss_gb()
    metadata["export_memory"] = {
        "checkpoint_dtype": str(checkpoint.dtype()).removeprefix("torch."),
        "peak_rss_gb": memory,
    }
    metadata["export_seconds"] = round(time.monotonic() - started, 1)
    (out / METADATA_FILE).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


@dataclasses.dataclass
class _Run:
    """State shared by the export's stages."""

    policy: Any  # FluxActionPolicy whose DiT is swapped per stage
    captured: dict[str, Any]  # _sample_prepared arguments of the synthetic prediction
    rope: Any
    action_key: str
    out: Path
    verify_device: str | None
    ir: dict[str, dict[str, Any]]
    checks: dict[str, dict[str, Any]]  # verification statistics per checked feed
    memory: dict[str, float]
    float32_ops: dict[str, int] = dataclasses.field(default_factory=dict)  # float16 overflow guard per graph


def _export_dit(run: _Run, checkpoint: weights_io.CheckpointWeights, dtype: Any, weights: str) -> tuple[Any, Any]:
    """Export the three DiT graphs in two weight stages (text + observation, then step).

    Returns:
        The PyTorch float32 reference prediction and the step graph's first feed.

    Raises:
        RuntimeError: If some prepared-DiT parameter belongs to no graph (upstream layout changed).
    """
    model = graphs.prepared_dit(run.policy.config, checkpoint.in_channels())
    slots = weights_io.WeightSlots(model)
    dit_graphs = (graphs.DIT_TEXT, graphs.DIT_OBSERVATION, graphs.DIT_STEP)
    names = {name: weights_io.graph_parameters(slots.names, name, model.action) for name in dit_graphs}
    unused = sorted(set(slots.names).difference(*names.values()))
    if unused:
        msg = f"No graph reads the prepared DiT parameters {unused[:5]}...: the upstream layout changed."
        raise RuntimeError(msg)
    modules = {
        graphs.DIT_TEXT: graphs.TextGraph(model),
        graphs.DIT_OBSERVATION: graphs.ObservationGraph(model),
        graphs.DIT_STEP: graphs.StepGraph(model),
    }
    early = (graphs.DIT_TEXT, graphs.DIT_OBSERVATION)

    # Stage 1: text and observation weights; the reference prediction runs up to its first denoising step.
    for name in early:
        slots.load(checkpoint, names[name], dtype)
    feeds, outputs = _first_pass(
        run,
        {name: graphs.torch_runner(modules[name], graphs.GRAPH_IO[name]) for name in early},
    )
    for name in early:
        _export_graph(
            run,
            name,
            modules[name],
            {name: feeds[name]},
            weights,
            release=partial(slots.unload, names[name]),
        )
    weights_io.release_memory()
    run.memory["+".join(early)] = weights_io.peak_rss_gb()

    # Stage 2: step weights; the reference prediction replays the recorded text/observation outputs.
    slots.load(checkpoint, names[graphs.DIT_STEP], dtype)
    step = graphs.torch_runner(modules[graphs.DIT_STEP], graphs.GRAPH_IO[graphs.DIT_STEP])
    reference, step_feed = _second_pass(run, outputs, step)
    # The step graph is also checked with committed (RTC) action tokens, which take the timestep-0 modulation.
    committed = step_feed["action_committed"].clone()
    committed[:, : max(1, committed.shape[1] // 4)] = 1.0
    _export_graph(
        run,
        graphs.DIT_STEP,
        modules[graphs.DIT_STEP],
        {graphs.DIT_STEP: step_feed, f"{graphs.DIT_STEP}[committed]": {**step_feed, "action_committed": committed}},
        weights,
        release=partial(slots.unload, names[graphs.DIT_STEP]),
    )
    weights_io.release_memory()
    run.memory[graphs.DIT_STEP] = weights_io.peak_rss_gb()
    return reference, step_feed


def _load_vae_encoder(spec: str) -> Any:
    """The video VAE (``ViTNormInference``) in float32 without its decoder, which inference never runs.

    Returns:
        The float32 module.
    """
    from flux_action.models.video_vae import load_video_vae

    module = load_video_vae(spec, compile_model=False).module
    del module.model.decoder
    weights_io.release_memory()
    return module.float().eval()


def _graph_dit(runners: dict[str, graphs.GraphRunner], rope: Any, action_key: str) -> graphs.PreparedGraphDiT:
    def missing(_feed: Any) -> dict[str, Any]:
        msg = "this DiT graph is not available at this stage of the export"
        raise RuntimeError(msg)

    return graphs.PreparedGraphDiT(
        text=runners.get(graphs.DIT_TEXT, missing),
        observation=runners.get(graphs.DIT_OBSERVATION, missing),
        step=runners.get(graphs.DIT_STEP, missing),
        rope=rope,
        action_key=action_key,
    )


class _FirstStepReachedError(Exception):
    """Ends the first pass of a staged prediction at its first denoising step."""


def _first_pass(
    run: _Run,
    runners: dict[str, graphs.GraphRunner],
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Run the captured prediction with the text and observation graphs up to its first denoising step.

    The text and observation phases all run before the first step (for the caption and, with CFG, the
    empty caption), so a second pass can replay their outputs with only the step graph loaded.

    Returns:
        The first feed of each graph and every output of each graph, in call order.

    Raises:
        RuntimeError: If the prediction finished without calling the step graph.
    """
    feeds: dict[str, dict[str, Any]] = {}
    outputs: dict[str, list[dict[str, Any]]] = {name: [] for name in runners}

    def recorded(name: str) -> graphs.GraphRunner:
        run = runners[name]

        def record(feed: Any) -> dict[str, Any]:
            feeds.setdefault(name, {key: value.clone() for key, value in feed.items()})
            result = run(feed)
            outputs[name].append(result)
            return result

        return record

    def stop(_feed: Any) -> dict[str, Any]:
        raise _FirstStepReachedError

    run.policy.dit = _graph_dit(
        {**{name: recorded(name) for name in runners}, graphs.DIT_STEP: stop},
        run.rope,
        run.action_key,
    )
    run.policy._prepared_text_cache.clear()
    try:
        graphs.sample_prepared(run.policy, **_clone(run.captured))
    except _FirstStepReachedError:
        return feeds, outputs
    msg = "the prediction finished without a denoising step"
    raise RuntimeError(msg)


def _second_pass(
    run: _Run,
    outputs: dict[str, list[dict[str, Any]]],
    step: graphs.GraphRunner,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the whole captured prediction with *step*, replaying the first pass's text/observation outputs.

    Returns:
        The denoised streams and the step graph's first feed.
    """
    feed: dict[str, Any] = {}

    def record(values: Any) -> dict[str, Any]:
        if not feed:
            feed.update({key: value.clone() for key, value in values.items()})
        return step(values)

    run.policy.dit = _graph_dit(
        {**{name: weights_io.replay(outputs, name) for name in outputs}, graphs.DIT_STEP: record},
        run.rope,
        run.action_key,
    )
    run.policy._prepared_text_cache.clear()
    chunk = graphs.sample_prepared(run.policy, **_clone(run.captured))
    return chunk, feed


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


def _export_graph(
    run: _Run,
    name: str,
    module: Any,
    feeds: dict[str, dict[str, Any]],
    weights: str,
    *,
    release: Any = None,
) -> None:
    """Convert, compress and save one graph (into ``run.ir``), then compare the saved IR with PyTorch float32.

    *feeds* maps check labels to graph inputs; the first feed also fixes the static shapes. The PyTorch
    outputs are computed first, so *release* (which frees the graph's PyTorch weights) runs before the IR is
    compiled for the comparison (statistics into ``run.checks``): the graph's weights are never held twice in
    full precision.
    """
    import openvino as ov

    io = graphs.GRAPH_IO[name]
    out, verify_device = run.out, run.verify_device
    wants = {label: graphs.torch_runner(module, io)(feed) for label, feed in feeds.items()} if verify_device else {}
    model = _convert(module, next(iter(feeds.values())), io)
    model = _compress(model, weights)
    if name != graphs.VAE_ENCODER:  # the DiT's residual stream exceeds float16's range on real weights
        hidden_size = graphs.prepared_dims(run.policy.config).hidden_size
        run.float32_ops[name] = precision.keep_residual_stream_f32(model, hidden_size)
    # Weights are compressed explicitly; keep every other constant (sinusoid frequencies, norms) float32.
    ov.save_model(model, out / f"{name}.xml", compress_to_fp16=weights == "fp16")
    run.ir[name] = {
        "xml": f"{name}.xml",
        "inputs": {port.get_any_name(): list(port.get_partial_shape().to_shape()) for port in model.inputs},
        "outputs": [port.get_any_name() for port in model.outputs],
    }
    del model
    if release is not None:
        release()
    weights_io.release_memory()
    if verify_device is None:
        return
    compiled = graphs.openvino_runner(ov.Core().compile_model(out / f"{name}.xml", verify_device, _F32), io)
    for label, want in wants.items():
        got = compiled(feeds[label])
        run.checks[label] = {key: _stats(got[key], value) for key, value in want.items()}
    del compiled
    weights_io.release_memory()


def _verify_chunk(run: _Run, reference: dict[str, Any]) -> dict[str, Any]:
    """One whole action chunk through the saved DiT IRs (float32), against the PyTorch reference.

    Staged like the reference: the text and observation IRs are compiled for the first pass and released
    before the step IR is compiled.

    Returns:
        Error statistics per denoised stream.
    """
    import openvino as ov

    core = ov.Core()

    def compiled(name: str) -> graphs.GraphRunner:
        model = core.compile_model(run.out / f"{name}.xml", run.verify_device, _F32)
        return graphs.openvino_runner(model, graphs.GRAPH_IO[name])

    _, outputs = _first_pass(run, {name: compiled(name) for name in (graphs.DIT_TEXT, graphs.DIT_OBSERVATION)})
    weights_io.release_memory()
    chunk, _ = _second_pass(run, outputs, compiled(graphs.DIT_STEP))
    run.policy.dit = _graph_dit({}, run.rope, run.action_key)
    weights_io.release_memory()
    return {key: _stats(chunk[key], reference[key]) for key in reference}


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
