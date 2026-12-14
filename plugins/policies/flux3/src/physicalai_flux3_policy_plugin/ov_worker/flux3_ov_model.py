# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""FLUX 3 inference split into OpenVINO-exportable graphs, and the shims that run them under upstream code.

Upstream's prepared inference DiT (``flux_action.models.transformer_inf_bf16.BF16InferenceDiT``) already phases
a prediction: text math once per caption, observation math once per request, and a static hot path per
denoising step. The graphs here wrap exactly those methods (loaded with the checkpoint's weights in
float32):

========================  ==========================================================================
``vae_encoder``           frame ``(1, 3, Hc, Wc)`` in [-1, 1] -> latent ``(1, 96, 1, Hc/32, Wc/32)``
``dit_text``              text context + its RoPE table -> text tokens and per-stream modulations
``dit_observation``       observed video/state tokens + RoPE -> encoded conditioning streams
``dit_step``              prepared tensors + timesteps + noisy video/action -> velocities (the per-step
                          modulation, ``_prepare_step_math``, is folded in)
========================  ==========================================================================

RoPE tables are computed on the host from integer position ids with upstream's own embedder and enter the
graphs as inputs. Imports nothing from ``physicalai``.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from typing import Any

import torch
from flux3_ov_overrides import RopePassthrough
from flux_action.inference import sampling
from flux_action.models import transformer_inf_bf16 as inf
from torch import Tensor, nn

VAE_ENCODER = "vae_encoder"
DIT_TEXT = "dit_text"
DIT_OBSERVATION = "dit_observation"
DIT_STEP = "dit_step"
GRAPHS = (VAE_ENCODER, DIT_TEXT, DIT_OBSERVATION, DIT_STEP)


def _modulation(stream: str) -> tuple[str, str, str]:
    return (f"{stream}.shift", f"{stream}.scale", f"{stream}.gate")


TEXT_INPUTS = ("ctx", "text_rope", "vector")
TEXT_OUTPUTS = (
    "txt",
    *_modulation("early_video_cond"),
    *_modulation("early_action_cond"),
    *_modulation("single_txt"),
    *_modulation("single_video_cond"),
    *_modulation("single_action_cond"),
    "vector_embedding",
)
OBSERVATION_INPUTS = (
    "video_cond",
    "video_cond_rope",
    "action_cond",
    "action_cond_rope",
    *_modulation("early_video_cond"),
    *_modulation("early_action_cond"),
)
OBSERVATION_OUTPUTS = ("video_cond_encoded", "action_cond_encoded")
STEP_INPUTS = (
    "txt",
    "video_cond_encoded",
    "action_cond_encoded",
    "rope",
    *_modulation("single_txt"),
    *_modulation("single_video_cond"),
    *_modulation("single_action_cond"),
    "vector_embedding",
    "video_timestep",
    "action_timestep",
    "action_committed",
    "video",
    "action",
)
STEP_OUTPUTS = ("video_velocity", "action_velocity")
VAE_INPUTS = ("frame",)
VAE_OUTPUTS = ("latent",)
GRAPH_IO: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    VAE_ENCODER: (VAE_INPUTS, VAE_OUTPUTS),
    DIT_TEXT: (TEXT_INPUTS, TEXT_OUTPUTS),
    DIT_OBSERVATION: (OBSERVATION_INPUTS, OBSERVATION_OUTPUTS),
    DIT_STEP: (STEP_INPUTS, STEP_OUTPUTS),
}

GraphRunner = Callable[[Mapping[str, Tensor]], dict[str, Tensor]]


# ---------------------------------------------------------------------------------------- graphs
def prepared_dims(config: Any) -> inf.Dims:
    """Sizes of the prepared inference DiT for a ``PolicyConfig``.

    ``BF16InferenceDiT`` only requires BF16 to pick its CUDA serving backend; its math runs in any dtype.

    Returns:
        The prepared DiT's ``Dims``.

    Raises:
        ValueError: If the checkpoint's architecture needs features the prepared backend does not implement.
    """
    from flux_action.policy import _prepared_bf16_dims  # ruff: ignore[import-private-name]

    dims = _prepared_bf16_dims(dataclasses.replace(config, torch_dtype="bfloat16"))
    if dims is None:
        msg = (
            "This FLUX 3 checkpoint's DiT (late blocks, gates, QKV bias or extra content streams) is not "
            "supported by the prepared inference backend that the OpenVINO export is built on."
        )
        raise ValueError(msg)
    return dims


def prepared_dit(dit: nn.Module, config: Any) -> inf.BF16InferenceDiT:
    """Upstream's prepared inference DiT, holding *dit*'s weights in float32.

    Returns:
        A packed, eval-mode ``BF16InferenceDiT`` on the CPU.
    """
    dims = prepared_dims(config)
    state = {name: tensor.detach().to("cpu", torch.float32) for name, tensor in dit.state_dict().items()}
    in_channels = {
        name.removeprefix("emb_in.").removesuffix(".weight"): tensor.shape[1]
        for name, tensor in state.items()
        if name.startswith("emb_in.")
    }
    with torch.device("meta"):
        model = inf.BF16InferenceDiT(in_channels, dims)
    model.load_state_dict(state, strict=True, assign=True)
    model._pack_for_inference()
    return model.eval()


def rope_embedder(config: Any) -> nn.Module:
    """Upstream's RoPE embedder for *config* (ids -> ``(B, 1, N, sum(axes)/2, 2, 2)`` float32 tables), run on the host.

    Returns:
        A weightless ``_RopeEmbedder``.
    """
    dims = prepared_dims(config)
    return inf._RopeEmbedder(dims.hidden_size // dims.num_heads, dims.theta, tuple(dims.axes_dim))


def _pass_rope_through(model: inf.BF16InferenceDiT) -> None:
    """Make *model* take RoPE tables where upstream takes ids (they are computed on the host)."""
    if not isinstance(model.pe_embedder, RopePassthrough):
        model.pe_embedder = RopePassthrough()


class TextGraph(nn.Module):
    """``_prepare_text_math`` with the text RoPE table as an input."""

    def __init__(self, model: inf.BF16InferenceDiT) -> None:
        """Wrap *model* (its ``pe_embedder`` becomes a pass-through)."""
        super().__init__()
        _pass_rope_through(model)
        self.model = model

    def forward(self, ctx: Tensor, text_rope: Tensor, vector: Tensor) -> tuple[Tensor, ...]:
        """Run the text phase.

        Returns:
            Tensors named by :data:`TEXT_OUTPUTS`.
        """
        txt, _rope, *values = self.model._prepare_text_math(ctx, text_rope, vector)
        return (txt, *values)


class ObservationGraph(nn.Module):
    """``_prepare_observation_math`` with RoPE tables as inputs; the joint table is concatenated on the host."""

    def __init__(self, model: inf.BF16InferenceDiT) -> None:
        """Wrap *model* (its ``pe_embedder`` becomes a pass-through)."""
        super().__init__()
        _pass_rope_through(model)
        self.model = model

    def forward(
        self,
        video_cond: Tensor,
        video_cond_rope: Tensor,
        action_cond: Tensor,
        action_cond_rope: Tensor,
        *modulations: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Run the observation phase.

        Returns:
            Encoded ``video_cond`` and action conditioning streams.
        """
        empty = video_cond_rope[:, :, :0]  # text/video/action tables only feed the joint table: built on the host
        video, action, _ = self.model._prepare_observation_math(
            empty,
            empty,
            video_cond,
            video_cond_rope,
            empty,
            action_cond,
            action_cond_rope,
            modulations[0:3],
            modulations[3:6],
        )
        return video, action


class StepGraph(nn.Module):
    """``_prepare_step_math`` folded into ``_forward_math``: the whole denoiser call of one step.

    ``video_timestep`` / ``action_timestep`` are the ``(1, 256)`` sinusoidal tables of the step's timesteps,
    computed on the host (see :mod:`flux3_ov_overrides`).

    ``action_committed`` ``(1, action_len, 1)`` marks committed (RTC) action tokens, which take the
    timestep-0 modulation as in upstream ``prepare_steps(action_prefix=...)``; all zeros otherwise.
    """

    def __init__(self, model: inf.BF16InferenceDiT) -> None:
        """Wrap *model*."""
        super().__init__()
        self.model = model

    def forward(self, *inputs: Tensor) -> tuple[Tensor, Tensor]:  # ruff: ignore[too-many-locals]
        """Predict the velocities of one denoising step.

        Returns:
            Video and action velocities.
        """
        txt, video_cond, action_cond, rope, *rest = inputs
        modulations, (vector_embedding, video_t, action_t, committed, video, action) = rest[:9], rest[9:]
        model = self.model
        step = model._prepare_step_math(vector_embedding, video_t, action_t)
        zero = inf._timestep_embedding(torch.zeros(video_t.shape[0], device=video_t.device))  # t = 0, in-graph
        clean = model._prepare_step_math(vector_embedding, zero, zero)

        def pin(index: int) -> Tensor:
            # Upstream selects with torch.where; a 0/1 blend gives the same values and avoids a Select that
            # broadcasts (1, 1, H) modulations per token, which the OpenVINO GPU plugin (2026.5) computes
            # wrongly or aborts with CL_OUT_OF_RESOURCES.
            return step[index] + committed * (clean[index] - step[index])

        prepared_step = inf._PreparedStep(
            early_video=tuple(step[0:3]),
            early_action=(pin(3), pin(4), pin(5)),
            single_video=tuple(step[6:9]),
            single_action=(pin(9), pin(10), pin(11)),
            final_video_shift=step[12],
            final_video_scale=step[13],
            final_action_shift=pin(14),
            final_action_scale=pin(15),
        )
        request = inf._PreparedRequest(
            batch_size=1,
            dtype=txt.dtype,
            device=txt.device,
            txt_len=txt.shape[1],
            video_len=video.shape[1],
            video_cond_len=video_cond.shape[1],
            action_len=action.shape[1],
            action_cond_len=action_cond.shape[1],
            txt=txt,
            video_cond=video_cond,
            action_cond=action_cond,
            rope=rope,
            single_txt=tuple(modulations[0:3]),
            single_video_cond=tuple(modulations[3:6]),
            single_action_cond=tuple(modulations[6:9]),
            vector_embedding=vector_embedding,
        )
        return model._forward_math(request, prepared_step, video, action)


class VaeEncoderGraph(nn.Module):
    """The video VAE's single-frame encode (``VideoVAE.encode_frame``) on a float32 frame."""

    def __init__(self, vae_model: nn.Module) -> None:
        """Wrap a ``ViTNormInference`` (``VideoVAE.module``)."""
        super().__init__()
        self.model = vae_model.model

    def forward(self, frame: Tensor) -> Tensor:
        """Encode one frame.

        Returns:
            Normalized latent ``(1, 96, 1, Hc/32, Wc/32)``.
        """
        return self.model.encode(frame[:, :, None])


def openvino_runner(compiled: Any, names: tuple[tuple[str, ...], tuple[str, ...]]) -> GraphRunner:
    """Run a compiled OpenVINO graph with named float32 inputs and outputs.

    Returns:
        A callable from named inputs to named outputs (CPU tensors).
    """
    import numpy as np

    inputs, outputs = names
    request = compiled.create_infer_request()

    def run(feed: Mapping[str, Tensor]) -> dict[str, Tensor]:
        request.infer({
            name: np.ascontiguousarray(feed[name].detach().cpu().numpy(), dtype=np.float32) for name in inputs
        })
        return {name: torch.from_numpy(request.get_tensor(name).data.copy()) for name in outputs}

    return run


def torch_runner(graph: nn.Module, names: tuple[tuple[str, ...], tuple[str, ...]]) -> GraphRunner:
    """Run a graph wrapper eagerly with named inputs and outputs (the export's float32 reference).

    Returns:
        A callable from named inputs to named outputs.
    """
    inputs, outputs = names

    @torch.no_grad()
    def run(feed: Mapping[str, Tensor]) -> dict[str, Tensor]:
        result = graph(*(feed[name] for name in inputs))
        result = (result,) if isinstance(result, Tensor) else result
        return dict(zip(outputs, result, strict=True))

    return run


# ------------------------------------------------------------------------------------- shims
class Float32VideoVAE:
    """``VideoVAE`` stand-in that encodes single frames in float32 (upstream feeds bfloat16 frames)."""

    def __init__(self, module: nn.Module) -> None:
        """Hold a ``ViTNormInference`` already cast to float32."""
        self._module = module

    @property
    def module(self) -> nn.Module:
        """The wrapped ``ViTNormInference``."""
        return self._module

    @torch.inference_mode()
    def encode_frame(self, frame: Tensor) -> Tensor:
        """``(B, 3, H, W)`` -> ``(B, 96, 1, H // 32, W // 32)``, as ``VideoVAE.encode_frame``.

        Returns:
            The normalized latent.
        """
        return self._module.encode(frame.float()[:, :, None], chunked_encode=False)


class GraphVideoVAE:
    """``VideoVAE`` stand-in whose single-frame encode runs the ``vae_encoder`` graph."""

    def __init__(self, run: GraphRunner) -> None:
        """Wrap a ``vae_encoder`` runner."""
        self._run = run

    def encode_frame(self, frame: Tensor) -> Tensor:
        """``(B, 3, H, W)`` -> ``(B, 96, 1, H // 32, W // 32)``.

        Returns:
            The normalized latent (float32).
        """
        return torch.cat([self._run({"frame": item[None].float()})["latent"] for item in frame])

    def encode(self, video: Tensor) -> Tensor:
        """Multi-frame encodes are training-only (inference encodes single frames).

        Raises:
            NotImplementedError: Always.
        """
        msg = f"the OpenVINO video VAE encodes single frames only, got {tuple(video.shape)}"
        raise NotImplementedError(msg)


class PreparedGraphDiT(nn.Module):
    """``BF16InferenceDiT``'s prepared-inference API backed by the three DiT graphs.

    Holds a one-element CPU parameter so ``FluxActionPolicy.device`` resolves to the host, where the
    solver state lives; graph inputs and outputs are float32.
    """

    def __init__(
        self,
        *,
        text: GraphRunner,
        observation: GraphRunner,
        step: GraphRunner,
        rope: nn.Module,
        action_key: str,
        text_length: int | None = None,
    ) -> None:
        """Wire the graph runners and the host RoPE embedder (*text_length*: the graphs' static text length)."""
        super().__init__()
        self._text_length = text_length
        self.anchor = nn.Parameter(torch.zeros(1), requires_grad=False)
        self._text = text
        self._observation = observation
        self._step = step
        self._rope = rope
        self._action_key = action_key
        self._compiled_hot = None  # upstream checks it before marking CUDA graph steps

    def prepare_text(self, ctx: Tensor, ctx_ids: Tensor, vector: Tensor) -> dict[str, Tensor]:
        """Text phase (cached per caption by the policy).

        Returns:
            Text-phase outputs plus the text RoPE table.

        Raises:
            ValueError: If the context length differs from the graphs' static text length.
        """
        if self._text_length is not None and ctx.shape[1] != self._text_length:
            msg = (
                f"The caption encodes to {ctx.shape[1]} text tokens, but this OpenVINO package was exported for "
                f"{self._text_length} (captions are padded to multiples of 80 tokens); use a shorter caption "
                "or a history-profile checkpoint, whose text length is fixed."
            )
            raise ValueError(msg)
        text_rope = self._rope(ctx_ids)
        result = self._text({"ctx": ctx.float(), "text_rope": text_rope, "vector": vector.float()})
        return {**result, "text_rope": text_rope}

    def prepare_observation(
        self,
        text: Mapping[str, Tensor],
        *,
        video_ids: Tensor,
        video_cond: Tensor,
        video_cond_ids: Tensor,
        action_ids: Tensor,
        action_cond: Tensor,
        action_cond_ids: Tensor,
    ) -> dict[str, Tensor]:
        """Observation phase for one request.

        Returns:
            Every tensor the step graph takes besides timesteps and the noisy streams.
        """
        video_cond_rope = self._rope(video_cond_ids)
        action_cond_rope = self._rope(action_cond_ids)
        result = self._observation({
            "video_cond": video_cond.float(),
            "video_cond_rope": video_cond_rope,
            "action_cond": action_cond.float(),
            "action_cond_rope": action_cond_rope,
            **{name: text[name] for name in OBSERVATION_INPUTS[4:]},
        })
        rope = torch.cat(
            (text["text_rope"], self._rope(video_ids), video_cond_rope, self._rope(action_ids), action_cond_rope),
            dim=2,
        )
        request = {name: text[name] for name in STEP_INPUTS if name in text}
        request.update(result)
        request["rope"] = rope
        request["action_len"] = torch.tensor(action_ids.shape[1])
        return request

    def prepare_steps(  # ruff: ignore[no-self-use]
        self,
        request: Mapping[str, Tensor],
        video_timesteps: Tensor,
        action_timesteps: Tensor,
        action_prefix: int = 0,
    ) -> list[dict[str, Tensor]]:
        """Per-step timesteps; the first *action_prefix* action tokens keep timestep 0 (RTC).

        Returns:
            One feed per denoising step.
        """
        length = int(request["action_len"])
        committed = (torch.arange(length) < action_prefix).float()[None, :, None]
        table = inf._timestep_embedding  # host float32 sinusoid; the graph would lose it in float16
        return [
            {
                "video_timestep": table(video_timesteps[index].reshape(1).float().cpu()),
                "action_timestep": table(action_timesteps[index].reshape(1).float().cpu()),
                "action_committed": committed,
            }
            for index in range(video_timesteps.numel())
        ]

    def forward_prepared(
        self,
        request: Mapping[str, Tensor],
        step: Mapping[str, Tensor],
        *,
        video: Tensor,
        action: Tensor,
    ) -> dict[str, Tensor]:
        """Denoiser call of one step.

        Returns:
            ``{"x_video": ..., "x_<modality>": ...}`` velocities.
        """
        feed = {name: request[name] for name in STEP_INPUTS[:14]}
        feed.update(step)
        feed["video"] = video.float()
        feed["action"] = action.float()
        result = self._step(feed)
        return {"x_video": result["video_velocity"], self._action_key: result["action_velocity"]}

    def forward(self, *_args: Any, **_kwargs: Any) -> None:  # ruff: ignore[no-self-use]
        """Reference-path calls are not supported.

        Raises:
            RuntimeError: Always.
        """
        msg = "use prepare_text/prepare_observation/prepare_steps/forward_prepared"
        raise RuntimeError(msg)


def sample_prepared(
    policy: Any,  # FluxActionPolicy
    *,
    flow: dict[str, Tensor],
    fixed: dict[str, Tensor],
    caption: str,
    ctx_c: tuple[Tensor, Tensor],
    ctx_uc: tuple[Tensor, Tensor] | None,
    guidance: dict[str, float],
    committed: Tensor | None = None,
) -> dict[str, Tensor]:
    """``FluxActionPolicy._sample_prepared`` over :class:`PreparedGraphDiT`, keeping the solver state float32.

    Same phases, timestep grids, CFG combination and RTC handling as upstream. Upstream casts the solver
    state to bfloat16 at the model boundary because its prepared weights are bfloat16; the graphs take
    float32, so the state goes in unrounded (what the float32 reference path does too).

    Returns:
        The denoised ``flow`` streams.
    """
    cfg, model = policy.config, policy.dit
    action_key = f"x_{policy.modality}"
    cond_key = f"{action_key}_cond"
    vector = fixed["vector"]

    def prepare(caption_key: str, ctx: tuple[Tensor, Tensor]) -> dict[str, Tensor]:
        text = policy._prepared_text(caption_key, ctx, vector)
        return model.prepare_observation(
            text,
            video_ids=fixed["x_video_ids"],
            video_cond=fixed["x_video_cond"],
            video_cond_ids=fixed["x_video_cond_ids"],
            action_ids=fixed[f"{action_key}_ids"],
            action_cond=fixed[cond_key],
            action_cond_ids=fixed[f"{cond_key}_ids"],
        )

    request = prepare(caption, ctx_c)
    negative_request = prepare("", ctx_uc) if ctx_uc is not None else None
    if cfg.sampler == "cosmos_unipc":
        _, ticks = sampling.cosmos_unipc_schedule(cfg.num_inference_steps, cfg.sampler_shift)
        times = ticks.to(dtype=torch.float32) / 1000.0
    else:
        grid = torch.linspace(1.0, 0.0, cfg.num_inference_steps + 1)
        times = sampling.timeshift(cfg.sampler_shift, grid)[:-1].float()
    n_prefix = 0 if committed is None else committed.shape[1]
    steps = model.prepare_steps(request, times, times, action_prefix=n_prefix)
    phase = 0

    def predict(samples: dict[str, Tensor], _t: object) -> dict[str, Tensor]:
        nonlocal phase
        inputs = {"video": samples["x_video"].float(), "action": samples[action_key].float().clone()}
        if n_prefix:
            inputs["action"][:, :n_prefix] = committed.float()
        if negative_request is None:
            result = model.forward_prepared(request, steps[phase], **inputs)
        else:
            negative = model.forward_prepared(negative_request, steps[phase], **inputs)
            positive = model.forward_prepared(request, steps[phase], **inputs)
            result = {key: negative[key] + guidance[key] * (positive[key] - negative[key]) for key in flow}
        phase += 1
        result = {key: value.float() for key, value in result.items()}
        if n_prefix:
            result[action_key][:, :n_prefix] = 0.0  # no velocity: the committed tokens stay where they are
        return result

    if cfg.sampler == "cosmos_unipc":
        return sampling.cosmos_unipc_order2(flow, predict, n_steps=cfg.num_inference_steps, shift=cfg.sampler_shift)
    return sampling.euler(flow, predict, n_steps=cfg.num_inference_steps, alpha=cfg.sampler_shift)


__all__ = [
    "DIT_OBSERVATION",
    "DIT_STEP",
    "DIT_TEXT",
    "GRAPHS",
    "GRAPH_IO",
    "VAE_ENCODER",
    "Float32VideoVAE",
    "GraphVideoVAE",
    "ObservationGraph",
    "PreparedGraphDiT",
    "StepGraph",
    "TextGraph",
    "VaeEncoderGraph",
    "openvino_runner",
    "prepared_dims",
    "prepared_dit",
    "rope_embedder",
    "sample_prepared",
    "torch_runner",
]
