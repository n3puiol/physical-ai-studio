# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Plugin-side overrides that make pinned ``flux-action`` code exportable to OpenVINO.

Applied only inside the OpenVINO worker processes; upstream sources are never edited. Each override keeps
the upstream math and changes only how it is expressed:

- NATTEN has no exportable PyTorch path (its ``flex-fna`` backend needs ``torch.compile`` and ``reference``
  is a C++ kernel), so the video VAE's ``na2d``/``na3d`` are replaced by a gather-based neighborhood
  attention in plain PyTorch with NATTEN's window semantics (stride 1, dilation 1, edge-clamped windows,
  causal time). A stub ``natten`` package lets ``flux_action.models.video_vae`` import without the wheel.
- The VAE applies its q/k ``RMSNorm`` to rank-6 tensors, which the OpenVINO GPU plugin cannot lay out; the
  norm runs on a rank-4 view instead (same values).
- RoPE tables are computed on the host from the integer position ids (upstream mixes int64 ids with float64
  frequencies, which OpenVINO's Einsum rejects). The exported DiT graphs take the tables as inputs: the
  prepared DiT's ``pe_embedder`` becomes a pass-through while tracing.
- The timestep sinusoid (``cos/sin(1000 t f)``) is computed on the host in float32, as upstream does under
  disabled autocast: arguments up to 1000 rad do not survive the GPU's float16 execution. The step graph
  takes the 256-d table; ``_timestep_embedding`` passes a 2-D table through unchanged.

Imports nothing from ``physicalai``.
"""

from __future__ import annotations

import sys
import types
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from collections.abc import Sequence

_APPLIED = False


def _axis_window(length: int, kernel: int, *, causal: bool) -> tuple[np.ndarray, np.ndarray]:
    """Key index and validity of every ``(query, window offset)`` pair along one axis.

    Returns:
        ``(length, kernel)`` int64 key indices and boolean validity (causal windows start before 0).

    Raises:
        ValueError: If the kernel is larger than the axis, which NATTEN rejects as well.
    """
    if kernel > length:
        msg = f"neighborhood kernel {kernel} is larger than the input axis {length}"
        raise ValueError(msg)
    query = np.arange(length)[:, None]
    offset = np.arange(kernel)[None, :]
    if causal:
        index = query - (kernel - 1) + offset  # [i - k + 1, i]
        return np.maximum(index, 0), index >= 0
    start = np.clip(query - kernel // 2, 0, length - kernel)  # windows shift inward at the borders
    return start + offset, np.ones((length, kernel), dtype=bool)


def neighborhood_attention(  # ruff: ignore[too-many-locals]
    query: Tensor,
    key: Tensor,
    value: Tensor,
    kernel_size: Sequence[int],
    is_causal: Sequence[bool] | None = None,
    scale: float | None = None,
) -> Tensor:
    """Neighborhood attention over ``(B, *spatial, heads, head_dim)`` tensors, NATTEN's layout.

    Neighbor tables depend only on shapes and are built with NumPy, so tracing bakes them in as constants.
    Scores and the weighted sum run as rank-4 batched matmuls, a layout every OpenVINO plugin supports.

    Returns:
        Attention output with the shape and dtype of *query*.

    Raises:
        ValueError: If there is no spatial axis or a kernel is larger than its axis.
    """
    spatial = tuple(query.shape[1:-2])
    ndim = len(spatial)
    causal = list(is_causal) if is_causal is not None else [False] * ndim
    batch, heads, dim = query.shape[0], query.shape[-2], query.shape[-1]
    flat: np.ndarray | None = None
    valid: np.ndarray | None = None
    stride = 1
    for axis in reversed(range(ndim)):
        index, ok = _axis_window(spatial[axis], kernel_size[axis], causal=causal[axis])
        shape = [1] * (2 * ndim)
        shape[axis] = spatial[axis]
        shape[ndim + axis] = kernel_size[axis]
        term = (index * stride).reshape(shape)
        flat = term if flat is None else flat + term
        valid = ok.reshape(shape) if valid is None else valid & ok.reshape(shape)
        stride *= spatial[axis]
    if flat is None or valid is None:
        msg = "neighborhood attention needs at least one spatial axis"
        raise ValueError(msg)
    tokens = stride
    window = int(np.prod(kernel_size))
    gather = torch.from_numpy(np.ascontiguousarray(flat.reshape(tokens * window))).to(query.device)
    mask = np.ascontiguousarray(np.broadcast_to(valid, (*spatial, *kernel_size)).reshape(tokens, window))

    keys = key.reshape(batch, tokens, heads, dim).index_select(1, gather).reshape(batch, tokens, window, heads, dim)
    values = value.reshape(batch, tokens, heads, dim).index_select(1, gather)
    values = values.reshape(batch, tokens, window, heads, dim)
    q = query.float().reshape(batch * tokens, heads, 1, dim)
    k = keys.float().permute(0, 1, 3, 4, 2).reshape(batch * tokens, heads, dim, window)
    scores = torch.matmul(q, k).reshape(batch, tokens, heads, window) * (dim**-0.5 if scale is None else scale)
    if not mask.all():
        invalid = torch.from_numpy(~mask).to(query.device)
        scores = scores.masked_fill(invalid[None, :, None, :], float("-inf"))
    weights = scores.softmax(-1).reshape(batch * tokens, heads, 1, window)
    v = values.float().permute(0, 1, 3, 2, 4).reshape(batch * tokens, heads, window, dim)
    out = torch.matmul(weights, v).reshape(batch, tokens, heads, dim)
    return out.to(query.dtype).reshape(query.shape)


def na2d(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    kernel_size: Sequence[int],
    is_causal: Sequence[bool] | None = None,
    scale: float | None = None,
    **_: Any,  # NATTEN backend options (attention_kwargs, ...) have no meaning here.
) -> Tensor:
    """Drop-in for ``natten.functional.na2d`` (stride 1, dilation 1).

    Returns:
        Attention output ``(B, H, W, heads, head_dim)``.
    """
    return neighborhood_attention(query, key, value, kernel_size, is_causal, scale)


def na3d(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    kernel_size: Sequence[int],
    is_causal: Sequence[bool] | None = None,
    scale: float | None = None,
    **_: Any,
) -> Tensor:
    """Drop-in for ``natten.functional.na3d`` (stride 1, dilation 1).

    Returns:
        Attention output ``(B, T, H, W, heads, head_dim)``.
    """
    return neighborhood_attention(query, key, value, kernel_size, is_causal, scale)


def _install_natten_stub() -> None:
    """Register a minimal ``natten`` package so ``flux_action.models.video_vae`` imports without the wheel."""
    if "natten" in sys.modules:
        return
    package = types.ModuleType("natten")
    functional = types.ModuleType("natten.functional")
    backends = types.ModuleType("natten.backends")
    functional.na2d = na2d  # type: ignore[attr-defined]
    functional.na3d = na3d  # type: ignore[attr-defined]
    for probe in ("can_run_cutlass_blackwell_fna", "can_run_cutlass_hopper_fna", "can_run_cutlass_fna"):
        setattr(backends, probe, lambda *_args, **_kwargs: False)
    package.functional = functional  # type: ignore[attr-defined]
    package.backends = backends  # type: ignore[attr-defined]
    package.__version__ = "0+physicalai.openvino.stub"  # type: ignore[attr-defined]
    sys.modules.update({"natten": package, "natten.functional": functional, "natten.backends": backends})


def _qkv_rank4(self: Any, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """``Natten3D._qkv`` with the q/k RMSNorm applied to a rank-4 view (same values as upstream).

    Returns:
        ``q``, ``k``, ``v`` of shape ``(B, T, H, W, heads, head_dim)``.
    """
    b, t, h, w, _ = x.shape
    q, k, v = self.qkv(x).reshape(b, t * h * w, 3, self.num_heads, self.head_dim).unbind(2)
    if self.qk_norm:
        q = self.q_norm(q)
        k = self.k_norm(k)
    shape = (b, t, h, w, self.num_heads, self.head_dim)
    return q.reshape(shape), k.reshape(shape), v.reshape(shape)


def _timestep_embedding_or_table(timestep: Tensor, dim: int = 256) -> Tensor:
    """Upstream ``_timestep_embedding`` for ``(B,)`` timesteps; a ``(B, dim)`` table passes through.

    Returns:
        The ``(B, dim)`` sinusoidal timestep embedding.
    """
    if timestep.ndim == 2:  # ruff: ignore[magic-value-comparison]
        return timestep
    return _UPSTREAM_TIMESTEP_EMBEDDING(timestep, dim)


_UPSTREAM_TIMESTEP_EMBEDDING: Any = None


def apply() -> None:
    """Install the overrides (idempotent). Call before importing ``flux_action.models.video_vae``."""
    global _APPLIED, _UPSTREAM_TIMESTEP_EMBEDDING  # ruff: ignore[global-statement]
    if _APPLIED:
        return
    _install_natten_stub()
    import flux_action.models.transformer_inf_bf16 as prepared
    from flux_action.models import video_vae

    _UPSTREAM_TIMESTEP_EMBEDDING = prepared._timestep_embedding
    prepared._timestep_embedding = _timestep_embedding_or_table

    video_vae.na2d = na2d
    video_vae.na3d = na3d
    video_vae._natten_attention_kwargs = lambda *_args, **_kwargs: {}
    video_vae.Natten3D._qkv = _qkv_rank4
    _APPLIED = True


class RopePassthrough(nn.Module):
    """Stands in for the prepared DiT's ``pe_embedder`` while tracing: graphs receive RoPE tables, not ids."""

    def forward(self, table: Tensor) -> Tensor:  # ruff: ignore[no-self-use]
        """Return the precomputed table unchanged.

        Returns:
            *table*.
        """
        return table


__all__ = ["RopePassthrough", "apply", "na2d", "na3d", "neighborhood_attention"]
