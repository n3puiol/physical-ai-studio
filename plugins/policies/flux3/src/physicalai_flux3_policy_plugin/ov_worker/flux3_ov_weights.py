# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Per-graph checkpoint weights for the OpenVINO export, at the checkpoint's precision.

The export never builds the PyTorch DiT in float32 nor holds all of it at once. Upstream's prepared DiT is
built on the meta device, each of its parameters gets an :class:`Upcast` parametrization (the graphs compute in
float32 while the weights stay ``bfloat16``/``float16``), and each graph loads only the parameters it uses from
``model.safetensors`` (:func:`graph_parameters`), packing the fused input projections the way upstream's
``_pack_for_inference`` does. ``ov.convert_model`` keeps such weights as 16-bit constants with a ``Convert``
and shares their memory with PyTorch, so a graph costs about 2 bytes per parameter before NNCF compression.

Imports nothing from ``physicalai`` or ``flux_action``.
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import resource
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn
from torch.nn.utils import parametrize

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from pathlib import Path

VAE_ENCODER = "vae_encoder"
DIT_TEXT = "dit_text"
DIT_OBSERVATION = "dit_observation"
DIT_STEP = "dit_step"
CHECKPOINT_PREFIX = "dit."
PACKED_SUFFIX = "in_proj_weight"
PACKED_PARTS = ("q_proj", "k_proj", "v_proj", "mlp_in")
VIDEO = "video"
VIDEO_COND = "video_cond"
# Weights the graphs do not use as plain matmul operands on activations: the timestep MLP also embeds the
# constant t = 0 (its branch must fold to a constant, as in a float32 export: OpenVINO keeps 16-bit weights
# behind an unfoldable decompression and its CPU plugin rejects a compressed MatMul on constant inputs), and
# the final layers' adaLN weight is sliced into shift and scale before use. Held in float32, like 1-D scales.
FLOAT32_PREFIXES = ("time_in.",)
FLOAT32_SUFFIXES = (".adaLN_modulation.1.weight",)


def graph_prefixes(graph: str, action: str) -> tuple[str, ...]:
    """Parameter-name prefixes of upstream's prepared DiT (``BF16InferenceDiT``) that *graph* reads.

    ``dit_text`` is ``_prepare_text_math``, ``dit_observation`` ``_prepare_observation_math`` and ``dit_step``
    ``_prepare_step_math`` folded into ``_forward_math``; *action* is the action stream (``action``), whose
    conditioning stream is ``<action>_cond``.

    Returns:
        Name prefixes, each ending with a dot.

    Raises:
        ValueError: If *graph* is not one of the three DiT graphs.
    """
    cond = f"{action}_cond"
    if graph == DIT_TEXT:
        streams = ("txt", VIDEO_COND, cond)
        return (
            "vector_in.",
            "time_in.",
            "txt_in.",
            "txt_mode_blocks.",
            *(f"early_stream_modulations.{name}." for name in streams),
            *(f"single_stream_modulations.{name}." for name in streams),
        )
    if graph == DIT_OBSERVATION:
        return tuple(f"{group}.{name}." for group in ("emb_in", "content_mode_blocks") for name in (VIDEO_COND, cond))
    if graph == DIT_STEP:
        groups = ("emb_in", "early_stream_modulations", "single_stream_modulations", "content_mode_blocks")
        return (
            "time_in.",
            "single_blocks.",
            *(f"{group}.{name}." for group in (*groups, "final_layer") for name in (VIDEO, action)),
        )
    msg = f"{graph!r} is not a DiT graph."
    raise ValueError(msg)


def graph_parameters(names: Iterable[str], graph: str, action: str) -> list[str]:
    """The parameters among *names* that *graph* reads (see :func:`graph_prefixes`).

    Returns:
        The selected names, in the order given.
    """
    prefixes = graph_prefixes(graph, action)
    return [name for name in names if name.startswith(prefixes)]


def storage_dtype(weights: str, checkpoint_dtype: torch.dtype) -> torch.dtype:
    """Dtype the export holds a graph's weights in.

    ``fp32`` and ``fp16`` packages store their weights in that precision, so they are held so; the
    compressed formats (``int8_asym``, ``int4_sym``) are computed from the checkpoint's own values.

    Returns:
        The PyTorch dtype.
    """
    if weights == "fp32":
        return torch.float32
    if weights == "fp16":
        return torch.float16
    return checkpoint_dtype


def parameter_dtype(name: str, shape: torch.Size | tuple[int, ...], default: torch.dtype) -> torch.dtype:
    """Dtype the export holds parameter *name* in.

    float32 for vectors and the weights named by :data:`FLOAT32_PREFIXES`/:data:`FLOAT32_SUFFIXES` (well
    under 1% of the DiT), else *default*.

    Returns:
        The PyTorch dtype.
    """
    if len(shape) <= 1 or name.startswith(FLOAT32_PREFIXES) or name.endswith(FLOAT32_SUFFIXES):
        return torch.float32
    return default


class Upcast(nn.Module):
    """Parametrization computing with a float32 view of a weight stored in another float dtype.

    A weight that the current graph did not load is an empty tensor; reading it is an error that names it.
    """

    def __init__(self, name: str) -> None:
        """Remember the parameter's name for error messages."""
        super().__init__()
        self.name = name

    def forward(self, weight: Tensor) -> Tensor:
        """Upcast *weight*.

        Returns:
            *weight* as float32.

        Raises:
            RuntimeError: If the weight is not loaded.
        """
        if weight.numel() == 0:
            msg = f"weight {self.name!r} is read by a graph that does not load it"
            raise RuntimeError(msg)
        return weight.float()


class WeightSlots:
    """Loads and frees the parameters of a module whose weights live in a checkpoint.

    Every parameter of *module* is parametrized with :class:`Upcast` and emptied; :meth:`load` fills the
    named ones and :meth:`unload` empties them again.
    """

    def __init__(self, module: nn.Module) -> None:
        """Parametrize *module* (which may live on the meta device) and empty all of its parameters."""
        self._shapes: dict[str, torch.Size] = {}
        self._slots: dict[str, Any] = {}
        for name, param in list(module.named_parameters()):
            owner_name, _, attr = name.rpartition(".")
            owner = module.get_submodule(owner_name)
            self._shapes[name] = param.shape
            parametrize.register_parametrization(owner, attr, Upcast(name), unsafe=True)
            self._slots[name] = owner.parametrizations[attr]
        self.unload(self._slots)

    @property
    def names(self) -> list[str]:
        """Parameter names (unparametrized spelling, e.g. ``single_blocks.0.in_proj_weight``)."""
        return list(self._slots)

    def load(self, source: CheckpointWeights, names: Iterable[str], dtype: torch.dtype) -> None:
        """Load *names* from *source* as *dtype* (as :func:`parameter_dtype` assigns it per parameter).

        Raises:
            ValueError: If a loaded tensor does not have the parameter's shape.
        """
        for name in names:
            tensor = source.tensor(name, parameter_dtype(name, self._shapes[name], dtype))
            if tensor.shape != self._shapes[name]:
                msg = f"{name}: checkpoint shape {tuple(tensor.shape)}, model shape {tuple(self._shapes[name])}"
                raise ValueError(msg)
            self._slots[name].original = nn.Parameter(tensor, requires_grad=False)

    def unload(self, names: Iterable[str] | None = None) -> None:
        """Free *names* (all parameters by default)."""
        for name in self.names if names is None else list(names):
            self._slots[name].original = nn.Parameter(torch.empty(0), requires_grad=False)

    def loaded_bytes(self) -> int:
        """Bytes of the currently loaded weights.

        Returns:
            The total size of the loaded tensors.
        """
        return sum(slot.original.nbytes for slot in self._slots.values())


class CheckpointWeights:
    """Lazy reader of the ``dit.`` tensors of a standalone FLUX 3 ``model.safetensors``."""

    def __init__(self, path: str | Path, prefix: str = CHECKPOINT_PREFIX) -> None:
        """Open *path* (tensors are read on demand)."""
        from safetensors import safe_open

        self._file = safe_open(str(path), framework="pt")
        self._prefix = prefix
        self._keys = frozenset(key.removeprefix(prefix) for key in self._file.keys() if key.startswith(prefix))  # ruff: ignore[in-dict-keys]

    def keys(self) -> frozenset[str]:
        """Checkpoint names without the prefix.

        Returns:
            The names.
        """
        return self._keys

    def dtype(self) -> torch.dtype:
        """The checkpoint's floating-point dtype.

        Returns:
            The dtype of its floating-point tensors.

        Raises:
            ValueError: If the tensors do not share one floating-point dtype.
        """
        found = {self._file.get_slice(self._prefix + key).get_dtype() for key in self._keys}
        floating = {_SAFETENSORS_FLOATS[name] for name in found if name in _SAFETENSORS_FLOATS}
        if len(floating) != 1:
            msg = f"expected one floating-point weight dtype, found {sorted(found)}"
            raise ValueError(msg)
        return floating.pop()

    def in_channels(self) -> dict[str, int]:
        """Input channels per stream, read from the ``emb_in`` weights (as upstream's ``from_state_dict``).

        Returns:
            Stream name -> channels.
        """
        return {
            key.removeprefix("emb_in.").removesuffix(".weight"): int(
                self._file.get_slice(self._prefix + key).get_shape()[1],
            )
            for key in sorted(self._keys)
            if key.startswith("emb_in.") and key.endswith(".weight")
        }

    def tensor(self, name: str, dtype: torch.dtype) -> Tensor:
        """Read prepared-model parameter *name* as *dtype*.

        ``<block>.in_proj_weight`` is the concatenation of the block's q, k, v and MLP-input weights, as upstream
        ``pack_input_projection`` builds it.

        Returns:
            A contiguous CPU tensor.
        """
        owner, _, attr = name.rpartition(".")
        if attr == PACKED_SUFFIX:
            parts = [self._read(f"{owner}.{part}.weight", dtype) for part in PACKED_PARTS]
            packed = torch.cat(parts, dim=0)
            del parts
            return packed
        return self._read(name, dtype)

    def _read(self, key: str, dtype: torch.dtype) -> Tensor:
        tensor = self._file.get_tensor(self._prefix + key)
        return tensor if tensor.dtype == dtype else tensor.to(dtype)


_SAFETENSORS_FLOATS = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64}


def release_memory() -> None:
    """Collect garbage and hand freed heap pages back to the OS (glibc ``malloc_trim``)."""
    gc.collect()
    with contextlib.suppress(OSError, AttributeError):  # not glibc
        ctypes.CDLL("libc.so.6").malloc_trim(0)


def peak_rss_gb() -> float:
    """Peak resident set size of this process so far (Linux reports ``ru_maxrss`` in KiB).

    Returns:
        The peak in GiB, rounded to 10 MiB.
    """
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)


def replay(outputs: Mapping[str, list[dict[str, Tensor]]], name: str) -> Any:
    """A graph runner returning *name*'s recorded outputs in call order (staged prediction, second pass).

    Returns:
        The runner.
    """
    pending = iter(outputs[name])

    def run(_feed: Any) -> dict[str, Tensor]:
        try:
            return next(pending)
        except StopIteration:
            msg = f"{name} was called more often than in the recorded pass"
            raise RuntimeError(msg) from None

    return run


__all__ = [
    "DIT_OBSERVATION",
    "DIT_STEP",
    "DIT_TEXT",
    "VAE_ENCODER",
    "CheckpointWeights",
    "Upcast",
    "WeightSlots",
    "graph_parameters",
    "graph_prefixes",
    "parameter_dtype",
    "peak_rss_gb",
    "release_memory",
    "replay",
    "storage_dtype",
]
