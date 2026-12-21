# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Run Ora with OpenVINO on an Intel GPU or on CPU.

The language model keeps its history in 64 state variables: keys and values of the 8 attention
layers, and convolution and recurrent states of the 24 recurrent layers. Eviction puts the 16
key and value variables back to what they were after the last kept turn, and leaves the rest alone.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from backend_base import TokenBackend

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

LANGUAGE_MODEL = "openvino_language_model.xml"
TEXT_EMBEDDINGS = "openvino_text_embeddings_model.xml"
VISION_PATCHES = "openvino_vision_embeddings_model.xml"
VISION_POSITIONS = "openvino_vision_embeddings_pos_model.xml"
VISION_ENCODER = "openvino_vision_embeddings_merger_model.xml"

_ATTENTION_STATES = ("cache_params.past.key.", "cache_params.past.value.")
_ROPE_BASE = 10000.0
# CPU reports "u8" for a gate it fuses with its INT8 weights, although it computes in FP32.
_HALF_PRECISIONS = {"f16", "bf16"}


class OpenVinoBackend(TokenBackend):
    """Score tokens with an exported OpenVINO model."""

    def __init__(self, checkpoint: Path, *, device: str, **options: Any) -> None:
        """Compile the exported models in *checkpoint* for *device*.

        Raises:
            RuntimeError: If the language model lacks the expected attention states, or the device
                would compute its decay gates in FP16.
        """
        import openvino as ov

        core = ov.Core()
        device = select_device(core, device)
        super().__init__(checkpoint, device=device, input_device="cpu", **options)
        self._ov = ov
        config = self._adapter._hf_config
        self._images = _ImageEncoder(core, checkpoint, device, config.vision_config)
        # A plain table lookup: CPU avoids a second copy of 2 GB in GPU memory.
        self._text = core.compile_model(checkpoint / TEXT_EMBEDDINGS, "CPU")
        # Server CPUs otherwise compute in BF16, which has not been checked.
        precision = {"INFERENCE_PRECISION_HINT": "f32"} if device == "CPU" else {}
        compiled = core.compile_model(checkpoint / LANGUAGE_MODEL, device, precision)
        layers = config.text_config.layer_types
        check_gate_precision(compiled.get_runtime_model(), layers.count("linear_attention"))
        self._model = compiled.create_infer_request()
        self._attention = [state for state in self._model.query_state() if state.name.startswith(_ATTENTION_STATES)]
        expected = 2 * layers.count("full_attention")
        if len(self._attention) != expected:
            msg = f"Expected {expected} attention states in the exported model, got {len(self._attention)}."
            raise RuntimeError(msg)
        self.reset()

    @property
    def attention_tokens(self) -> int:
        """Tokens currently held by the full-attention layers."""
        return self._tokens

    def _clear_history(self) -> None:
        self._model.reset_state()
        self._kept: list[Any] = []
        self._tokens = self._kept_tokens = 0

    def _embed_prompt(self, input_ids: Any, pixel_values: Any, image_grid_thw: Any) -> np.ndarray:
        ids = input_ids.numpy()
        embeddings = np.array(self._text(ids)[0])
        embeddings[ids == self._image_token] = self._images(pixel_values.float().numpy(), image_grid_thw.numpy())
        return embeddings

    def _embed_tokens(self, tokens: Sequence[int]) -> np.ndarray:
        return self._text(np.array([tokens], dtype=np.int64))[0]

    def _forward(self, embeddings: np.ndarray, positions: np.ndarray) -> np.ndarray:
        self._tokens += embeddings.shape[1]
        axes = positions[:, None].astype(np.int64)
        self._model.infer({
            "inputs_embeds": embeddings,
            # Evicted turns are gone from the states, so everything left is visible.
            "attention_mask": np.ones((1, self._tokens), dtype=np.int64),
            # Text position first, then time, height and width.
            "position_ids": np.concatenate([axes[:1], axes]),
            "beam_idx": np.zeros(1, dtype=np.int32),
        })
        return np.array(self._model.get_tensor("logits").data[0, -1], dtype=np.float32)

    def _keep_turn(self) -> None:
        self._kept = [self._ov.Tensor(np.array(state.state.data)) for state in self._attention]
        self._kept_tokens = self._tokens

    def _evict_turn(self) -> None:
        if self._kept:
            for state, kept in zip(self._attention, self._kept, strict=True):
                state.state = kept
        else:
            for state in self._attention:
                state.reset()
        self._tokens = self._kept_tokens


class _ImageEncoder:
    """Qwen3.5's vision model, exported in three parts with the position arithmetic left to the caller."""

    def __init__(self, core: Any, folder: Path, device: str, config: Any) -> None:
        self._patches = core.compile_model(folder / VISION_PATCHES, device)
        self._positions = core.compile_model(folder / VISION_POSITIONS, "CPU")
        self._encoder = core.compile_model(folder / VISION_ENCODER, device)
        self._merge_size = int(config.spatial_merge_size)
        self._table_side = int(config.num_position_embeddings**0.5)
        self._rotary_size = int(config.hidden_size // config.num_heads // 2)
        self._layouts: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    def __call__(self, pixel_values: np.ndarray, grids: np.ndarray) -> np.ndarray:
        """Encode images one at a time.

        Images do not attend to each other, so this gives the same result as one batch, and it is
        faster because attention cost grows with the square of the number of patches.

        Returns:
            Image embeddings ``(tokens, width)`` in prompt order.
        """
        embeddings, start = [], 0
        for frames, height, width in grids.tolist():
            stop = start + frames * height * width
            learned, rotary = self._layout(height, width)
            hidden = self._patches(pixel_values[start:stop])[0].reshape(stop - start, -1) + learned
            visible = np.zeros((1, stop - start, stop - start), dtype=np.float32)
            result = self._encoder({"hidden_states": hidden, "attention_mask": visible, "rotary_pos_emb": rotary})
            embeddings.append(np.array(result[0]))
            start = stop
        return np.concatenate(embeddings)

    def _layout(self, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
        """Compute position inputs for one image size, in patches.

        Returns:
            Learned position embeddings and rotary angles, one row per patch in the model's patch order.
        """
        if (height, width) not in self._layouts:
            merge = self._merge_size
            blocks = np.arange(height * width).reshape(height // merge, merge, width // merge, merge)
            order = blocks.transpose(0, 2, 1, 3).ravel()
            indices, weights = interpolation(height, width, self._table_side)
            learned = (self._positions(indices)[0] * weights[..., None]).sum(axis=0)[order]
            exponents = np.arange(0, self._rotary_size, 2, dtype=np.float32) / self._rotary_size
            cells = np.stack(np.divmod(order, width), axis=-1)
            angles = (cells[..., None] / _ROPE_BASE**exponents).reshape(order.size, -1)
            self._layouts[height, width] = learned.astype(np.float32), angles.astype(np.float32)
        return self._layouts[height, width]


def interpolation(height: int, width: int, side: int) -> tuple[np.ndarray, np.ndarray]:
    """Map patches onto a square table of learned positions, bilinearly.

    Returns:
        Table rows and their weights, both ``(4, height * width)``.
    """
    rows = np.linspace(0, side - 1, height, dtype=np.float32)
    columns = np.linspace(0, side - 1, width, dtype=np.float32)
    top, left = rows.astype(np.int64), columns.astype(np.int64)
    down, right = rows - top, columns - left
    indices, weights = [], []
    for row, row_weight in ((top, 1 - down), (np.minimum(top + 1, side - 1), down)):
        for column, column_weight in ((left, 1 - right), (np.minimum(left + 1, side - 1), right)):
            indices.append((row[:, None] * side + column).ravel())
            weights.append((row_weight[:, None] * column_weight).ravel())
    return np.stack(indices), np.stack(weights)


def check_gate_precision(model: Any, expected: int) -> None:
    """Check that the compiled language model computes its decay gates in FP32.

    The exporter marks them, but the mark is internal to OpenVINO and another version could ignore
    it. In FP16 their error grows during an episode without any other sign.

    Args:
        model: Compiled runtime graph.
        expected: Number of recurrent layers, each with one gate.

    Raises:
        RuntimeError: If a gate runs in half precision or cannot be found.
    """
    found = set()
    for node in model.get_ops():
        info = {key: str(node.get_rt_info()[key].value) for key in ("originalLayersNames", "runtimePrecision")}
        gates = {name for name in info["originalLayersNames"].split(",") if "softplus" in name.lower()}
        found |= gates
        if gates and info["runtimePrecision"] in _HALF_PRECISIONS:
            msg = (
                f"OpenVINO computes Ora's decay gates in {info['runtimePrecision']} instead of f32, which makes its "
                "actions drift. Use the OpenVINO version that this plugin pins."
            )
            raise RuntimeError(msg)
    if len(found) != expected:
        msg = (
            f"Found {len(found)} of Ora's {expected} decay gates in the compiled model, so their precision cannot be "
            "checked. Use the OpenVINO version that this plugin pins."
        )
        raise RuntimeError(msg)


def select_device(core: Any, requested: str) -> str:
    """Choose an OpenVINO device.

    ``auto`` prefers a discrete GPU, then an integrated one, then CPU.

    Returns:
        OpenVINO device name.

    Raises:
        ValueError: If the requested device is not available.
    """
    gpus = [name for name in core.available_devices if name.startswith("GPU")]
    name = requested.strip().upper().replace("XPU", "GPU").replace(":", ".")
    if name in {"", "AUTO"}:
        discrete = [gpu for gpu in gpus if "DISCRETE" in str(core.get_property(gpu, "DEVICE_TYPE")).upper()]
        return next(iter([*discrete, *gpus, "CPU"]))
    if name != "CPU" and name not in gpus and not (name == "GPU" and gpus):
        msg = f"OpenVINO has no device {requested!r} here; available: {list(core.available_devices)}."
        raise ValueError(msg)
    return name


__all__ = ["OpenVinoBackend", "check_gate_precision", "interpolation", "select_device"]
