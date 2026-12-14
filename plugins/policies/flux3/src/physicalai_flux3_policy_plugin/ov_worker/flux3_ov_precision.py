# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Float16 overflow guard for the FLUX 3 DiT graphs: keep the residual stream in float32.

The released FLUX 3 weights produce a few "massive activation" channels in the residual stream: the text
tokens leave the text graph at magnitudes above 4e5 and stay that large through the joint blocks, far past
float16's 65504. GPUs run the graphs with a float16 inference precision, so those values overflow to inf
and the predicted actions drift by degrees. OpenVINO's ``ACTIVATIONS_SCALE_FACTOR`` does not compile for
these graphs (OpenVINO 2026.5's GPU plugin fails on the joint sequence's ``VariadicSplit``), and a float32
GPU precision runs out of device memory for the 7B step graph.

:func:`keep_residual_stream_f32` marks only the ops that carry the residual stream, found by walking back
from every LayerNorm (``MVN``) input and every hidden-width graph output through element-wise and layout
ops, stopping at matrix multiplications: the residual additions, their gating products, the segment
split/concat. OpenVINO keeps marked ops in float32 under a float16 precision hint, so the matrix
multiplications, attention and MLP stay float16. On the SO-101 profile this marks 53 ops of the step graph
(40 of them LayerNorms) and costs about 25% of its GPU latency. CPU float32 inference is unaffected.

The mark is OpenVINO's ``DisableFP16Compression`` runtime attribute (``precise_0``, deprecated for removal in
OpenVINO 2027.0), which ``save_model`` serializes as ``DisablePrecisionConversion``; it takes effect when the
saved IR is read back, so it must be applied before saving. Imports nothing from ``physicalai``.
"""

from __future__ import annotations

import warnings
from typing import Any

_RESIDUAL_OPS = frozenset({
    "Add",
    "Multiply",
    "Subtract",
    "Concat",
    "Split",
    "VariadicSplit",
    "Slice",
    "StridedSlice",
    "Reshape",
    "Squeeze",
    "Unsqueeze",
    "Transpose",
    "Convert",
})
_KEEP_F32 = "precise_0"  # ov::DisableFP16Compression


def _constant_ops(model: Any) -> set[int]:
    """Find the ops computed from constants only (weights and their decompression).

    Returns:
        Their ``id()``s.
    """
    constant: set[int] = set()
    for op in model.get_ordered_ops():
        sources = [value.get_node() for value in op.input_values()]
        if op.get_type_name() == "Constant" or (sources and all(id(source) in constant for source in sources)):
            constant.add(id(op))
    return constant


def _last_dim(shape: Any) -> int | None:
    if shape.rank.is_dynamic or shape.rank.get_length() == 0:
        return None
    last = shape[shape.rank.get_length() - 1]
    return last.get_length() if last.is_static else None


def keep_residual_stream_f32(model: Any, hidden_size: int) -> int:
    """Mark the residual-stream ops of *model* to stay float32 under a float16 inference precision.

    Args:
        model: An ``ov.Model``; marked in place (apply before ``ov.save_model``).
        hidden_size: The DiT's hidden width; graph outputs of this width are residual-stream tensors.

    Returns:
        The number of ops marked (LayerNorms included).
    """
    constant = _constant_ops(model)
    pending = []
    marked: set[int] = set()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # the attribute is deprecated, not yet replaced
        for op in model.get_ordered_ops():
            kind = op.get_type_name()
            if kind == "MVN":
                op.get_rt_info()[_KEEP_F32] = ""
                marked.add(id(op))
                pending.append(op.input_value(0).get_node())
            elif kind == "Result" and _last_dim(op.get_input_partial_shape(0)) == hidden_size:
                pending.append(op.input_value(0).get_node())
        while pending:
            op = pending.pop()
            if id(op) in marked or id(op) in constant or op.get_type_name() not in _RESIDUAL_OPS:
                continue
            if not op.get_output_element_type(0).is_real():
                continue
            op.get_rt_info()[_KEEP_F32] = ""
            marked.add(id(op))
            pending.extend(value.get_node() for value in op.input_values())
    return len(marked)


__all__ = ["keep_residual_stream_f32"]
