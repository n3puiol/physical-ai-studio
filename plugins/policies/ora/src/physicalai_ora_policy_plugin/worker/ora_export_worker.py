# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Convert an Ora checkpoint to OpenVINO with INT8 language-model weights.

Runs inside the ``openvino`` environment. Optimum Intel converts the model; this module then makes
three changes to the language model:

- Score only the last position. Prompts have about 1,000 tokens and the vocabulary 252,175 entries.
- Store weights in INT8. INT4 was about 0.2 s faster per turn on a laptop GPU, but changed 8 to 10%
  of the action tokens, against under 1% for INT8.
- Keep the recurrent layers' decay gate in FP32. GPUs otherwise compute it in FP16, and that error
  grows over an episode because the gate is applied at every token.
"""

from __future__ import annotations

import shutil
import tempfile
import xml.etree.ElementTree as ET  # ruff: ignore[suspicious-xml-etree-import]  # Edits only a file this module just wrote.
from collections import defaultdict
from pathlib import Path
from typing import Any

import ora_patches as patches
from backend_openvino import (
    LANGUAGE_MODEL,
    TEXT_EMBEDDINGS,
    VISION_ENCODER,
    VISION_PATCHES,
    VISION_POSITIONS,
)

PRECISION = "int8"
_COPIED_MODELS = (TEXT_EMBEDDINGS, VISION_ENCODER, VISION_PATCHES, VISION_POSITIONS)


def export(ctx: Any, *, checkpoint: str, output_dir: str) -> dict[str, Any]:
    """Write OpenVINO models for one BF16 checkpoint.

    Args:
        ctx: Worker context.
        checkpoint: Validated checkpoint folder.
        output_dir: Existing folder that receives the models.

    Returns:
        The weight precision and the versions that made the models.
    """
    del ctx
    patches.guard_remote_code()
    import nncf
    import openvino as ov
    from optimum.exporters.openvino import main_export
    from optimum.intel import OVConfig

    output = Path(output_dir)
    # The intermediate FP16 models take 19 GB; keep them on the disk that receives the result.
    with tempfile.TemporaryDirectory(prefix="fp16-", dir=output) as temporary:
        converted = Path(temporary)
        main_export(
            checkpoint,
            output=converted,
            task="image-text-to-text",
            ov_config=OVConfig(dtype="fp16"),
            convert_tokenizer=False,
            local_files_only=True,
            trust_remote_code=False,
        )
        for name in _COPIED_MODELS:
            for path in (converted / name, (converted / name).with_suffix(".bin")):
                shutil.move(path, output / path.name)
        model = ov.Core().read_model(converted / LANGUAGE_MODEL)
        score_last_token(model)
        model = nncf.compress_weights(model, mode=nncf.CompressWeightsMode.INT8_ASYM)
        ov.save_model(model, output / LANGUAGE_MODEL, compress_to_fp16=False)
        del model
    gates = keep_gates_in_fp32(output / LANGUAGE_MODEL)
    return {"precision": PRECISION, "fp32_gates": gates, "openvino": ov.__version__, "nncf": nncf.__version__}


def score_last_token(model: Any) -> None:
    """Change the language model to return scores for the final position only.

    Raises:
        RuntimeError: If the model does not end in a matrix multiplication.
    """
    import numpy as np
    from openvino import opset13

    node = model.output("logits").get_node().input_value(0).get_node()
    while node.get_type_name() in {"Add", "Convert"}:
        node = node.input_value(0).get_node()
    if node.get_type_name() != "MatMul":
        msg = f"Expected the exported language model to end in a MatMul, got {node.get_type_name()}."
        raise RuntimeError(msg)
    last = opset13.slice(node.input_value(0), *(np.array([value], np.int64) for value in (-1, 2**62, 1, 1)))
    node.input(0).replace_source_output(last.output(0))
    model.validate_nodes_and_infer_types()


def keep_gates_in_fp32(path: Path) -> int:
    """Mark the decay gate of every recurrent layer so that GPUs compute it in FP32.

    The gate is ``-exp(A) * softplus(a + bias)``. OpenVINO reads the mark from a saved model, but its
    Python API cannot set it, so this edits the file. The mark is internal to OpenVINO, so
    ``backend_openvino`` checks that it took effect when it loads a model.

    Returns:
        Number of gates marked.

    Raises:
        RuntimeError: If the graph does not have one gate per recurrent loop.
    """
    tree = ET.parse(path)  # ruff: ignore[suspicious-xml-element-tree-usage]
    root = tree.getroot()
    layers = {layer.attrib["id"]: layer for layer in root.iterfind("layers/layer")}
    sources, targets = defaultdict(list), defaultdict(list)
    for edge in root.iterfind("edges/edge"):
        sources[edge.attrib["to-layer"]].append(edge.attrib["from-layer"])
        targets[edge.attrib["from-layer"]].append(edge.attrib["to-layer"])

    gates = [key for key, layer in layers.items() if layer.attrib["type"] == "SoftPlus"]
    for gate in gates:
        marked, below = {gate, *sources[gate]}, gate
        while layers[below].attrib["type"] != "Loop":
            marked |= {below, *sources[below]}
            if len(targets[below]) != 1:
                msg = f"Unexpected use of a decay gate in {layers[below].attrib['name']!r}."
                raise RuntimeError(msg)
            below = targets[below][0]
        for key in marked:
            if layers[key].attrib["type"] not in {"Const", "Convert"}:
                _mark_fp32(layers[key])
    loops = sum(layer.attrib["type"] == "Loop" for layer in layers.values())
    if not gates or len(gates) != loops:
        msg = f"Expected one decay gate for each of the {loops} recurrent loops, found {len(gates)}."
        raise RuntimeError(msg)
    tree.write(path, encoding="utf-8", xml_declaration=True)
    return len(gates)


def _mark_fp32(layer: ET.Element) -> None:
    info = layer.find("rt_info")
    if info is None:
        info = ET.Element("rt_info")
        layer.insert(0 if layer.find("data") is None else 1, info)
    if not any(attribute.attrib["name"] == "precise" for attribute in info):
        ET.SubElement(info, "attribute", {"name": "precise", "version": "0"})


__all__ = ["export", "keep_gates_in_fp32", "score_last_token"]
