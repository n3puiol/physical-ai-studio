# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Export a native StarVLA package to OpenVINO in the locked ``qwengr00t-openvino`` environment.

Runs on CPU through ``physicalai.isolate``. ``starvla_openvino`` converts StarVLA's vision tower,
text model and action head to OpenVINO graphs and checks the torch-free pipeline against StarVLA's
PyTorch. The engine validated the weight format and image size (``engine/openvino_packaging.py``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import starvla_openvino as converter


def export(artifact: str, output: str, *, weights: str = "fp16", image_size: list[int] | None = None) -> dict[str, Any]:
    """Convert one native package to OpenVINO, validate it, and mark the package complete.

    Returns:
        Validation measurements, also recorded in ``package.json``.
    """
    job = converter.Export(
        artifact=Path(artifact).resolve(strict=True),
        output=Path(output).absolute(),
        weights=weights,
        image_size=(image_size[0], image_size[1]) if image_size else None,
    )
    job.output.mkdir(parents=True, exist_ok=False)
    converter.load(job)
    converter.reference(job)
    converter.convert(job)
    converter.describe(job)
    job.package["validation"] = converter.validate(job)
    (job.output / converter.pipeline.DESCRIPTOR).write_text(json.dumps(job.package, indent=2) + "\n")
    return {"validation": job.package["validation"]}
