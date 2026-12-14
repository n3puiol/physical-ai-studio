# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Opt-in OpenVINO end-to-end smoke test (tiny random FLUX 3, real export, Runtime, parity).

Skipped unless ``FLUX3_OPENVINO_SMOKE=1``. It provisions the plugin's OpenVINO worker environment, writes a
few GB (the full-width random video VAE) under ``FLUX3_OPENVINO_SMOKE_DIR`` (default: pytest's tmp dir),
and needs Qwen3-VL's config and tokenizer (``FLUX3_QWEN_DIR`` or the Hugging Face cache). Set
``FLUX3_REFERENCE_PYTHON`` to the native worker interpreter to compare against real NATTEN; otherwise the
reference runs in the OpenVINO environment with the plugin's neighborhood attention.
``FLUX3_OPENVINO_SMOKE_DEVICES`` selects the OpenVINO devices (default ``CPU``; add ``GPU`` on Intel GPUs).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("FLUX3_OPENVINO_SMOKE") != "1", reason="set FLUX3_OPENVINO_SMOKE=1 to run the OpenVINO smoke"
)


def test_openvino_export_and_runtime_match_native_pytorch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).parent / "openvino_smoke"))
    monkeypatch.setenv("HF_HUB_OFFLINE", os.environ.get("HF_HUB_OFFLINE", "1"))
    import run_smoke

    work = Path(os.environ.get("FLUX3_OPENVINO_SMOKE_DIR", str(tmp_path)))
    argv = ["--work", str(work), "--weights", "fp32", "--devices", os.environ.get("FLUX3_OPENVINO_SMOKE_DEVICES", "CPU")]
    if os.environ.get("FLUX3_QWEN_DIR"):
        argv += ["--qwen-dir", os.environ["FLUX3_QWEN_DIR"]]
    if os.environ.get("FLUX3_REFERENCE_PYTHON"):
        argv += ["--reference-python", os.environ["FLUX3_REFERENCE_PYTHON"]]
    report = run_smoke.main(argv)
    print(report, file=sys.stderr)  # noqa: T201  # ruff: ignore[noqa-comments]

    for run in report["runs"]:
        diff = run["vs_reference"]
        # float32 graphs: CPU float32 matches to rounding; GPU float16 to ~1e-3 of the action range.
        tolerance = 1e-4 if run["device"] == "CPU" else 0.05 * diff["max_abs_ref"]
        assert diff["max_abs_diff"] < tolerance, run
        assert run["export_verification_chunk"]["x_action"]["max_abs_diff"] < 1e-4
