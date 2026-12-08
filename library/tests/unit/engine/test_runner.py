# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for engine runner helpers: device masking, run records, and job execution."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path

import pytest

from physicalai.engine import (
    BundledProject,
    Environment,
    SyncProfile,
    TrainingCancelledError,
    read_run,
    record_run,
    run_job,
    visible_devices,
)


def _dummy_env(tmp_path: Path) -> Environment:
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "pyproject.toml").write_text("[project]\nname='p'\nversion='0.1.0'\n", encoding="utf-8")
    (proj / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    return Environment(source=BundledProject(proj), profile=SyncProfile(), name="test")


def test_visible_devices_index_the_callers_visible_gpus(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert visible_devices("cuda:1") == {"CUDA_VISIBLE_DEVICES": "1"}
    assert visible_devices("auto") == {}
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2, 3")
    assert visible_devices("cuda:1") == {"CUDA_VISIBLE_DEVICES": "3"}
    with pytest.raises(ValueError, match="outside"):
        visible_devices("cuda:2")
    with pytest.raises(ValueError, match="not a CUDA device"):
        visible_devices("xpu:0")


def test_read_run_and_record_run_merge_and_replace(tmp_path: Path) -> None:
    assert read_run(tmp_path) == {}
    record_run(tmp_path, {"step": 10, "policy": "demo"})
    assert read_run(tmp_path) == {"step": 10, "policy": "demo"}
    record_run(tmp_path, {"environment": {"name": "default"}})
    assert read_run(tmp_path) == {"step": 10, "policy": "demo", "environment": {"name": "default"}}
    record_run(tmp_path, {"only": True}, merge=False)
    assert read_run(tmp_path) == {"only": True}


def test_run_job_forwards_project_to_external_interpreter(tmp_path: Path) -> None:
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    worker = tmp_path / "worker.py"
    worker.write_text(
        "import os\ndef echo(ctx):\n    return os.environ.get('PHYSICALAI_WORKER_PROJECT')\n",
        encoding="utf-8",
    )
    env = _dummy_env(tmp_path)
    assert run_job(env, worker, "echo", interpreter=sys.executable, project=checkout) == str(checkout)


def test_run_job_preserves_last_emitted_step_when_cancel_omits_step(tmp_path: Path) -> None:
    """Cancellation via ``ctx.raise_if_cancelled()`` with no step still reports the last progress step."""
    worker = tmp_path / "cancel_worker.py"
    worker.write_text(
        "import time\n"
        "def train(ctx):\n"
        "    for step in range(1, 50):\n"
        "        ctx.progress(step, 50, {'loss': 1.0 / step})\n"
        "        for _ in range(20):\n"
        "            ctx.raise_if_cancelled()\n"
        "            time.sleep(0.02)\n"
        "    return {'ok': True}\n",
        encoding="utf-8",
    )

    class _StopAfterTwo:
        def __init__(self) -> None:
            self.steps: list[int] = []

        def on_step(self, step: int, total: int | None, metrics: Mapping[str, float]) -> None:
            del total, metrics
            self.steps.append(step)

        def should_stop(self) -> bool:
            return len(self.steps) >= 2

    hooks = _StopAfterTwo()
    env = _dummy_env(tmp_path)
    with pytest.raises(TrainingCancelledError) as cancelled:
        run_job(env, worker, "train", hooks=hooks, interpreter=sys.executable)

    assert cancelled.value.step == hooks.steps[-1]
    assert cancelled.value.step is not None
    assert cancelled.value.step >= 2
