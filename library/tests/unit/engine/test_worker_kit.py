# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from physicalai.engine import ENGINE_WORKER_KIT, BundledProject, Environment, SyncProfile, run_cli, run_job
from physicalai.engine._worker_kit import (
    physicalai_distributed,
    physicalai_hf_progress,
    physicalai_worker_utils,
)


def _dummy_env(tmp_path: Path) -> Environment:
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "pyproject.toml").write_text("[project]\nname = 'dummy'\nversion = '0.1.0'\n", encoding="utf-8")
    (proj / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    return Environment(source=BundledProject(proj), profile=SyncProfile(), name="dummy", owner="demo")


def test_hf_progress_emits_steps_logs_and_sets_stop_on_cancel() -> None:
    events: list[tuple[int, int | None, dict[str, float]]] = []
    cancelled = threading.Event()
    ctx = SimpleNamespace(
        cancelled=cancelled,
        progress=lambda step, total=None, metrics=None: events.append((step, total, dict(metrics or {}))),
    )

    class BaseCallback:
        pass

    class BaseTrainer:
        def __init__(self) -> None:
            self.callbacks: list[Any] = []

        def add_callback(self, cb: Any) -> None:
            self.callbacks.append(cb)

    state_out: dict[str, Any] = {}
    Wrapped = physicalai_hf_progress.install_hf_progress(BaseTrainer, ctx, callback_base=BaseCallback, state=state_out)
    trainer = Wrapped()
    cb = trainer.callbacks[0]
    control = SimpleNamespace(should_training_stop=False)

    cb.on_step_end(None, SimpleNamespace(global_step=1, max_steps=10), control)
    assert events == []
    cb.on_log(
        None,
        SimpleNamespace(global_step=1, max_steps=10),
        control,
        logs={"loss": 0.5, "nan": float("nan"), "flag": True},
    )
    assert events == [(1, 10, {"loss": 0.5})]

    # Subsequent step without on_log flushes on next step / train_end.
    cb.on_step_end(None, SimpleNamespace(global_step=2, max_steps=10), control)
    cancelled.set()
    cb.on_step_end(None, SimpleNamespace(global_step=3, max_steps=10), control)
    assert control.should_training_stop is True
    assert state_out == {"global_step": 3, "cancelled_step": 3}

    cb.on_train_end(None, SimpleNamespace(global_step=3, max_steps=10), control)
    assert events == [
        (1, 10, {"loss": 0.5}),
        (2, 10, {"loss": 0.5}),
        (3, 10, {"loss": 0.5}),
    ]


def test_hf_progress_records_cancelled_step_when_cancel_arrives_before_on_log() -> None:
    """Cancellation arriving between ``on_step_end`` and ``on_log`` must still set ``cancelled_step``."""
    events: list[tuple[int, int | None, dict[str, float]]] = []
    cancelled = threading.Event()
    ctx = SimpleNamespace(
        cancelled=cancelled,
        progress=lambda step, total=None, metrics=None: events.append((step, total, dict(metrics or {}))),
    )

    class BaseCallback:
        pass

    class BaseTrainer:
        def __init__(self) -> None:
            self.callbacks: list[Any] = []

        def add_callback(self, cb: Any) -> None:
            self.callbacks.append(cb)

    state_out: dict[str, Any] = {}
    Wrapped = physicalai_hf_progress.install_hf_progress(BaseTrainer, ctx, callback_base=BaseCallback, state=state_out)
    cb = Wrapped().callbacks[0]
    control = SimpleNamespace(should_training_stop=False)

    cb.on_step_end(None, SimpleNamespace(global_step=4, max_steps=10), control)
    assert control.should_training_stop is False
    assert "cancelled_step" not in state_out

    cancelled.set()
    cb.on_log(None, SimpleNamespace(global_step=4, max_steps=10), control, logs={"loss": 0.25})
    assert control.should_training_stop is True
    assert state_out == {"global_step": 4, "cancelled_step": 4}
    assert events == [(4, 10, {"loss": 0.25})]


def test_worker_utils_single_gpu_patched_and_argv_context() -> None:
    env: dict[str, str] = {}
    assert physicalai_worker_utils.single_gpu(env) == "0"
    assert env["CUDA_VISIBLE_DEVICES"] == "0"

    env_multi = {"CUDA_VISIBLE_DEVICES": "2, 3"}
    assert physicalai_worker_utils.single_gpu(env_multi) == "2"
    assert env_multi["CUDA_VISIBLE_DEVICES"] == "2"

    env_single = {"CUDA_VISIBLE_DEVICES": "1"}
    assert physicalai_worker_utils.single_gpu(env_single) is None

    env_dist = {"WORLD_SIZE": "2", "CUDA_VISIBLE_DEVICES": "0,1"}
    assert physicalai_worker_utils.single_gpu(env_dist) is None
    assert env_dist["CUDA_VISIBLE_DEVICES"] == "0,1"

    holder = SimpleNamespace(x=1)
    with physicalai_worker_utils.patched(holder, "x", 99):
        assert holder.x == 99
    assert holder.x == 1

    original_argv = list(sys.argv)
    with physicalai_worker_utils.argv_context(["prog", "--flag"]):
        assert sys.argv == ["prog", "--flag"]
    assert sys.argv == original_argv


def test_distributed_supervise_relays_events_forwards_support_paths_and_cancels(tmp_path: Path) -> None:
    worker_dir = tmp_path / "worker"
    worker_dir.mkdir()
    (worker_dir / "plugin_mod.py").write_text("TAG = 'plugin'\n", encoding="utf-8")

    rank_script = tmp_path / "rank.py"
    rank_script.write_text(
        "import os, time\n"
        "from pathlib import Path\n"
        "import physicalai_distributed, physicalai_worker_utils, plugin_mod\n"
        "d = Path(os.environ[physicalai_distributed.DISTRIBUTED_DIR_VARIABLE])\n"
        "ch = physicalai_distributed.FileChannel(d, 0)\n"
        "ch.send({'type': 'progress', 'step': 1, 'total': 2, 'tag': plugin_mod.TAG, 'has_utils': callable(physicalai_worker_utils.single_gpu)})\n"
        "if os.environ.get('WAIT_CANCEL') == '1':\n"
        "    flag = d / physicalai_distributed.CANCEL\n"
        "    for _ in range(100):\n"
        "        if flag.exists():\n"
        "            ch.send({'type': 'cancelled_seen'})\n"
        "            break\n"
        "        time.sleep(0.05)\n",
        encoding="utf-8",
    )

    received: list[dict[str, Any]] = []
    cancelled = threading.Event()
    was_cancelled = physicalai_distributed.supervise(
        [sys.executable, str(rank_script)],
        send=received.append,
        cancelled=cancelled,
        support_paths=(ENGINE_WORKER_KIT,),
        worker_dir=worker_dir,
    )
    assert was_cancelled is False
    assert received == [{"type": "progress", "step": 1, "total": 2, "tag": "plugin", "has_utils": True}]

    # Verify cancellation flag propagation.
    cancel_events: list[dict[str, Any]] = []
    cancel_flag = threading.Event()

    def on_event(ev: dict[str, Any]) -> None:
        cancel_events.append(ev)
        if ev.get("type") == "progress":
            cancel_flag.set()

    prev = os.environ.get("WAIT_CANCEL")
    os.environ["WAIT_CANCEL"] = "1"
    try:
        assert (
            physicalai_distributed.supervise(
                [sys.executable, str(rank_script)],
                send=on_event,
                cancelled=cancel_flag,
                support_paths=(ENGINE_WORKER_KIT,),
                worker_dir=worker_dir,
            )
            is True
        )
    finally:
        if prev is None:
            os.environ.pop("WAIT_CANCEL", None)
        else:
            os.environ["WAIT_CANCEL"] = prev

    assert any(ev.get("type") == "cancelled_seen" for ev in cancel_events)


def test_run_job_and_run_cli_forward_engine_worker_kit_support_paths(tmp_path: Path) -> None:
    script = tmp_path / "use_kit.py"
    script.write_text(
        "import json\n"
        "from pathlib import Path\n"
        "import physicalai_distributed, physicalai_hf_progress, physicalai_worker_utils\n"
        "def run_check(ctx, out: str | None = None) -> dict:\n"
        "    res = {\n"
        "        'has_hf': callable(physicalai_hf_progress.install_hf_progress),\n"
        "        'has_dist': callable(physicalai_distributed.supervise),\n"
        "        'has_utils': callable(physicalai_worker_utils.single_gpu),\n"
        "        'support_count': len(ctx.support_paths),\n"
        "    }\n"
        "    if out is not None:\n"
        "        Path(out).write_text(json.dumps(res), encoding='utf-8')\n"
        "    return res\n",
        encoding="utf-8",
    )
    env = _dummy_env(tmp_path)

    result = run_job(
        env,
        script,
        "run_check",
        interpreter=sys.executable,
        support_paths=(ENGINE_WORKER_KIT,),
    )
    assert result == {"has_hf": True, "has_dist": True, "has_utils": True, "support_count": 1}

    out_file = tmp_path / "cli_out.json"
    rc = run_cli(
        env,
        [],
        entrypoint=script,
        method="run_check",
        kwargs={"out": str(out_file)},
        interpreter=sys.executable,
        support_paths=(ENGINE_WORKER_KIT,),
    )
    assert rc == 0
    assert json.loads(out_file.read_text(encoding="utf-8")) == result


def test_engine_worker_kit_has_no_physicalai_or_ml_top_level_imports() -> None:
    script = f"""
import sys
sys.path.insert(0, {str(ENGINE_WORKER_KIT)!r})
before = set(sys.modules)
import physicalai_distributed, physicalai_hf_progress, physicalai_worker_utils
after = set(sys.modules) - before - {{"physicalai_distributed", "physicalai_hf_progress", "physicalai_worker_utils"}}
forbidden = [m for m in after if m == "physicalai" or m.startswith(("physicalai.", "torch", "transformers", "numpy"))]
assert not forbidden, forbidden
"""
    res = subprocess.run([sys.executable, "-c", script], check=False, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
