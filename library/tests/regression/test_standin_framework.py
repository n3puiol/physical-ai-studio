# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Engine worker protocol edge cases against a stand-in framework.

The stand-in is a plugin distribution (a fake ``dist-info`` declaring a range of ``numpy``, the
"framework" package the worker reports) run by an external interpreter: this test's own Python.
Workers are real processes invoked through ``physicalai.isolate.Worker`` using plain Python
handler functions (zero ``physicalai`` imports inside the worker).
"""

from __future__ import annotations

import os
import sys
import time
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from physicalai.engine import (
    BundledProject,
    Environment,
    Run,
    SyncProfile,
    TrainingCancelledError,
    TrainingEngine,
    WorkerProtocolError,
    run_cli,
    run_job,
    run_subprocess_job,
    run_worker,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

pytestmark = pytest.mark.regression

# The stand-in native trainer: one JSON log line per step, `seconds` apart, then an optional exit status.
TRAINER = """\
import json, sys, time
steps, seconds, status = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
print(json.dumps({"event": "start", "step": 0}), flush=True)
for step in range(1, steps + 1):
    time.sleep(seconds)
    print(json.dumps({"step": step, "loss": 1 / step, "lr": None}), flush=True)
    print("plain log line", flush=True)
raise SystemExit(status)
"""


class _Hooks:
    def __init__(self, stop_after: int | None = None) -> None:
        self.steps: list[tuple[int, int | None, dict[str, float]]] = []
        self.stop_after = stop_after

    def on_step(self, step: int, total: int | None, metrics: Mapping[str, float]) -> None:
        self.steps.append((step, total, dict(metrics)))

    def should_stop(self) -> bool:
        return self.stop_after is not None and len(self.steps) >= self.stop_after


@pytest.fixture
def stand_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Environment, Path]:
    """Declare the stand-in plugin environment and its worker script path."""
    installed = version("numpy")
    dist_info = tmp_path / "site" / "standin_plugin-1.0.dist-info"
    dist_info.mkdir(parents=True)
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.3\nName: standin-plugin\nVersion: 1.0\nRequires-Dist: numpy=={installed}\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(dist_info.parent))
    project = tmp_path / "project"
    project.mkdir()
    env = Environment(
        source=BundledProject(project),
        profiles={"cpu": SyncProfile()},
        name="default",
        owner="standin",
        distribution="standin-plugin",
        package="numpy",
    )
    return env, tmp_path / "worker.py"


def _trainer(steps: int, seconds: float = 0.0, status: int = 0) -> list[str]:
    return ["python", "-c", TRAINER, str(steps), str(seconds), str(status)]


def test_worker_script_reports_progress_and_its_run(stand_in: tuple[Environment, Path], tmp_path: Path) -> None:
    """A plain Python worker runs the native command for progress and returns the run's paths."""
    env, worker = stand_in
    worker.write_text(
        f"def train(ctx, output_dir: str):\n"
        f"    ctx.run_subprocess({_trainer(2)!r}, total=2, is_progress=lambda record: 'loss' in record)\n"
        f"    return {{'output_dir': output_dir, 'checkpoint': output_dir + '/last'}}\n",
        encoding="utf-8",
    )
    hooks = _Hooks()

    run = run_worker(
        env,
        worker,
        kwargs={"output_dir": str(tmp_path / "out")},
        device="cpu",
        hooks=hooks,
        interpreter=sys.executable,
    )

    assert run == Run(framework="standin", output_dir=tmp_path / "out", checkpoint=tmp_path / "out" / "last")
    assert hooks.steps == [(1, 2, {"loss": 1.0}), (2, 2, {"loss": 0.5})]


def test_run_job_returns_structured_export_results_directly(stand_in: tuple[Environment, Path]) -> None:
    """Export jobs return structured metrics directly without sidecar JSON files."""
    env, worker = stand_in
    worker.write_text(
        "def export_model(model_path: str, precision: str = 'fp16') -> dict:\n"
        "    return {'model_path': model_path, 'precision': precision, 'cosine': 0.9999}\n",
        encoding="utf-8",
    )

    result = run_job(
        env,
        worker,
        "export_model",
        kwargs={"model_path": "/tmp/ckpt", "precision": "int8"},
        interpreter=sys.executable,
    )

    assert result == {"model_path": "/tmp/ckpt", "precision": "int8", "cosine": 0.9999}


def test_a_framework_version_outside_the_plugin_range_never_starts_work(
    stand_in: tuple[Environment, Path],
    tmp_path: Path,
) -> None:
    env, worker = stand_in
    started = tmp_path / "started"
    worker.write_text(f"open({str(started)!r}, 'w').close()\ndef train(ctx): return {{}}\n", encoding="utf-8")
    metadata = next((tmp_path / "site").glob("*.dist-info")) / "METADATA"
    metadata.write_text(metadata.read_text(encoding="utf-8").replace("numpy==", "numpy!="), encoding="utf-8")

    with pytest.raises(WorkerProtocolError, match="outside the supported range"):
        run_worker(env, worker, device="cpu", interpreter=sys.executable)
    assert not started.exists()


def test_cancellation_stops_the_native_command_mid_run(stand_in: tuple[Environment, Path]) -> None:
    env, worker = stand_in
    worker.write_text(
        f"def train(ctx):\n    ctx.run_subprocess({_trainer(100, seconds=0.2)!r})\n    return {{}}\n",
        encoding="utf-8",
    )
    hooks = _Hooks(stop_after=2)
    started = time.monotonic()

    with pytest.raises(TrainingCancelledError) as cancelled:
        run_worker(env, worker, device="cpu", hooks=hooks, interpreter=sys.executable)

    assert cancelled.value.step is not None
    assert cancelled.value.step >= 1
    assert time.monotonic() - started < 15


def test_a_worker_import_error_reports_its_exception(stand_in: tuple[Environment, Path]) -> None:
    env, worker = stand_in
    worker.write_text("import standin_missing_dependency\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="No module named 'standin_missing_dependency'"):
        run_worker(env, worker, device="cpu", interpreter=sys.executable)


def test_a_failed_native_command_is_reported_with_its_status(stand_in: tuple[Environment, Path]) -> None:
    env, worker = stand_in
    worker.write_text(
        f"def train(ctx):\n    ctx.run_subprocess({_trainer(1, status=3)!r})\n    return {{}}\n",
        encoding="utf-8",
    )
    hooks = _Hooks()

    with pytest.raises(RuntimeError, match="CalledProcessError.*exit status 3"):
        run_worker(env, worker, device="cpu", hooks=hooks, interpreter=sys.executable)
    assert hooks.steps == [(0, None, {}), (1, None, {"loss": 1.0})]


def test_command_line_runs_inherit_streams_and_return_the_native_status(
    stand_in: tuple[Environment, Path],
    capfd: pytest.CaptureFixture[str],
) -> None:
    """``TrainingEngine.cli`` runs the native command; without a host, a worker reports nothing."""
    spec, worker = stand_in
    worker.write_text(
        "def train(ctx, argv):\n"
        "    print('hosted', ctx.hosted, flush=True)\n"
        "    ctx.run_subprocess(['python', '-c', 'raise SystemExit(4)'])\n",
        encoding="utf-8",
    )

    class StandIn(TrainingEngine):  # Abstract; its class methods still run.
        framework = "standin"
        env = spec
        native_cli = "python"

    assert StandIn.cli(["-c", "print('native'); raise SystemExit(5)"], interpreter=sys.executable) == 5
    assert run_cli(spec, [], entrypoint=worker, interpreter=sys.executable) == 4
    assert capfd.readouterr().out == "native\nhosted False\n"


def _process_exited(pid: int, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
        time.sleep(0.05)
    return False


def test_run_subprocess_job_parses_json_progress_and_resolves_checkpoint(
    stand_in: tuple[Environment, Path],
    tmp_path: Path,
) -> None:
    """``run_subprocess_job`` parses JSON-line progress with ``progress_key`` and resolves latest checkpoint."""
    env, _ = stand_in
    out_dir = tmp_path / "out"
    script = (
        "import json, pathlib, sys\n"
        "out = pathlib.Path(sys.argv[1])\n"
        "print(json.dumps({'event': 'start', 'step': 0}), flush=True)\n"
        "print(json.dumps({'step': 1, 'loss': 1.0, 'lr': None}), flush=True)\n"
        "print(json.dumps({'step': 2, 'loss': 0.5}), flush=True)\n"
        "(out / 'checkpoint-900').mkdir(parents=True, exist_ok=True)\n"
        "(out / 'checkpoint-1000').mkdir(parents=True, exist_ok=True)\n"
    )
    hooks = _Hooks()

    run = run_subprocess_job(
        env,
        ["python", "-c", script, str(out_dir)],
        output_dir=out_dir,
        checkpoint="checkpoint-*",
        progress_key="loss",
        total=2,
        device="cpu",
        hooks=hooks,
        interpreter=sys.executable,
    )

    assert hooks.steps == [(1, 2, {"loss": 1.0}), (2, 2, {"loss": 0.5})]
    assert run == Run(framework="standin", output_dir=out_dir, checkpoint=(out_dir / "checkpoint-1000").resolve())


def test_run_subprocess_job_parses_stderr_regex_and_deduplicates_tqdm_repaints(
    stand_in: tuple[Environment, Path],
) -> None:
    """Regex progress merges stderr, deduplicates ``\\r`` repaints, and drops non-finite / bad floats."""
    env, _ = stand_in
    script = (
        "import sys\n"
        "sys.stderr.write('step 1/3 loss=1.50 lr=nan\\r')\n"
        "sys.stderr.write('step 1/3 loss=1.40 lr=inf\\r')\n"
        "sys.stderr.write('step 2/3 loss=0.75 lr=0.01\\r')\n"
        "sys.stderr.write('step 3/3 loss=bad lr=0.005\\n')\n"
        "sys.stderr.flush()\n"
    )
    hooks = _Hooks()

    run = run_subprocess_job(
        env,
        ["python", "-c", script],
        progress=r"step (?P<step>\d+)/(?P<total>\d+) loss=(?P<loss>\S+) lr=(?P<lr>\S+)",
        merge_stderr=True,
        device="cpu",
        hooks=hooks,
        interpreter=sys.executable,
    )

    assert run == Run(framework="standin", output_dir=None, checkpoint=None)
    assert hooks.steps == [
        (1, 3, {"loss": 1.5}),
        (2, 3, {"loss": 0.75, "lr": 0.01}),
        (3, 3, {"lr": 0.005}),
    ]


def test_run_subprocess_job_cancels_sigterm_ignoring_child_without_orphans(
    stand_in: tuple[Environment, Path],
    tmp_path: Path,
) -> None:
    """Cancellation via ``should_stop`` stops even a ``SIGTERM``-ignoring child and leaves no live PID."""
    env, _ = stand_in
    pid_file = tmp_path / "child.pid"
    script = (
        "import os, pathlib, signal, sys, time\n"
        "if hasattr(signal, 'SIGTERM'):\n"
        "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()), encoding='utf-8')\n"
        "sys.stderr.write('step 1/10 loss=0.5\\n')\n"
        "sys.stderr.flush()\n"
        "time.sleep(60)\n"
    )
    hooks = _Hooks(stop_after=1)
    started = time.monotonic()

    with pytest.raises(TrainingCancelledError) as cancelled:
        run_subprocess_job(
            env,
            ["python", "-c", script, str(pid_file)],
            progress=r"step (?P<step>\d+)/(?P<total>\d+) loss=(?P<loss>\S+)",
            device="cpu",
            hooks=hooks,
            interpreter=sys.executable,
        )

    assert cancelled.value.step == 1
    assert time.monotonic() - started < 15
    child_pid = int(pid_file.read_text(encoding="utf-8"))
    assert _process_exited(child_pid), f"Child process {child_pid} is still alive after cancellation."


def test_run_subprocess_job_reports_stderr_on_nonzero_exit(stand_in: tuple[Environment, Path]) -> None:
    """Non-zero child exit raises ``RuntimeError`` containing the child's stderr output."""
    env, _ = stand_in
    script = "import sys; print('standin fatal stderr detail', file=sys.stderr, flush=True); raise SystemExit(3)"

    with pytest.raises(RuntimeError, match="standin fatal stderr detail") as exc_info:
        run_subprocess_job(env, ["python", "-c", script], device="cpu", interpreter=sys.executable)

    assert "3" in str(exc_info.value)
