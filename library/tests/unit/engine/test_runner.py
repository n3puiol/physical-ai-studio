# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for engine runner helpers: device masking, fail-fast validation, and checkpoint resolution."""

from __future__ import annotations

import re
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import pytest

from physicalai.engine import (
    BundledProject,
    Environment,
    SyncProfile,
    read_run,
    record_run,
    run_job,
    run_subprocess_job,
    visible_devices,
)
from physicalai.engine._runner import _resolve_checkpoint
from physicalai.engine._subprocess_worker import _regex_parser
from physicalai.engine._subprocess_worker import run as run_subprocess_worker


def _unprepared_env(tmp_path: Path) -> Environment:
    """Return an Environment pointing to a missing folder so any launch/prepare attempt fails loudly."""
    return Environment(
        source=BundledProject(tmp_path / "missing-project"),
        profiles={"cpu": SyncProfile()},
        name="default",
        owner="dummy",
        distribution="dummy-plugin",
        package="dummy",
    )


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


@pytest.mark.parametrize(
    ("command", "kwargs", "match"),
    [
        ([], {}, "non-empty"),
        ([""], {}, "non-empty"),
        (["python", "-V"], {"progress": "[unclosed"}, "Invalid progress regex"),
        (["python", "-V"], {"progress": r"loss=(?P<loss>\d+)"}, r"named group"),
        (["python", "-V"], {"progress": re.compile(r"loss=(?P<loss>\d+)")}, r"named group"),
        (["python", "-V"], {"progress": r"step=(?P<step>\d+)", "progress_key": "loss"}, "not both"),
        (["python", "-V"], {"checkpoint": "last"}, "requires output_dir"),
        (["python", "-V"], {"checkpoint": ""}, "must not be empty"),
        (["python", "-V"], {"checkpoint": "/etc/passwd"}, "relative to output_dir"),
        (["python", "-V"], {"output_dir": "/tmp/out", "checkpoint": "/etc/passwd"}, "relative to output_dir"),
        (["python", "-V"], {"output_dir": "/tmp/out", "checkpoint": "../escape"}, r"\.\."),
        (["python", "-V"], {"output_dir": "/tmp/out", "checkpoint": "sub/../../escape"}, r"\.\."),
    ],
    ids=[
        "empty-command",
        "empty-executable",
        "invalid-regex",
        "regex-missing-step",
        "compiled-regex-missing-step",
        "both-progress-and-progress-key",
        "relative-checkpoint-without-output-dir",
        "empty-checkpoint",
        "absolute-checkpoint-without-output-dir",
        "absolute-checkpoint-with-output-dir",
        "dotdot-checkpoint",
        "nested-dotdot-checkpoint",
    ],
)
def test_run_subprocess_job_validates_arguments_before_launch(
    tmp_path: Path,
    command: list[str],
    kwargs: dict[str, object],
    match: str,
) -> None:
    env = _unprepared_env(tmp_path)
    with pytest.raises(ValueError, match=match):
        run_subprocess_job(env, command, **kwargs)  # type: ignore[arg-type]


def test_resolve_checkpoint_exact_and_missing(tmp_path: Path) -> None:
    ckpt = tmp_path / "checkpoints" / "last"
    ckpt.mkdir(parents=True)

    assert _resolve_checkpoint(tmp_path, "checkpoints/last") == ckpt.resolve()
    assert _resolve_checkpoint(tmp_path, "checkpoints/missing") is None
    assert _resolve_checkpoint(tmp_path, "checkpoint-*") is None


def test_resolve_checkpoint_uses_natural_numeric_sort(tmp_path: Path) -> None:
    for name in ("checkpoint-50", "checkpoint-1000", "checkpoint-900", "checkpoint-a"):
        (tmp_path / name).mkdir()

    assert _resolve_checkpoint(tmp_path, "checkpoint-*") == (tmp_path / "checkpoint-a").resolve()

    (tmp_path / "checkpoint-a").rmdir()
    assert _resolve_checkpoint(tmp_path, "checkpoint-*") == (tmp_path / "checkpoint-1000").resolve()


def test_resolve_checkpoint_rejects_symlink_escaping_output_dir(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    escaped_exact = output_dir / "last"
    escaped_exact.symlink_to(outside)
    with pytest.raises(ValueError, match="escapes output_dir"):
        _resolve_checkpoint(output_dir, "last")

    (output_dir / "checkpoint-900").mkdir()
    (output_dir / "checkpoint-1000").symlink_to(outside)
    with pytest.raises(ValueError, match="escapes output_dir"):
        _resolve_checkpoint(output_dir, "checkpoint-*")

    dangling_escape = output_dir / "dangling"
    dangling_escape.symlink_to(tmp_path / "nonexistent-outside")
    with pytest.raises(ValueError, match="escapes output_dir"):
        _resolve_checkpoint(output_dir, "dangling")


def test_regex_parser_deduplicates_steps_and_filters_bad_floats() -> None:
    parse = _regex_parser(r"step (?P<step>\d+)/(?P<total>\d+) loss=(?P<loss>\S+) lr=(?P<lr>\S+)")

    assert parse("unrelated log line") is None
    assert parse("step 1/10 loss=1.25 lr=nan") == {"step": 1, "total": 10, "loss": 1.25}
    assert parse("step 1/10 loss=1.20 lr=0.01") is None
    assert parse("step 2/10 loss=bad lr=inf") == {"step": 2, "total": 10}
    assert parse("step 3/10 loss=0.5 lr=1e-4") == {"step": 3, "total": 10, "loss": 0.5, "lr": 1e-4}


def test_subprocess_worker_delegates_mapping_parser_when_runtime_supports_parse_line() -> None:
    captured: dict[str, object] = {}

    class _PhaseAContext:
        hosted = True

        def run_subprocess(
            self,
            command: Sequence[str],
            *,
            total: int | None = None,
            is_progress: Callable[[dict[str, object]], bool] | None = None,
            parse_line: Callable[[str], Mapping[str, object] | None] | None = None,
            **popen: object,
        ) -> None:
            captured["command"] = list(command)
            captured["total"] = total
            captured["is_progress"] = is_progress
            captured["parse_line"] = parse_line
            captured["popen"] = popen

    run_subprocess_worker(
        _PhaseAContext(),  # type: ignore[arg-type]
        ["acme-train", "--steps=10"],
        progress=r"step=(?P<step>\d+)/(?P<total>\d+) loss=(?P<loss>\S+)",
        total=10,
    )
    parse_line = captured["parse_line"]
    assert callable(parse_line)
    record = parse_line("step=2/10 loss=0.42")
    assert isinstance(record, Mapping)
    assert dict(record) == {"step": 2, "total": 10, "loss": 0.42}


def test_read_run_and_record_run_merge_and_replace(tmp_path: Path) -> None:
    assert read_run(tmp_path) == {}
    record_run(tmp_path, {"step": 10, "policy": "demo"})
    assert read_run(tmp_path) == {"step": 10, "policy": "demo"}
    record_run(tmp_path, {"environment": {"name": "default"}})
    assert read_run(tmp_path) == {"step": 10, "policy": "demo", "environment": {"name": "default"}}
    record_run(tmp_path, {"only": True}, merge=False)
    assert read_run(tmp_path) == {"only": True}


def test_run_job_forwards_project_to_external_interpreter(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "pyproject.toml").write_text("[project]\nname='p'\nversion='0.1.0'\n", encoding="utf-8")
    (proj / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    worker = tmp_path / "worker.py"
    worker.write_text(
        "import os\ndef echo(ctx):\n    return os.environ.get('PHYSICALAI_WORKER_PROJECT')\n",
        encoding="utf-8",
    )
    env = Environment(source=BundledProject(proj), profile=SyncProfile(), name="test")
    assert run_job(env, worker, "echo", interpreter=sys.executable, project=checkout) == str(checkout)
