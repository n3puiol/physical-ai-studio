# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Built-in subprocess training worker executed inside an isolated environment.

Staged directly by ``physicalai.isolate.Worker`` with zero ``physicalai`` imports
and Python 3.10+ standard library only.
"""

from __future__ import annotations

import collections
import contextlib
import inspect
import json
import math
import os
import re
import subprocess  # noqa: S404  # Runs caller argv lists with shell=False inside the isolated environment.
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from typing import Protocol

    class _WorkerContext(Protocol):
        hosted: bool
        cancelled: threading.Event
        CancelledError: type[Exception]

        def progress(
            self,
            step: int,
            total: int | None = None,
            metrics: Mapping[str, object] | None = None,
        ) -> None: ...

        def run_subprocess(self, command: Sequence[str], **kwargs: object) -> None: ...


_OUTPUT_TAIL_LINES = 30
_CANCEL_POLL_SECONDS = 0.05


def _regex_parser(pattern: str) -> Callable[[str], dict[str, object] | None]:
    """Build a line parser from a regex with a ``(?P<step>...)`` group.

    Optional ``(?P<total>...)`` is parsed as an integer; any other matched
    named groups are parsed as finite floats into the returned record.
    Consecutive duplicate ``step`` values are suppressed so ``tqdm``
    carriage-return repaints do not emit redundant progress events.

    Returns:
        A callable parsing one output line into a ``dict`` containing ``"step"``,
        optional ``"total"``, and finite float metrics, or ``None``.
    """
    compiled = re.compile(pattern)
    last_step: int | None = None

    def parse(line: str) -> dict[str, object] | None:
        nonlocal last_step
        match = compiled.search(line)
        if match is None:
            return None
        groups = match.groupdict()
        raw_step = groups.get("step")
        if raw_step is None:
            return None
        try:
            step = int(raw_step)
        except ValueError:
            return None
        if step == last_step:
            return None
        last_step = step
        record: dict[str, object] = {"step": step}
        raw_total = groups.get("total")
        if raw_total is not None:
            with contextlib.suppress(ValueError):
                record["total"] = int(raw_total)
        for key, raw in groups.items():
            if key in {"step", "total"} or raw is None:
                continue
            try:
                value = float(raw)
            except ValueError:
                continue
            if math.isfinite(value):
                record[key] = value
        return record

    return parse


def _try_json(line: str) -> dict[str, object] | None:
    try:
        record = json.loads(line)
    except ValueError:
        return None
    return record if isinstance(record, dict) else None


def _resolve_executable(name: str) -> str:
    if name == "python":
        return sys.executable
    if os.sep not in name and (os.altsep is None or os.altsep not in name):
        scripts = Path(sys.executable).parent
        candidates = (f"{name}.exe", name) if os.name == "nt" else (name,)
        for candidate in candidates:
            local = scripts / candidate
            if local.is_file():
                return str(local)
    return name


def _supports_parse_line(fn: Callable[..., object]) -> bool:
    try:
        return "parse_line" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _run_fallback(
    ctx: _WorkerContext,
    argv: Sequence[str],
    *,
    parser: Callable[[str], dict[str, object] | None] | None,
    progress_key: str | None,
    total: int | None,
    cwd: str | None,
    stderr: int | None,
) -> None:
    cmd = [_resolve_executable(argv[0]), *argv[1:]]
    if not ctx.hosted:
        returncode = subprocess.call(cmd, cwd=cwd, shell=False)  # noqa: S603  # Fixed argv, shell disabled.
        if returncode:
            raise subprocess.CalledProcessError(returncode, cmd)
        return

    process = subprocess.Popen(  # noqa: S603  # Fixed argv, shell disabled.
        cmd,
        stdout=subprocess.PIPE,
        stderr=stderr,
        cwd=cwd,
        text=True,
        errors="replace",
        shell=False,
    )
    done = threading.Event()

    def watch_cancel() -> None:
        while not done.is_set():
            if ctx.cancelled.wait(_CANCEL_POLL_SECONDS):
                if process.poll() is None:
                    with contextlib.suppress(OSError):
                        process.terminate()
                return

    watcher = threading.Thread(target=watch_cancel, name="subprocess-worker-cancel", daemon=True)
    watcher.start()
    step: int | None = None
    tail: collections.deque[str] = collections.deque(maxlen=_OUTPUT_TAIL_LINES)
    try:
        parse = _try_json if parser is None else parser
        for line in process.stdout or ():
            sys.stderr.write(line)
            sys.stderr.flush()
            stripped = line.rstrip("\r\n")
            if stripped:
                tail.append(stripped)
            record = parse(line)
            if (
                isinstance(record, dict)
                and type(record.get("step")) is int
                and (progress_key is None or progress_key in record)
            ):
                rec_step = record["step"]
                assert isinstance(rec_step, int)  # noqa: S101
                step = rec_step
                raw_total = record.get("total")
                rec_total = raw_total if type(raw_total) is int else total
                metrics = {k: v for k, v in record.items() if k not in {"step", "total"}}
                ctx.progress(rec_step, rec_total, metrics)
        returncode = process.wait()
    finally:
        done.set()
        watcher.join(timeout=0.5)
    if ctx.cancelled.is_set():
        raise ctx.CancelledError(step)
    if returncode:
        detail = f"Command {cmd!r} exited with status {returncode}."
        if tail:
            detail = f"{detail}\nLast output:\n" + "\n".join(tail)
        raise RuntimeError(detail)


def run(
    ctx: _WorkerContext,
    argv: Sequence[str],
    *,
    progress: str | None = None,
    progress_key: str | None = None,
    total: int | None = None,
    cwd: str | None = None,
    merge_stderr: bool = True,
) -> None:
    """Run a native CLI command inside the isolated environment with progress parsing.

    Raises:
        ValueError: If *argv* is empty.
    """
    if not argv:
        msg = "Subprocess argv must not be empty."
        raise ValueError(msg)
    parser = _regex_parser(progress) if progress is not None else None
    is_progress = (lambda record: progress_key in record) if progress_key is not None else None
    stderr = subprocess.STDOUT if merge_stderr else None
    if _supports_parse_line(ctx.run_subprocess):
        ctx.run_subprocess(
            argv,
            total=total,
            is_progress=is_progress,
            parse_line=parser,
            cwd=cwd,
            stderr=stderr,
        )
        return

    # shortcut: pinned Runtime wheel (785f016) lacks parse_line on ctx.run_subprocess;
    # remove _run_fallback and delegate directly to ctx.run_subprocess(..., parse_line=...)
    # once Studio's Runtime pin picks up Phase A.
    _run_fallback(ctx, argv, parser=parser, progress_key=progress_key, total=total, cwd=cwd, stderr=stderr)
