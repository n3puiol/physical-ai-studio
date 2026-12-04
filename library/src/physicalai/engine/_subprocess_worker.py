# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Built-in subprocess training worker executed inside an isolated environment.

Staged directly by ``physicalai.isolate.Worker`` with zero ``physicalai`` imports
and Python 3.10+ standard library only.
"""

from __future__ import annotations

import contextlib
import math
import re
import subprocess  # noqa: S404  # STDOUT constant only; execution delegates to ctx.run_subprocess.
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import Protocol

    class _WorkerContext(Protocol):
        def run_subprocess(self, command: Sequence[str], **kwargs: object) -> None: ...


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
    ctx.run_subprocess(
        argv,
        total=total,
        is_progress=is_progress,
        parse_line=parser,
        cwd=cwd,
        stderr=stderr,
    )
