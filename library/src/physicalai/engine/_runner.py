# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Thin Studio engine job & CLI helpers built on ``physicalai.isolate.Worker``."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from packaging.version import InvalidVersion, Version
from physicalai.isolate import WorkerProtocolError

from physicalai import isolate

from ._environment import supported_versions
from ._types import Environment, Run, TrainHooks, TrainingCancelledError

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from importlib.resources.abc import Traversable  # nosemgrep  # Python 3.10+ only.

_ALL_VISIBLE_DEVICES = frozenset({"auto", "cuda", "gpu"})
_GLOB_CHARS = frozenset("*?[")
_SUBPROCESS_WORKER = Path(__file__).resolve().with_name("_subprocess_worker.py")
RUN_RECORD_NAME = "physicalai_run.json"


def read_run(directory: str | Path, *, filename: str = RUN_RECORD_NAME) -> dict[str, Any]:
    """Read a training run record JSON file from *directory*, returning ``{}`` if absent.

    Returns:
        Parsed JSON object from ``<directory>/<filename>``, or an empty dictionary.

    Raises:
        TypeError: If the file does not contain a JSON object.
    """
    path = Path(directory).expanduser() / filename
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        msg = f"Expected a JSON object in {path}."
        raise TypeError(msg)
    return data


def record_run(
    directory: str | Path,
    data: Mapping[str, Any],
    *,
    merge: bool = True,
    filename: str = RUN_RECORD_NAME,
) -> Path:
    """Write or merge a training run record JSON file in *directory*.

    Args:
        directory: Run or checkpoint directory where *filename* is stored.
        data: Key-value metadata to write.
        merge: When ``True`` (default), merge *data* into any existing JSON object.
        filename: Record filename (defaults to ``physicalai_run.json``).

    Returns:
        Path to the written record file.
    """
    root = Path(directory).expanduser()
    record = read_run(root, filename=filename) if merge else {}
    record.update(data)
    target = root / filename
    target.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return target


def run_job(
    env: Environment,
    entrypoint: str | os.PathLike[str] | Traversable,
    method: str = "train",
    /,
    *,
    handler: str | None = None,
    kwargs: Mapping[str, Any] | None = None,
    device: str | None = None,
    hooks: TrainHooks | None = None,
    accelerator: str = "auto",
    interpreter: str | Path | None = None,
    project: str | Path | None = None,
    expected_version: str | Version | None = None,
    extra_env: Mapping[str, str] | None = None,
    support_paths: Sequence[str | os.PathLike[str] | Traversable] = (),
) -> Any:  # ruff: ignore[any-type]  # Worker jobs return framework-defined structured values.
    """Run one handler method inside *env* through ``physicalai.isolate.Worker``.

    Handles version verification against ``uv.lock`` (and plugin version ranges for
    user-managed interpreters), forwards streaming ``progress`` events to *hooks*,
    maps cooperative cancellation to :class:`TrainingCancelledError`, and returns the
    handler's structured result directly (for training, export, or schema queries).

    Returns:
        The value returned by the worker callable.

    Raises:
        TrainingCancelledError: If *hooks* requested cancellation.
        RuntimeError: If the worker handler raised an exception.
    """
    target = _resolve_target(env, accelerator, interpreter, project)
    variables = dict(os.environ)
    if extra_env:
        variables.update(extra_env)
    if device is not None:
        variables["PHYSICALAI_WORKER_DEVICE"] = device

    supported = supported_versions(env)
    version_check = _version_predicate(supported) if supported is not None else None
    required = str(expected_version) if expected_version is not None else None
    framework = env.owner or env.name or "engine"

    def on_event(name: str, data: dict[str, Any]) -> None:
        if name == "progress" and hooks is not None:
            hooks.on_step(int(data["step"]), data.get("total"), dict(data.get("metrics", {})))

    with isolate.Worker(
        target,
        entrypoint,
        handler=handler,
        package=env.package,
        expected_version=required,
        supported_versions=version_check,
        env=variables,
        support_paths=support_paths,
        capture_stderr=True,
        log_label=f"{framework} worker",
    ) as worker:
        try:
            return worker.call(
                method,
                on_event=on_event if hooks is not None else None,
                should_stop=hooks.should_stop if hooks is not None else None,
                **dict(kwargs or {}),
            )
        except isolate.WorkerCancelledError as exc:
            raise TrainingCancelledError(exc.step) from exc
        except isolate.WorkerError as exc:
            msg = f"{framework} worker raised {exc.error}: {exc.detail}"
            raise RuntimeError(msg) from exc


def run_worker(
    env: Environment,
    entrypoint: str | os.PathLike[str] | Traversable,
    method: str = "train",
    /,
    *,
    handler: str | None = None,
    kwargs: Mapping[str, Any] | None = None,
    device: str = "auto",
    hooks: TrainHooks | None = None,
    accelerator: str = "auto",
    interpreter: str | Path | None = None,
    project: str | Path | None = None,
    expected_version: str | Version | None = None,
    extra_env: Mapping[str, str] | None = None,
    support_paths: Sequence[str | os.PathLike[str] | Traversable] = (),
) -> Run:
    """Run a training worker method inside *env* and wrap its result into a :class:`Run`.

    Returns:
        A :class:`Run` holding the worker's native output and checkpoint paths.
    """
    result = run_job(
        env,
        entrypoint,
        method,
        handler=handler,
        kwargs=kwargs,
        device=device,
        hooks=hooks,
        accelerator=accelerator,
        interpreter=interpreter,
        project=project,
        expected_version=expected_version,
        extra_env=extra_env,
        support_paths=support_paths,
    )
    framework = env.owner or env.name or "engine"
    if not isinstance(result, dict):
        return Run(framework=framework, output_dir=None, checkpoint=None)
    return Run(
        framework=framework,
        output_dir=_optional_path(result, "output_dir"),
        checkpoint=_optional_path(result, "checkpoint"),
    )


def run_subprocess_job(  # ruff: ignore[too-many-arguments]  # Keyword-only options mirror run_job + subprocess controls.
    env: Environment,
    command: Sequence[str],
    /,
    *,
    output_dir: str | os.PathLike[str] | None = None,
    checkpoint: str | None = None,
    progress: str | re.Pattern[str] | None = None,
    progress_key: str | None = None,
    total: int | None = None,
    merge_stderr: bool = True,
    cwd: str | os.PathLike[str] | None = None,
    device: str = "auto",
    hooks: TrainHooks | None = None,
    accelerator: str = "auto",
    interpreter: str | Path | None = None,
    project: str | Path | None = None,
    expected_version: str | Version | None = None,
    extra_env: Mapping[str, str] | None = None,
) -> Run:
    """Run a native CLI command inside *env* without a plugin-authored worker script.

    Validates arguments on the host before preparing *env* or starting a worker,
    streams regex or JSON-line progress to *hooks*, and resolves *checkpoint*
    relative to *output_dir* after the command exits.

    Returns:
        A :class:`Run` holding *output_dir* and the resolved checkpoint path, if any.
    """
    progress_pattern = _validate_subprocess_job(
        command=command,
        output_dir=output_dir,
        checkpoint=checkpoint,
        progress=progress,
        progress_key=progress_key,
    )
    run_job(
        env,
        _SUBPROCESS_WORKER,
        "run",
        kwargs={
            "argv": list(command),
            "progress": progress_pattern,
            "progress_key": progress_key,
            "total": total,
            "cwd": os.fspath(cwd) if cwd is not None else None,
            "merge_stderr": merge_stderr,
        },
        device=device,
        hooks=hooks,
        accelerator=accelerator,
        interpreter=interpreter,
        project=project,
        expected_version=expected_version,
        extra_env=extra_env,
    )
    framework = env.owner or env.name or "engine"
    resolved_output_dir = Path(output_dir) if output_dir is not None else None
    resolved_checkpoint = (
        _resolve_checkpoint(resolved_output_dir, checkpoint)
        if resolved_output_dir is not None and checkpoint is not None
        else None
    )
    return Run(framework=framework, output_dir=resolved_output_dir, checkpoint=resolved_checkpoint)


def run_cli(
    env: Environment,
    command: Sequence[str],
    *,
    entrypoint: str | os.PathLike[str] | Traversable | None = None,
    handler: str | None = None,
    method: str = "train",
    kwargs: Mapping[str, Any] | None = None,
    accelerator: str = "auto",
    interpreter: str | Path | None = None,
    project: str | Path | None = None,
    extra_env: Mapping[str, str] | None = None,
    support_paths: Sequence[str | os.PathLike[str] | Traversable] = (),
) -> int:
    """Run a native command or worker handler with inherited terminal streams.

    Delegates to :func:`physicalai.isolate.run_command` or :func:`physicalai.isolate.run_handler`,
    handing the terminal foreground to the child so interactive prompts and Ctrl+C work cleanly.

    Returns:
        The native exit status.
    """
    target = _resolve_target(env, accelerator, interpreter, project)
    variables = {**os.environ, **(extra_env or {})}
    if entrypoint is None:
        return isolate.run_command(target, command, env=variables)
    call_kwargs = dict(kwargs) if kwargs is not None else {"argv": list(command)}
    return isolate.run_handler(
        target,
        entrypoint,
        method,
        handler=handler,
        kwargs=call_kwargs,
        env=variables,
        support_paths=support_paths,
    )


def visible_devices(device: str) -> dict[str, str]:
    """Return the ``CUDA_VISIBLE_DEVICES`` setting that exposes only *device* to a worker.

    ``cuda:N`` is an index into the caller's visible GPUs: with ``CUDA_VISIBLE_DEVICES=2,3``,
    ``cuda:1`` selects GPU 3.

    Returns:
        Environment overrides; empty for ``auto``, ``cuda`` and ``gpu``, which keep every visible GPU.

    Raises:
        ValueError: If *device* is not CUDA or the index is outside the caller's visible GPUs.
    """
    normalized = device.strip().lower()
    if normalized in _ALL_VISIBLE_DEVICES:
        return {}
    index = normalized.removeprefix("cuda:")
    if not normalized.startswith("cuda:") or not index.isdigit():
        msg = f"Device {device!r} is not a CUDA device; use cuda, cuda:N or auto."
        raise ValueError(msg)
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is None:
        return {"CUDA_VISIBLE_DEVICES": index}
    visible = [entry.strip() for entry in mask.split(",") if entry.strip()]
    if int(index) >= len(visible):
        msg = f"{device} is outside CUDA_VISIBLE_DEVICES={mask!r}, which exposes {len(visible)} device(s)."
        raise ValueError(msg)
    return {"CUDA_VISIBLE_DEVICES": visible[int(index)]}


def _resolve_target(
    env: Environment,
    accelerator: str,
    interpreter: str | Path | None,
    project: str | Path | None = None,
) -> isolate.PreparedEnvironment | isolate.ExternalInterpreter:
    if interpreter is not None:
        return isolate.ExternalInterpreter(interpreter, project=project)
    return env.prepare(accelerator)


def _version_predicate(supported: Any) -> Any:  # ruff: ignore[any-type]
    def check(raw_version: str) -> bool:
        try:
            return Version(raw_version) in supported
        except InvalidVersion:
            return False

    return check


def _optional_path(message: Mapping[str, Any], key: str) -> Path | None:
    value = message.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        msg = f"Worker result has an invalid {key!r} path."
        raise TypeError(msg)
    return Path(value)


def _validate_subprocess_job(
    *,
    command: Sequence[str],
    output_dir: str | os.PathLike[str] | None,
    checkpoint: str | None,
    progress: str | re.Pattern[str] | None,
    progress_key: str | None,
) -> str | None:
    if isinstance(command, (str, bytes)) or not command or not command[0]:
        msg = "Subprocess command must be a non-empty sequence of arguments."
        raise ValueError(msg)
    if progress is not None and progress_key is not None:
        msg = "Specify either 'progress' or 'progress_key', not both."
        raise ValueError(msg)
    pattern: str | None = None
    if progress is not None:
        if isinstance(progress, re.Pattern):
            compiled = progress
        else:
            try:
                compiled = re.compile(progress)
            except re.error as exc:
                msg = f"Invalid progress regex {progress!r}: {exc}"
                raise ValueError(msg) from exc
        if "step" not in compiled.groupindex:
            msg = f"Progress regex {compiled.pattern!r} must define a (?P<step>...) named group."
            raise ValueError(msg)
        pattern = compiled.pattern
    if checkpoint is not None:
        if not checkpoint:
            msg = "Checkpoint path must not be empty."
            raise ValueError(msg)
        checkpoint_path = Path(checkpoint)
        if checkpoint_path.is_absolute():
            msg = f"Checkpoint path {checkpoint!r} must be relative to output_dir."
            raise ValueError(msg)
        if ".." in checkpoint_path.parts:
            msg = f"Checkpoint path {checkpoint!r} must not contain '..'."
            raise ValueError(msg)
        if output_dir is None:
            msg = f"Relative checkpoint {checkpoint!r} requires output_dir."
            raise ValueError(msg)
    return pattern


def _natural_sort_key(path: Path) -> list[tuple[int, int, str]]:
    return [(0, int(chunk), "") if chunk.isdigit() else (1, 0, chunk) for chunk in re.split(r"(\d+)", str(path))]


def _resolve_checkpoint(output_dir: Path, checkpoint: str) -> Path | None:
    base = output_dir.resolve()
    if any(ch in checkpoint for ch in _GLOB_CHARS):
        matches = list(base.glob(checkpoint))
    else:
        candidate = base / checkpoint
        matches = [candidate] if candidate.exists() or candidate.is_symlink() else []
    if not matches:
        return None

    resolved_matches: list[tuple[Path, Path]] = []
    for match in matches:
        resolved = match.resolve()
        if not resolved.is_relative_to(base):
            msg = f"Checkpoint path {checkpoint!r} escapes output_dir {output_dir}: {resolved}"
            raise ValueError(msg)
        if not resolved.exists():
            continue
        resolved_matches.append((match, resolved))
    if not resolved_matches:
        return None
    resolved_matches.sort(key=lambda pair: _natural_sort_key(pair[0].relative_to(base)))
    return resolved_matches[-1][1]


__all__ = [
    "RUN_RECORD_NAME",
    "WorkerProtocolError",
    "read_run",
    "record_run",
    "run_cli",
    "run_job",
    "run_subprocess_job",
    "run_worker",
    "visible_devices",
]
