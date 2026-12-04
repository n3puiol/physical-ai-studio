# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""General utility helpers for isolated training workers.

Python 3.10+ standard library only; zero ``physicalai`` imports.
"""

from __future__ import annotations

import contextlib
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Generator, MutableMapping, Sequence

_MISSING = object()


def single_gpu(environ: MutableMapping[str, str]) -> str | None:
    """Narrow ``CUDA_VISIBLE_DEVICES`` to the first visible GPU for single-GPU frameworks.

    Leaves *environ* unchanged when running under a distributed launcher
    (``WORLD_SIZE > 1``) or when ``CUDA_VISIBLE_DEVICES`` already exposes at
    most one device. Must run before CUDA initializes.

    Returns:
        The device now in ``CUDA_VISIBLE_DEVICES``, or ``None`` if *environ* was unchanged.
    """
    if int(environ.get("WORLD_SIZE", "1")) > 1:
        return None
    visible = environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        environ["CUDA_VISIBLE_DEVICES"] = "0"
        return "0"
    devices = [device.strip() for device in visible.split(",") if device.strip()]
    if len(devices) <= 1:
        return None
    environ["CUDA_VISIBLE_DEVICES"] = devices[0]
    return devices[0]


@contextlib.contextmanager
def patched(obj: Any, attr: str, value: Any) -> Generator[None, None, None]:  # ruff: ignore[any-type]
    """Temporarily set *attr* on *obj* to *value* and restore the previous state on exit.

    Yields:
        Control while *attr* holds *value*.
    """
    try:
        namespace = vars(obj)
    except TypeError:
        previous = getattr(obj, attr, _MISSING)
        setattr(obj, attr, value)
        try:
            yield
        finally:
            if previous is _MISSING:
                delattr(obj, attr)
            else:
                setattr(obj, attr, previous)
        return

    had_own = attr in namespace
    previous = namespace.get(attr, _MISSING)
    setattr(obj, attr, value)
    try:
        yield
    finally:
        if had_own:
            setattr(obj, attr, previous)
        else:
            delattr(obj, attr)


@contextlib.contextmanager
def argv_context(argv: Sequence[str]) -> Generator[None, None, None]:
    """Temporarily replace ``sys.argv`` with *argv* and restore it on exit.

    Yields:
        Control while ``sys.argv`` is replaced.
    """
    previous = list(sys.argv)
    sys.argv = [str(token) for token in argv]
    try:
        yield
    finally:
        sys.argv = previous


__all__ = [
    "argv_context",
    "patched",
    "single_gpu",
]
