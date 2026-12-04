# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Helpers shared by the GR00T worker modules.

Workers run inside the pinned GR00T environments (Python 3.10 or 3.12), not in
the host. ``physicalai.isolate.Worker`` adds the ``_worker/`` folder to
``sys.path``, so sibling worker modules are imported by top-level name.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

_PROJECT_ENV = "PHYSICALAI_WORKER_PROJECT"
_AUTO_MODULES = (
    "transformers.models.auto.configuration_auto",
    "transformers.models.auto.auto_factory",
    "transformers.models.auto.tokenization_auto",
    "transformers.models.auto.processing_auto",
    "transformers.models.auto.image_processing_auto",
    "transformers.models.auto.feature_extraction_auto",
    "transformers.models.auto.video_processing_auto",
)


def source_dir() -> Path:
    """Return the Isaac-GR00T checkout this environment was built from.

    ``physicalai.isolate`` sets ``PHYSICALAI_WORKER_PROJECT`` for managed
    environments; users of their own interpreter pass ``project=`` or set it
    themselves.

    Returns:
        The pinned (and possibly patched) checkout.

    Raises:
        RuntimeError: If the variable is missing.
    """
    configured = os.environ.get(_PROJECT_ENV)
    if not configured:
        msg = f"{_PROJECT_ENV} must name the Isaac-GR00T checkout of this environment."
        raise RuntimeError(msg)
    return Path(configured)


def disable_remote_code() -> None:
    """Refuse to execute Python code downloaded with a model repository.

    Upstream GR00T requests ``trust_remote_code=True`` by default. The pinned
    model repositories contain no custom code, so this guard changes nothing for
    them; it prevents a different or modified repository from executing code.
    Every remote-code path in Transformers goes through
    ``get_class_from_dynamic_module``, which this replaces in each module that
    imported it.
    """
    dynamic = importlib.import_module("transformers.dynamic_module_utils")
    original = dynamic.__dict__.get("get_class_from_dynamic_module")
    for name in _AUTO_MODULES:
        try:
            importlib.import_module(name)  # nosemgrep  # Fixed Transformers module names.
        except ImportError:
            continue

    def refuse(*_args: object, **_kwargs: object) -> None:
        msg = "Loading Python code from a model repository is disabled by the Physical AI GR00T plugin."
        raise RuntimeError(msg)

    for module in list(sys.modules.values()):
        namespace = getattr(module, "__dict__", None)
        if not isinstance(namespace, dict) or not str(namespace.get("__name__", "")).startswith("transformers"):
            continue
        if namespace.get("get_class_from_dynamic_module") is original:
            namespace["get_class_from_dynamic_module"] = refuse
