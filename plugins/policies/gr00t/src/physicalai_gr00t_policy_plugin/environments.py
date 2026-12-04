# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Runtime-isolate environment declarations and provenance helpers for GR00T.

This module is safe to import on Runtime-only hosts. It declares
``physicalai.isolate.Environment`` values directly without importing
``physicalai.engine`` or ``physicalai-train``.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from importlib import resources  # nosemgrep  # Python 3.10+ only.
from pathlib import Path
from typing import Any

from physicalai.inference.adapters.isolated import environment_record, require_environment
from physicalai.isolate import Environment, GitProject, PatchFile, PublishedPatches, SyncProfile

from .package import BACKEND as FRAMEWORK
from .package import FORMAT_NATIVE, FORMAT_OPENVINO

DISTRIBUTION = "physicalai-gr00t-policy-plugin"
PROJECT_ENV = "PHYSICALAI_WORKER_PROJECT"
_PACKAGE = resources.files("physicalai_gr00t_policy_plugin")
WORKER_DIR = _PACKAGE / "_worker"

UPSTREAM = GitProject(
    repository="https://github.com/NVIDIA/Isaac-GR00T.git",
    revision="3df8b3825d67f755e69141446f4315f281b9b7e6",
)

ROBOTICS_AI_SUITE_OPENVINO = PublishedPatches(
    repository="https://github.com/open-edge-platform/robotics-ai-suite.git",
    revision="2960959ae6cc6d45150316ed6612f686c2d915b7",
    directory="src/pipelines/gr00t-n1d7-ov/patches",
    files=(
        PatchFile(
            "0001-Add-OpenVINO-model-convert-inference-code.patch",
            "2e7d6355b948926a965ee30df1bc2d7623a51233547d90e8eea16a967188ed2d",
        ),
        PatchFile(
            "0002-Add-lazy-set-static-shape.patch",
            "da7c5266e69362ec4f81bfcf995babfbbeb7f8ff3005fc002d7974137dc86fa0",
        ),
        PatchFile(
            "0003-Add-static-LLM-seq_len-padding-via-llm-lang-tokens.patch",
            "2d47606257fff4214825a8daf82056170c6111dc80f51f674b6c1310eba880e6",
        ),
        PatchFile(
            "0004-Enable-gr00t-n1.7-sonic-pipeline-on-ov.patch",
            "8ea2712b3c3235582a1c491fe81dfda4bd8c4a67be0c37b405f75049e077e912",
        ),
        PatchFile(
            "0005-Refresh-OpenVINO-export-and-inference-READMEs.patch",
            "e91d474388ae3a8ceb815c1f777952dceecb45e862edd77ab578ed08714d9a3d",
        ),
        PatchFile(
            "0006-Enable-3-camera-in-embodiment-tag-UNITREE_G1_SONIC.patch",
            "703fccdef8504b1fe3885b90051fa022e208e2decf97a3a210135d5e37d3e6a3",
        ),
        PatchFile(
            "0007-Address-Bandit-findings.patch",
            "b867bb2e27bfc569457f192b73c79f613f79e4fdf20a3da6bbece41524488227",
        ),
        PatchFile(
            "0008-single-OV-server-path-honor-llm_static_seq_len-paddi.patch",
            "ceb5527f9f558260dccf8617339d24b0e45d4543b228da183e1ec93de489cb09",
        ),
    ),
    tree="d657bcb89b8937495b8c849d7cfb8c9f3d1e5601",
    license="Apache-2.0",
    mirror=_PACKAGE / "patches" / "robotics-ai-suite-gr00t-n1d7-ov",
)

NATIVE = Environment(
    source=UPSTREAM,
    profiles={"cu128": SyncProfile(python="3.10")},
    name="default",
    owner=FRAMEWORK,
    package="gr00t",
    distribution=DISTRIBUTION,
)

OPENVINO = Environment(
    source=GitProject(UPSTREAM.repository, UPSTREAM.revision, patches=ROBOTICS_AI_SUITE_OPENVINO),
    profiles={"cpu": SyncProfile(python="3.12")},
    name="robotics-ai-suite-openvino",
    owner=FRAMEWORK,
    package="gr00t",
    distribution=DISTRIBUTION,
)

ENVIRONMENTS: dict[str, Environment] = {
    NATIVE.name or "default": NATIVE,
    OPENVINO.name or "robotics-ai-suite-openvino": OPENVINO,
}
PACKAGE_ENVIRONMENTS: dict[str, Environment] = {FORMAT_NATIVE: NATIVE, FORMAT_OPENVINO: OPENVINO}
_LEGACY_ACCELERATORS: dict[str, tuple[str, ...]] = {
    "default": ("cu128",),
    "robotics-ai-suite-openvino": ("cpu",),
}


def provenance(env: Environment) -> dict[str, Any]:
    """Describe an environment for package and run records.

    Returns:
        Environment name, canonical isolate key, framework, and source provenance.
    """
    return {
        **environment_record(env),
        "framework": env.owner or FRAMEWORK,
        "source": env.source.provenance(),
    }


def match_package_environment(record: Mapping[str, Any]) -> Environment:
    """Resolve a package's saved environment record to a concrete GR00T environment.

    Checks canonical ``isolate.Environment.key()`` via :func:`require_environment`
    first, then falls back to legacy ``WorkerEnv`` v2 keys so pre-port GR00T
    packages remain loadable.

    Returns:
        The matching concrete single-profile :class:`~physicalai.isolate.Environment`.

    Raises:
        ValueError: If *record* does not match any installed GR00T environment.
    """
    try:
        return require_environment(record, ENVIRONMENTS.values())
    except (TypeError, ValueError) as exc:
        # shortcut: pre-port GR00T packages stored WorkerEnv v2 keys; drop once no pre-port packages remain.
        if isinstance(record, Mapping):
            name = record.get("name")
            key = record.get("key")
            env = ENVIRONMENTS.get(name) if isinstance(name, str) else None
            if env is not None and isinstance(key, str) and key == _legacy_key(env):
                return env.for_accelerator()
        msg = (
            "This GR00T package was built in a different environment than the installed plugin provides; "
            "install the plugin version that produced it."
        )
        raise ValueError(msg) from exc


def resolve_project(
    interpreter: str | Path | None,
    project: str | Path | None = None,
) -> Path | None:
    """Resolve the Isaac-GR00T checkout for a user-managed interpreter.

    Managed environments supply their own checkout through ``physicalai.isolate``
    and return ``None``.

    Args:
        interpreter: User-managed worker interpreter, or ``None`` for a managed environment.
        project: Checkout used by *interpreter*; defaults to ``$PHYSICALAI_WORKER_PROJECT``.

    Returns:
        The expanded checkout path for *interpreter*, or ``None`` when *interpreter* is ``None``.

    Raises:
        ValueError: If *interpreter* is set without *project* or ``$PHYSICALAI_WORKER_PROJECT``.
    """
    if interpreter is None:
        return None
    checkout = project if project is not None else os.environ.get(PROJECT_ENV)
    if not checkout:
        msg = f"Pass project= or set {PROJECT_ENV} to the Isaac-GR00T checkout used by {interpreter}."
        raise ValueError(msg)
    return Path(checkout).expanduser()


def _legacy_key(env: Environment) -> str:
    # shortcut: WorkerEnv v2 hash used by pre-port GR00T packages; remove with legacy fallback above.
    name = env.name or "default"
    accelerators = _LEGACY_ACCELERATORS.get(name, env.accelerators)
    identity = {
        "format": 2,
        "framework": env.owner or FRAMEWORK,
        "name": name,
        "python": env.profile.python,
        "extras": {accelerator: list(env.profile.extras) for accelerator in sorted(accelerators)},
        "source": env.source.identity(),
    }
    payload = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
