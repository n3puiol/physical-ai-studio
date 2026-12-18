# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Runtime-isolate environment declarations and provenance helpers for Ora.

This package is safe to import on Runtime-only hosts. It declares
``physicalai.isolate.Environment`` values directly without importing
``physicalai.engine``, ``physicalai-train``, or ``physicalai.inference``.
"""

from __future__ import annotations

from importlib import resources  # nosemgrep  # Python 3.10+ only.
from typing import TYPE_CHECKING, Any

from physicalai.isolate import (
    BundledPatches,
    Environment,
    GitProject,
    SyncProfile,
    environment_record,
    require_environment,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

FRAMEWORK = "ora"
DISTRIBUTION = "physicalai-ora-policy-plugin"
PROJECT_ENV = "PHYSICALAI_WORKER_PROJECT"
_PACKAGE = resources.files("physicalai_ora_policy_plugin")
WORKER_DIR = _PACKAGE / "worker"

UPSTREAM = GitProject(
    repository="https://github.com/amazon-far/Ora.git",
    revision="a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da",
)

OPENVINO_PROJECT = BundledPatches(
    _PACKAGE / "envs" / "patches",
    files=("0001-Set-aside-the-root-uv-project.patch", "0003-Add-an-OpenVINO-project-as-the-root-uv-project.patch"),
    tree="21fc43d0007adc4579b689a44e3b770bca04055c",
    license="Apache-2.0",
)
"""Puts a small locked project of our own at the checkout root, because upstream has none for OpenVINO."""

REFERENCE = Environment(
    source=UPSTREAM,
    profile=SyncProfile(python="3.12"),
    name="reference",
    owner=FRAMEWORK,
    package="ora",
    distribution=DISTRIBUTION,
)
"""Upstream's own root project: plain PyTorch and Transformers, unpatched."""

OPENVINO = Environment(
    source=GitProject(UPSTREAM.repository, UPSTREAM.revision, patches=OPENVINO_PROJECT),
    profile=SyncProfile(python="3.12"),
    name="openvino",
    owner=FRAMEWORK,
    package="openvino",
    distribution=DISTRIBUTION,
)
"""OpenVINO, for Intel GPUs and CPU. Converts checkpoints and runs the result.

It has one profile for every device: PyTorch only prepares inputs, on the CPU.
"""

FORMAT_ENVIRONMENTS: dict[str, Environment] = {"openvino": OPENVINO, "reference": REFERENCE}
"""Package format to the environment that runs it."""


def provenance(env: Environment) -> dict[str, Any]:
    """Describe an environment for package records.

    Returns:
        Environment name, canonical isolate key, framework, and source provenance.
    """
    record = environment_record(env, include_source=True)
    for series in record.get("source", {}).get("patches", []):
        if series.get("kind") == "bundled":
            # Runtime records where the patches are installed; a package must not carry a local path.
            series["directory"] = f"{DISTRIBUTION}/envs/patches"
    return record


def match_package_environment(record: Mapping[str, Any], package_format: str) -> Environment:
    """Resolve a package's saved environment record to the environment for its format.

    Returns:
        The matching concrete single-profile :class:`~physicalai.isolate.Environment`.

    Raises:
        ValueError: If *record* is not the installed environment for *package_format*.
    """
    try:
        return require_environment(record, [FORMAT_ENVIRONMENTS[package_format]])
    except (TypeError, ValueError) as exc:
        msg = (
            "This Ora package was built in a different environment than the installed plugin provides; "
            "install the plugin version that produced it."
        )
        raise ValueError(msg) from exc
