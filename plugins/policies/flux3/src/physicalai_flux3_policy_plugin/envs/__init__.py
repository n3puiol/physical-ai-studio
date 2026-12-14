# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Locked worker environments and entrypoints for FLUX 3 Action."""

from __future__ import annotations

from importlib import resources  # nosemgrep  # Python 3.10+ only.

from physicalai.isolate import BundledProject, Environment, SyncProfile

_PACKAGE = resources.files("physicalai_flux3_policy_plugin")
WORKER_FILE = _PACKAGE / "worker.py"
# Folder entrypoint of the OpenVINO export and inference workers (handlers ``flux3_ov_export:export`` and
# ``flux3_ov_infer:InferenceServer``); its modules import each other, so the folder goes on the worker's path.
OPENVINO_WORKER_DIR = _PACKAGE / "ov_worker"

# Upstream publishes CUDA 12.8 Torch only, and NATTEN wheels are built per Torch/CUDA pair.
ENV = Environment(
    source=BundledProject(_PACKAGE / "envs" / "default"),
    profiles={"cu128": SyncProfile(python="3.12")},
    name="default",
    owner="flux3",
    package="flux-action",
    distribution="physicalai-flux3-policy-plugin",
)

# Same flux-action commit with CPU Torch, OpenVINO and NNCF, without NATTEN or CUDA. The plugin's worker code
# overrides what OpenVINO cannot convert; it exports packages and runs them on OpenVINO devices (GPU, CPU).
OPENVINO_ENV = Environment(
    source=BundledProject(_PACKAGE / "envs" / "openvino"),
    profiles={"cpu": SyncProfile(python="3.12")},
    name="openvino",
    owner="flux3",
    package="flux-action",
    distribution="physicalai-flux3-policy-plugin",
)

__all__ = ["ENV", "OPENVINO_ENV", "OPENVINO_WORKER_DIR", "WORKER_FILE"]
