# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Runtime postprocessors that GR00T packages declare in their manifest."""

from __future__ import annotations

# shortcut: preserves compatibility for pre-migration manifests referencing
# physicalai_gr00t_policy_plugin.postprocessors.BinaryGripperPostprocessor, remove once
# pre-migration GR00T packages are no longer supported.
from physicalai.inference.postprocessors import BinaryGripperPostprocessor

__all__ = ["BinaryGripperPostprocessor"]
