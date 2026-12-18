# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Modules executed inside the pinned Ora worker environments.

``physicalai.isolate.Worker`` adds this folder to ``sys.path`` before loading a
handler, so sibling modules import each other by top-level name.
"""
