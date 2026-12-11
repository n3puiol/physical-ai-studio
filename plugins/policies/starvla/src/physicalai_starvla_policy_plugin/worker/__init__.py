# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Modules executed inside the pinned StarVLA worker environments.

``physicalai.isolate.Worker`` adds this folder to ``sys.path`` before loading a
handler, so sibling modules import each other by top-level name and must stay
compatible with the environments' Python 3.10 interpreter. Workers call upstream
as it is; ``starvla_patches`` holds every adaptation of it.
"""
