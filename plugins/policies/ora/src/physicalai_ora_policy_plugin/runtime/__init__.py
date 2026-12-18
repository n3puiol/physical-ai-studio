# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Register the Ora Runtime adapter without importing it."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from physicalai.inference.adapters.registry import RuntimeAdapterRegistry

_RUNTIME_ADAPTER_MODULE = "physicalai_ora_policy_plugin.runtime.adapter"


def register(registry: RuntimeAdapterRegistry) -> None:
    """Register the Ora adapter lazily for ``.ora`` artifacts."""
    registry.register_lazy_module("ora", _RUNTIME_ADAPTER_MODULE, extensions=(".ora",))


__all__ = ["register"]
