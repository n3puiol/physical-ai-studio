# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shared fixtures: a tiny checkpoint folder with Ora's file layout and digests."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any

import pytest

from physicalai_ora_policy_plugin.runtime.descriptor import EMBODIMENT

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


@pytest.fixture
def make_checkpoint(tmp_path: Path) -> Callable[..., Path]:
    """Build checkpoint folders; keyword arguments override ``config.json`` and ``action_config.json``.

    Returns:
        The factory.
    """

    def make(name: str = "checkpoint", *, action: dict[str, Any] | None = None, **config: Any) -> Path:  # ruff: ignore[any-type]
        root = tmp_path / name
        root.mkdir()

        def reference(path: str) -> dict[str, str]:
            return {"path": path, "sha256": hashlib.sha256((root / path).read_bytes()).hexdigest()}

        (root / "norm_stats.json").write_text(json.dumps({EMBODIMENT: {}}), encoding="utf-8")
        for path in (
            "ora_config.json",
            "action_tokenizer_stats.json",
            "chat_template.jinja",
            "tokenizer.json",
            "tokenizer_config.json",
            "preprocessor_config.json",
            "video_preprocessor_config.json",
        ):
            (root / path).write_text("{}", encoding="utf-8")
        (root / "action_tokenizer.pt").write_bytes(b"codec")
        (root / "model.safetensors").write_bytes(b"weights")
        contents = {
            "action_config.json": {
                "action_protocol": "direct_action_v1",
                "emitted_action_horizon": 5,
                "trained_action_start_offset_steps": 5,
                "action_tokenizer_checkpoint": reference("action_tokenizer.pt"),
                "action_tokenizer_statistics": reference("action_tokenizer_stats.json"),
                **(action or {}),
            },
            "config.json": {
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "ora_precision": "bf16",
                "ora_native_config": reference("ora_config.json"),
                "ora_norm_stats": reference("norm_stats.json"),
                **config,
            },
        }
        for path, content in contents.items():
            (root / path).write_text(json.dumps(content), encoding="utf-8")
        return root

    return make
