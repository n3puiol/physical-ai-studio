# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Standalone tests for the LeRobot engine plugin."""

from __future__ import annotations

from typing import TYPE_CHECKING

from physicalai.engine import Engine

from physicalai_lerobot_policy_plugin import engine as engine_module
from physicalai_lerobot_policy_plugin.engine import (
    LeRobotEngine,
    _read_config_field,  # ruff: ignore[import-private-name]
    _resolve_policy_type,  # ruff: ignore[import-private-name]
)

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def test_engine_is_a_lightweight_framework_specific_engine_class() -> None:
    assert issubclass(LeRobotEngine, Engine)
    assert LeRobotEngine.framework == "lerobot"
    assert LeRobotEngine.env is not None
    assert LeRobotEngine.env.owner == "lerobot"


def test_read_config_field_candidate_order_and_fallback(tmp_path: Path) -> None:
    both = tmp_path / "both"
    both.mkdir()
    (both / "config.json").write_text('{"type": "pi05", "device": "cuda"}', encoding="utf-8")
    (both / "train_config.json").write_text('{"policy": {"type": "smolvla", "device": "xpu"}}', encoding="utf-8")

    assert _read_config_field(str(both), "type", policy_config=True) == "pi05"
    assert _read_config_field(str(both), "type", policy_config=False) == "smolvla"
    assert _read_config_field(str(both), "device", policy_config=True, fallback_top_level=True) == "cuda"
    assert _read_config_field(str(both), "device", policy_config=False, fallback_top_level=True) == "xpu"

    nested_blank = tmp_path / "nested_blank.json"
    nested_blank.write_text(
        '{"policy": {"type": "  ", "device": " "}, "type": "act", "device": "cpu"}',
        encoding="utf-8",
    )

    assert _read_config_field(str(nested_blank), "type", fallback_top_level=False) is None
    assert _read_config_field(str(nested_blank), "device", fallback_top_level=True) == "cpu"

    top_level = tmp_path / "top_level.json"
    top_level.write_text('{"type": " act "}', encoding="utf-8")
    assert _read_config_field(str(top_level), "type") == "act"
    assert _read_config_field("", "type") is None
    assert _read_config_field(None, "type") is None


def test_resolve_policy_type_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text('{"type": "pi05"}', encoding="utf-8")
    train_config = tmp_path / "train_config.json"
    train_config.write_text('{"policy": {"type": "diffusion"}}', encoding="utf-8")

    assert _resolve_policy_type(policy_path=str(checkpoint), policy_type="act", config_path=str(train_config)) == "pi05"
    assert _resolve_policy_type(policy_path="  ", policy_type=" smolvla ", config_path=str(train_config)) == "smolvla"
    assert _resolve_policy_type(policy_path=None, policy_type="", config_path=str(train_config)) == "diffusion"
    assert _resolve_policy_type(policy_path=None, policy_type=None, config_path=None) is None

    monkeypatch.setattr(engine_module, "_hub_policy_type", lambda repo_id: "smolvla" if repo_id == "org/repo" else None)
    assert _resolve_policy_type(policy_path="org/repo", policy_type="act", config_path=str(train_config)) == "smolvla"
    # An unreadable policy_path must not silently fall back to policy_type or config_path.
    assert _resolve_policy_type(policy_path="org/missing", policy_type="act", config_path=str(train_config)) is None
