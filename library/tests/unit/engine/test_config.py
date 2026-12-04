# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import subprocess
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import pytest

from physicalai.engine import (
    DataclassCliConfig,
    dataclass_json_schema,
    flatten_dotted_settings,
    format_native_value,
    parse_cli_flags,
    resolve_worker_device,
    settings_to_flags,
)


class _FakeTorchDtype:
    pass


@dataclass
class _WithFakeDtype:
    precision: _FakeTorchDtype
    steps: int = 5


def test_dataclass_json_schema_never_imports_torch_and_describes_torch_dtype_when_loaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = """
import dataclasses, sys
from physicalai.engine import dataclass_json_schema

@dataclasses.dataclass
class Plain:
    steps: int = 10
    label: str = "demo"

schema = dataclass_json_schema(Plain)
assert "torch" not in sys.modules
assert schema["properties"]["steps"]["type"] == "integer"
"""
    res = subprocess.run([sys.executable, "-c", script], check=False, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr

    fake_torch = types.ModuleType("torch")
    fake_torch.dtype = _FakeTorchDtype  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    schema = dataclass_json_schema(_WithFakeDtype)
    assert schema["properties"]["precision"]["type"] == "string"
    assert "__pydantic_config__" not in vars(_WithFakeDtype)


def test_flatten_format_and_settings_to_flags() -> None:
    nested = {
        "policy": {"type": "act", "use_amp": True, "chunk_size": 16, "tags": ["a", "b"], "opt": None},
        "steps": 100,
    }
    flat = flatten_dotted_settings(nested)
    assert flat == {
        "policy.type": "act",
        "policy.use_amp": True,
        "policy.chunk_size": 16,
        "policy.tags": ["a", "b"],
        "policy.opt": None,
        "steps": 100,
    }

    assert format_native_value(True) == "true"
    assert format_native_value(False) == "false"
    assert format_native_value(None) == "null"
    assert format_native_value([1, 2]) == "[1,2]"

    dotted = settings_to_flags(nested, style="dotted")
    assert dotted == [
        "--policy.type=act",
        "--policy.use_amp=true",
        "--policy.chunk_size=16",
        '--policy.tags=["a","b"]',
        "--policy.opt=null",
        "--steps=100",
    ]

    kebab = settings_to_flags({"max_steps": 50, "use_wandb": False, "tune_llm": True, "empty": None}, style="kebab")
    assert kebab == ["--max-steps", "50", "--no-use-wandb", "--tune-llm"]

    with pytest.raises(ValueError, match="Invalid setting name"):
        flatten_dotted_settings({"bad name": 1})

    deep: dict[str, Any] = {"leaf": 1}
    for _ in range(12):
        deep = {"nest": deep}
    with pytest.raises(ValueError, match="maximum nesting depth"):
        flatten_dotted_settings(deep, max_depth=3)

    with pytest.raises(ValueError, match="Unsupported flag style"):
        settings_to_flags({"a": 1}, style="other")  # type: ignore[arg-type]


def test_parse_cli_flags_and_resolve_worker_device() -> None:
    argv = [
        "--policy.type=act",
        "--ignored",
        "--policy.device",
        "cuda:0",
        "--policy.type",
        "diffusion",
        "--config_path=/tmp/cfg.json",
    ]
    parsed = parse_cli_flags(argv, ("--policy.type", "--policy.device", "--config_path"))
    assert parsed == {
        "--policy.type": "diffusion",
        "--policy.device": "cuda:0",
        "--config_path": "/tmp/cfg.json",
    }

    assert resolve_worker_device("cpu", allowed=("cpu", "cuda")) == ("cpu", "cpu")
    assert resolve_worker_device("cuda:1", allowed=("cpu", "cuda")) == ("cuda:1", "cuda")
    assert resolve_worker_device("xpu:0", allowed=("cpu", "xpu")) == ("xpu:0", "xpu")
    assert resolve_worker_device("auto", allowed=("cpu",)) == ("cpu", "cpu")
    assert resolve_worker_device(None, allowed=("cpu",)) == ("cpu", "cpu")

    with pytest.raises(ValueError, match="Unsupported device"):
        resolve_worker_device("tpu", allowed=("cpu", "cuda"))


def test_dataclass_cli_config_mixin() -> None:
    @dataclass(frozen=True)
    class SampleConfig(DataclassCliConfig):
        _cli_excluded_fields: ClassVar[frozenset[str]] = frozenset({"internal_note"})
        _schema_title: ClassVar[str | None] = "Sample training"

        dataset_path: str
        output_dir: Path
        max_steps: int = 100
        learning_rate: float = 1e-4
        use_wandb: bool = False
        tune_head: bool = True
        resume_from: str | None = None
        internal_note: str | None = None
        extra_args: tuple[str, ...] = field(default_factory=tuple)

    cfg = SampleConfig.from_settings(
        {"max_steps": 25, "use_wandb": True, "extra_args": ["--seed", "7"], "internal_note": "skip-me"},
        overrides={"dataset_path": "/data", "output_dir": Path("/out")},
        label="Sample settings",
    )
    assert cfg.extra_args == ("--seed", "7")
    assert cfg.to_argv() == [
        "--dataset-path",
        "/data",
        "--output-dir",
        "/out",
        "--max-steps",
        "25",
        "--learning-rate",
        "0.0001",
        "--use-wandb",
        "--tune-head",
        "--seed",
        "7",
    ]

    with pytest.raises(ValueError, match="Unknown Sample settings: bogus"):
        SampleConfig.from_settings({"bogus": 1}, label="Sample settings")

    schema = SampleConfig.json_schema()
    assert schema["title"] == "Sample training"
    assert schema["required"] == ["dataset_path", "output_dir"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["max_steps"] == {"type": "integer", "default": 100}
    assert schema["properties"]["output_dir"] == {"type": "string"}
    assert schema["properties"]["resume_from"] == {"type": ["string", "null"], "default": None}
    assert schema["properties"]["extra_args"] == {"type": "array", "items": {"type": "string"}}
