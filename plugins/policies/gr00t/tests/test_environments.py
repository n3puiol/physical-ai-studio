# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for isolate-only GR00T environment declarations and matching."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess  # ruff: ignore[suspicious-subprocess-import]  # Runs a fixed local import-isolation probe.
import sys
from pathlib import Path

import pytest
from physicalai.isolate import Environment, GitProject, SyncProfile

from physicalai_gr00t_policy_plugin import environments
from physicalai_gr00t_policy_plugin.engine import (
    NATIVE as ENGINE_NATIVE,
)
from physicalai_gr00t_policy_plugin.engine import (
    OPENVINO as ENGINE_OPENVINO,
)
from physicalai_gr00t_policy_plugin.engine import (
    OPENVINO_ENABLEMENT,
    Gr00tEngine,
)

_SHA1 = re.compile(r"[0-9a-f]{40}")


def test_environment_declarations_are_isolate_environments() -> None:
    series = environments.ROBOTICS_AI_SUITE_OPENVINO
    assert series.revision == "2960959ae6cc6d45150316ed6612f686c2d915b7"
    assert series.tree == "d657bcb89b8937495b8c849d7cfb8c9f3d1e5601"
    assert [patch.name for patch in series.files] == sorted(patch.name for patch in series.files)
    assert len(series.files) == 8
    assert series.url(series.files[0]) == (
        "https://raw.githubusercontent.com/open-edge-platform/robotics-ai-suite/"
        "2960959ae6cc6d45150316ed6612f686c2d915b7/src/pipelines/gr00t-n1d7-ov/patches/"
        "0001-Add-OpenVINO-model-convert-inference-code.patch"
    )

    native, openvino = environments.NATIVE, environments.OPENVINO
    assert isinstance(native, Environment)
    assert isinstance(openvino, Environment)
    assert isinstance(native.source, GitProject)
    assert isinstance(openvino.source, GitProject)
    assert native.source.revision == openvino.source.revision == "3df8b3825d67f755e69141446f4315f281b9b7e6"
    assert native.source.layers == ()
    assert openvino.source.layers == (series,)
    assert (native.name, native.owner, native.package, native.distribution) == (
        "default",
        "gr00t",
        "gr00t",
        environments.DISTRIBUTION,
    )
    assert (native.profile, native.accelerators, native.key() == openvino.key()) == (
        SyncProfile(python="3.10"),
        ("cuda",),
        False,
    )
    assert (openvino.name, openvino.owner, openvino.package, openvino.distribution) == (
        "robotics-ai-suite-openvino",
        "gr00t",
        "gr00t",
        environments.DISTRIBUTION,
    )
    assert (openvino.profile, openvino.accelerators) == (SyncProfile(python="3.12"), ("cpu",))
    assert {"native": native, "openvino": openvino} == environments.PACKAGE_ENVIRONMENTS
    assert _SHA1.fullmatch(native.source.revision)


def test_engine_reuses_runtime_isolate_environments_directly() -> None:
    assert ENGINE_NATIVE is environments.NATIVE
    assert ENGINE_OPENVINO is environments.OPENVINO
    assert Gr00tEngine.environments() == (environments.NATIVE, environments.OPENVINO)
    assert Gr00tEngine.environment("robotics-ai-suite-openvino") is environments.OPENVINO
    assert OPENVINO_ENABLEMENT.env is environments.OPENVINO


def test_provenance_records_isolate_environment_key_and_source_pins() -> None:
    record = environments.provenance(environments.OPENVINO)
    assert record["name"] == "robotics-ai-suite-openvino"
    assert record["key"] == environments.OPENVINO.key()
    assert record["framework"] == "gr00t"
    assert record["source"]["patches"][0]["kind"] == "published"
    assert record["source"]["patches"][0]["tree"] == "d657bcb89b8937495b8c849d7cfb8c9f3d1e5601"


@pytest.mark.parametrize(
    ("env", "legacy_accel"),
    [(environments.NATIVE, "cu128"), (environments.OPENVINO, "cpu")],
    ids=["default", "openvino"],
)
def test_match_package_environment_accepts_canonical_and_legacy_keys(
    env: Environment,
    legacy_accel: str,
) -> None:
    canonical = environments.match_package_environment(environments.provenance(env))
    assert canonical == env.for_accelerator()
    assert canonical.profiles is None

    # Pre-port GR00T packages stored WorkerEnv v2 hashes.
    legacy_identity = {
        "format": 2,
        "framework": "gr00t",
        "name": env.name,
        "python": env.profile.python,
        "extras": {legacy_accel: []},
        "source": env.source.identity(),
    }
    legacy_key = hashlib.sha256(
        json.dumps(legacy_identity, sort_keys=True, separators=(",", ":")).encode("utf-8"),
    ).hexdigest()
    assert legacy_key != env.key()
    matched = environments.match_package_environment({"name": env.name, "key": legacy_key})
    assert matched == env.for_accelerator()


@pytest.mark.parametrize(
    "bad_record",
    [
        {"name": "default", "key": "0" * 64},
        {"name": "unknown", "key": environments.NATIVE.key()},
        {"name": "default"},
        {},
    ],
)
def test_match_package_environment_rejects_mismatched_or_malformed_records(bad_record: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="different environment"):
        environments.match_package_environment(bad_record)


def test_resolve_project_handles_managed_and_user_interpreters(monkeypatch: pytest.MonkeyPatch) -> None:
    assert environments.resolve_project(None) is None

    monkeypatch.setenv("PHYSICALAI_WORKER_PROJECT", "/opt/gr00t")
    assert environments.resolve_project("/opt/py") == Path("/opt/gr00t")
    assert environments.resolve_project("/opt/py", "/explicit/gr00t") == Path("/explicit/gr00t")

    monkeypatch.delenv("PHYSICALAI_WORKER_PROJECT")
    with pytest.raises(ValueError, match="Isaac-GR00T checkout"):
        environments.resolve_project("/opt/py")


def test_runtime_environment_modules_import_without_physicalai_engine() -> None:
    package_source = Path(__file__).parents[1] / "src"
    code = f"""
import builtins
import sys

sys.path.insert(0, {str(package_source)!r})
original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name == "physicalai.engine" or name.startswith("physicalai.engine."):
        raise AssertionError("Runtime plugin imported physicalai.engine")
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
import physicalai_gr00t_policy_plugin.environments
import physicalai_gr00t_policy_plugin.package
import physicalai_gr00t_policy_plugin.postprocessors
import physicalai_gr00t_policy_plugin.runtime
assert not any(name == "physicalai.engine" or name.startswith("physicalai.engine.") for name in sys.modules)
"""
    result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]  # Runs a fixed local import probe.
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        shell=False,
        text=True,
    )

    assert result.returncode == 0, result.stderr
