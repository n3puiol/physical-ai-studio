# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for Ora environment declarations, matching, and import boundaries."""

from __future__ import annotations

import ast
import subprocess  # ruff: ignore[suspicious-subprocess-import]  # Runs a fixed local import-isolation probe.
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from physicalai_ora_policy_plugin import envs
from physicalai_ora_policy_plugin.engine import OPENVINO_ENABLEMENT, OraEngine
from physicalai_ora_policy_plugin.runtime.descriptor import FORMATS

if TYPE_CHECKING:
    from collections.abc import Callable

_PKG_ROOT = Path(__file__).parents[1] / "src" / "physicalai_ora_policy_plugin"


def _run_python(code: str) -> None:
    result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]  # Runs a fixed local import probe.
        [sys.executable, "-P", "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_each_format_has_its_own_environment() -> None:
    assert OraEngine.environments() == (envs.REFERENCE, envs.OPENVINO)
    assert envs.REFERENCE.key() != envs.OPENVINO.key()
    assert OPENVINO_ENABLEMENT.env is envs.OPENVINO


def test_openvino_patch_only_adds_a_locked_project() -> None:
    (_, rename), (_, project) = envs.OPENVINO_PROJECT.patches()
    assert "@@" not in rename.decode("utf-8")
    text = project.decode("utf-8")
    changed = [line for line in text.splitlines() if line.startswith("diff --git")]
    assert changed == ["diff --git a/pyproject.toml b/pyproject.toml", "diff --git a/uv.lock b/uv.lock"]
    assert text.count("new file mode 100644") == 2


@pytest.mark.parametrize("package_format", FORMATS)
def test_packages_match_only_the_environment_for_their_format(package_format: str) -> None:
    env = envs.FORMAT_ENVIRONMENTS[package_format]
    assert envs.match_package_environment(envs.provenance(env), package_format) == env.for_accelerator()
    for other in set(FORMATS) - {package_format}:
        with pytest.raises(ValueError, match="different environment"):
            envs.match_package_environment(envs.provenance(env), other)


def test_provenance_does_not_record_local_paths() -> None:
    record = envs.provenance(envs.OPENVINO)
    assert record["source"]["patches"][0]["tree"] == "21fc43d0007adc4579b689a44e3b770bca04055c"
    assert str(Path(__file__).anchor) not in record["source"]["patches"][0]["directory"][:1]


@pytest.mark.parametrize("record", [{"name": "default", "key": "0" * 64}, {"name": "default"}, {}])
def test_other_environments_are_refused(record: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="different environment"):
        envs.match_package_environment(record, "reference")


def test_host_and_worker_never_import_each_other() -> None:
    offenders: list[str] = []
    for path in sorted(_PKG_ROOT.rglob("*.py")):
        in_worker = "worker" in path.relative_to(_PKG_ROOT).parts
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
            modules: list[str] = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module or "", *(alias.name for alias in node.names)]
            for module in modules:
                parts = module.split(".")
                if (in_worker and parts[0].startswith("physicalai")) or (not in_worker and "worker" in parts):
                    offenders.append(f"{path.relative_to(_PKG_ROOT)}: {module}")
    assert not offenders


def test_installed_plugin_is_found_and_exports_without_heavy_imports(
    make_checkpoint: Callable[..., Path],
    tmp_path: Path,
) -> None:
    code = f"""
import sys
import physicalai_ora_policy_plugin.runtime.descriptor
from physicalai.engine import Engine
from physicalai.inference.adapters import adapter_registry

assert "ora" in adapter_registry.names()
Engine.get("ora").export({str(make_checkpoint())!r}, {str(tmp_path / "package")!r}, "reference")
heavy = ("torch", "transformers", "openvino", "lightning", "physicalai_ora_policy_plugin.worker")
assert not [m for m in sys.modules for name in heavy if m == name or m.startswith(name + ".")]
"""
    _run_python(code)


def test_registration_is_lazy_and_runtime_stays_light() -> None:
    code = f"""
import sys
sys.path.insert(0, {str(_PKG_ROOT.parent)!r})
from physicalai.inference.adapters.registry import RuntimeAdapterRegistry
import physicalai_ora_policy_plugin.runtime as ora_runtime

def loaded(*names):
    return [m for m in sys.modules for name in names if m == name or m.startswith(name + ".")]

registry = RuntimeAdapterRegistry()
ora_runtime.register(registry)
assert registry.extensions_of("ora") == (".ora",)
plugin = "physicalai_ora_policy_plugin"
assert not loaded(plugin + ".runtime.adapter", plugin + ".envs", "physicalai.isolate", "physicalai.engine", "torch")
import physicalai_ora_policy_plugin.runtime.descriptor
assert not loaded("physicalai.isolate")
import physicalai_ora_policy_plugin.runtime.adapter
assert not loaded("physicalai.engine", "torch", plugin + ".worker")
"""
    _run_python(code)
