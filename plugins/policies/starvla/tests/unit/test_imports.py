# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Prove Runtime-facing plugin imports never require Studio, model frameworks, or isolate for OpenVINO."""

import ast
import subprocess  # ruff: ignore[suspicious-subprocess-import]  # Fixed interpreter and test script.
import sys
from pathlib import Path

from physicalai_starvla_policy_plugin import environments


def test_no_host_module_imports_worker() -> None:
    """Host modules must never import from ``_worker``; shared code lives at the package top level."""
    package_root = Path(str(environments.PACKAGE))
    offenders: list[str] = []
    for path in sorted(package_root.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                offenders.extend(
                    f"{path.name}:{node.lineno}: import {alias.name}"
                    for alias in node.names
                    if "_worker" in alias.name.split(".")
                )
            elif isinstance(node, ast.ImportFrom):
                module_parts = (node.module or "").split(".")
                imported_names = [alias.name for alias in node.names]
                if "_worker" in module_parts or "_worker" in imported_names:
                    offenders.append(f"{path.name}:{node.lineno}: from {node.module} import {imported_names}")
    assert offenders == []


def test_runtime_imports_do_not_load_training_dependencies() -> None:
    code = """
import importlib.abc
import sys
class BlockTraining(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"torch", "transformers", "starVLA"} or fullname.startswith("physicalai.engine"):
            raise AssertionError("Runtime imported training dependency: " + fullname)
sys.meta_path.insert(0, BlockTraining())
from physicalai.inference import InferenceModel
from physicalai_starvla_policy_plugin import environments, inference, openvino_runtime, package, runtime
assert environments.QWENGR00T.provenance()["revision"]
assert runtime.StarVLARuntimeAdapter().output_names == ["action"]
assert openvino_runtime.StarVLAOpenVINOAdapter().default_device() == "CPU"
"""
    result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]  # No untrusted arguments.
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        shell=False,
    )
    assert result.returncode == 0, result.stderr


def test_openvino_runtime_imports_do_not_load_isolate_or_engine() -> None:
    code = """
import importlib.abc
import sys
class BlockIsolateAndEngine(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(("physicalai.isolate", "physicalai.engine")):
            raise AssertionError("OpenVINO runtime imported disallowed dependency: " + fullname)
sys.meta_path.insert(0, BlockIsolateAndEngine())
from physicalai_starvla_policy_plugin import openvino_package, openvino_runtime, package
assert openvino_runtime.StarVLAOpenVINOAdapter().default_device() == "CPU"
assert openvino_package.BACKEND == "starvla_openvino"
assert package.IoSpec(cameras={"video.main": "front"}, state={}, action={"action.arm": (0, 2)}).action_dim == 2
"""
    result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]  # No untrusted arguments.
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        shell=False,
    )
    assert result.returncode == 0, result.stderr


def test_loading_openvino_manifest_never_imports_isolate_engine_or_torch(tmp_path: Path) -> None:
    """Resolving a ``.starvla_ov`` manifest's adapter and callbacks never imports isolate, engine, or torch."""
    from physicalai.engine import write_manifest  # ruff: ignore[import-outside-top-level]

    from physicalai_starvla_policy_plugin import openvino_package  # ruff: ignore[import-outside-top-level]

    pkg = tmp_path / "ov_pkg"
    (pkg / openvino_package.OPENVINO_ARTIFACT).mkdir(parents=True)
    write_manifest(
        pkg,
        policy="QwenGR00T",
        backend=openvino_package.BACKEND,
        artifact=openvino_package.OPENVINO_ARTIFACT,
        created_by="physicalai-starvla-policy-plugin",
    )

    code = f"""
import importlib.abc
import sys
from pathlib import Path

class BlockDisallowed(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] == "torch" or fullname.startswith(("physicalai.isolate", "physicalai.engine")):
            raise AssertionError("OpenVINO manifest load imported disallowed dependency: " + fullname)

sys.meta_path.insert(0, BlockDisallowed())
from physicalai.inference.adapters import get_adapter
from physicalai.inference.manifest import Manifest

manifest = Manifest.load(Path({str(pkg / "manifest.json")!r}))
assert manifest.model.callbacks == []
(backend,) = manifest.model.artifacts
adapter = get_adapter(backend, device="CPU")
assert type(adapter).__name__ == "StarVLAOpenVINOAdapter"
"""
    result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]  # No untrusted arguments.
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        shell=False,
    )
    assert result.returncode == 0, result.stderr
