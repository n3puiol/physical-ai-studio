# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Training-config checks the engine runs on the host before a worker environment starts."""

import json
from collections.abc import Callable
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from physicalai_starvla_policy_plugin import engine, models
from physicalai_starvla_policy_plugin import envs as environments
from physicalai_starvla_policy_plugin.engine.config import check_config
from physicalai_starvla_policy_plugin.engine.packaging import backbone_from_config
from physicalai_starvla_policy_plugin.runtime.descriptor import framework_from_config


def _folder(path: Path, config: dict, name: str = "config.json") -> Path:
    path.mkdir(parents=True)
    (path / name).write_text(json.dumps(config))
    return path


def _check(tmp_path: Path, config: dict, overrides: tuple[str, ...] = (), *, all_devices: bool = False) -> None:
    """Check a config in the environment the engine would choose for it."""
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(config))
    spec = environments.for_policy(framework_from_config(path, overrides), backbone_from_config(path, overrides))
    check_config(path, overrides, spec, all_devices=all_devices)


@pytest.fixture
def config(tmp_path: Path) -> dict:
    backbone = _folder(tmp_path / "Qwen3-VL-4B-Instruct", {"model_type": "qwen3_vl"})
    return {
        "framework": {"name": "QwenGR00T", "qwenvl": {"base_vlm": str(backbone)}},
        "run_id": "run",
        "run_root_dir": "runs",
    }


def _resolved(tmp_path: Path, config: dict, overrides: tuple[str, ...] = ()) -> dict[str, object]:
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(config))
    spec = environments.for_policy(framework_from_config(path, overrides), backbone_from_config(path, overrides))
    pinned = check_config(path, overrides, spec)
    return {key: yaml.safe_load(value) for key, _, value in (token.partition("=") for token in pinned)}


def test_a_valid_config_passes_with_its_paths_pinned(
    tmp_path: Path,
    config: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    config["framework"]["qwenvl"]["base_vlm"] = "Qwen3-VL-4B-Instruct"  # Relative to the working directory.

    assert _resolved(tmp_path, config) == {
        "framework.qwenvl.base_vlm": str(tmp_path.resolve() / "Qwen3-VL-4B-Instruct"),
        "run_root_dir": str(tmp_path.resolve() / "runs"),
        "config_yaml": str((tmp_path / "train.yaml").resolve()),
        "trainer.save_format": "safetensors",
    }
    del config["run_root_dir"]
    with pytest.raises(ValueError, match="Set run_root_dir"):
        _check(tmp_path, config)
    config["run_root_dir"] = "runs"
    del config["run_id"]
    _check(tmp_path, config, ("--run_id=studio",))
    with pytest.raises(ValueError, match="run_id must use"):
        _check(tmp_path, config)
    with pytest.raises(ValueError, match="run_id must use"):
        _check(tmp_path, config, ("run_id=../escape",))


def test_a_config_without_a_framework_is_refused(tmp_path: Path, config: dict) -> None:
    del config["framework"]["name"]
    with pytest.raises(ValueError, match="set it to the StarVLA framework"):
        _check(tmp_path, config)


@pytest.mark.parametrize(
    ("folder", "model_type", "message"),
    [
        ("missing", None, "local materialized backbone"),
        ("Qwen3-VL-30B-A3B-Instruct", "qwen3_vl_moe", "Qwen3-VL MoE backbones are not supported"),
        ("some-vlm", "qwen3_vl", "Use a local Qwen3-VL backbone with Qwen3-VL in its directory name"),
        ("Qwen3.5-0.8B", "qwen3_vl", r"Use a local Qwen3\.5 backbone with Qwen3\.5 in its directory name"),
    ],
)
def test_the_backbone_must_be_the_one_starvla_loads(
    tmp_path: Path,
    config: dict,
    folder: str,
    model_type: str | None,
    message: str,
) -> None:
    path = tmp_path / folder
    if model_type is not None:
        _folder(path, {"model_type": model_type})
    config["framework"]["qwenvl"]["base_vlm"] = str(path)
    with pytest.raises(ValueError, match=message):
        _check(tmp_path, config)


def test_a_qwen35_backbone_passes_in_its_environment(tmp_path: Path, config: dict) -> None:
    qwen35 = _folder(tmp_path / "Qwen3.5-0.8B", {"model_type": "qwen3_5"})
    _check(tmp_path, config, (f"framework.qwenvl.base_vlm={qwen35}",))


def test_qwenfast_needs_an_action_backbone_and_its_fast_tokenizer(tmp_path: Path, config: dict) -> None:
    fast = tmp_path / "fast"
    config["framework"] |= {"name": "QwenFast", "action_model": {"fast_tokenizer_path": str(fast)}}
    with pytest.raises(ValueError, match="-Action"):
        _check(tmp_path, config)
    action = _folder(tmp_path / "Qwen3-VL-4B-Instruct-Action", {"model_type": "qwen3_vl"})
    config["framework"]["qwenvl"]["base_vlm"] = str(action)
    with pytest.raises(ValueError, match="absolute FAST tokenizer folder"):
        _check(tmp_path, config)
    fast.mkdir()
    for name in models.FAST_TOKENIZER_FILES:
        (fast / name).write_text("{}")
    assert _resolved(tmp_path, config)["framework.action_model.fast_tokenizer_path"] == str(fast)
    with pytest.raises(ValueError, match="absolute FAST tokenizer folder"):
        _check(tmp_path, config, ("framework.action_model.fast_tokenizer_path=fast",))


def _wan(root: Path, name: str, z_dim: int) -> Path:
    folder = _folder(root / name, {"_class_name": "WanPipeline"}, "model_index.json")
    _folder(folder / "vae", {"z_dim": z_dim})
    return folder


def test_world_model_frameworks_need_the_world_model_starvla_loads(tmp_path: Path) -> None:
    config = {"framework": {"name": "CosmoPredict2GR00T", "world_model": {}}, "run_id": "run", "run_root_dir": "runs"}
    with pytest.raises(ValueError, match=r"reads its backbone from framework\.world_model\.base_wm"):
        _check(tmp_path, config)
    pipeline = {"_class_name": "Cosmos2VideoToWorldPipeline"}
    config["framework"]["world_model"]["base_wm"] = str(_folder(tmp_path / "world-model", pipeline, "model_index.json"))
    with pytest.raises(ValueError, match="StarVLA picks the world model by its path"):
        _check(tmp_path, config)
    wrong = _folder(tmp_path / "a" / "Cosmos-Predict2-2B", {"_class_name": "WanPipeline"}, "model_index.json")
    config["framework"]["world_model"]["base_wm"] = str(wrong)
    with pytest.raises(ValueError, match="materialized Cosmos-Predict2 diffusers folder"):
        _check(tmp_path, config)
    cosmos = _folder(tmp_path / "Cosmos-Predict2-2B-Video2World", pipeline, "model_index.json")
    config["framework"]["world_model"]["base_wm"] = str(cosmos)
    _check(tmp_path, config)

    wan = {"framework": {"name": "WanGR00T", "world_model": {}}, "run_id": "run", "run_root_dir": "runs"}
    wan["framework"]["world_model"]["base_wm"] = str(_wan(tmp_path, "Wan2.1-T2V-1.3B-Diffusers", 16))
    with pytest.raises(ValueError, match=r"Wan2\.1's 8x VAE gives 1,560 DiT tokens"):
        _check(tmp_path, wan)
    wan["framework"]["world_model"]["base_wm"] = str(_wan(tmp_path, "Wan2.2-TI2V-5B-Diffusers", 48))
    _check(tmp_path, wan)


@pytest.fixture
def cotraining(tmp_path: Path, config: dict) -> dict:
    annotations = tmp_path / "vqa.json"
    annotations.write_text("[]")
    (tmp_path / "images").mkdir()
    config["datasets"] = {
        "vlm_data": {
            "dataset_use": "libero_vqa%50",
            "sources": {"libero_vqa": {"annotation_path": str(annotations), "data_path": str(tmp_path / "images")}},
            "num_workers": 0,
        },
    }
    config["trainer"] = {"loss_scale": {"vlm": 0.1}, "freeze_modules": "qwen_vl_interface.model.model.visual"}
    return config


def test_a_cotraining_config_passes_on_one_gpu(tmp_path: Path, cotraining: dict) -> None:
    _check(tmp_path, cotraining)
    with pytest.raises(ValueError, match="Co-training runs on one GPU"):
        _check(tmp_path, cotraining, all_devices=True)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda cfg: cfg["datasets"]["vlm_data"].update(dataset_use="unknown_vqa"), "dataset_use name"),
        (lambda cfg: cfg["datasets"]["vlm_data"]["sources"]["libero_vqa"].update(data_path="images"), "absolute"),
        (lambda cfg: cfg["datasets"]["vlm_data"].update(model_type="qwen2.5vl"), "model_type=qwen3vl"),
        (lambda cfg: cfg["trainer"].update(freeze_modules="qwen_vl_interface"), "leave part of qwen_vl_interface"),
        (lambda cfg: cfg["trainer"].pop("loss_scale"), "loss_scale.vlm"),
        (lambda cfg: cfg["datasets"]["vlm_data"].update(num_workers=-1), "num_workers"),
    ],
)
def test_cotraining_data_is_checked(
    tmp_path: Path,
    cotraining: dict,
    change: Callable[[dict], object],
    message: str,
) -> None:
    change(cotraining)
    with pytest.raises(ValueError, match=message):
        _check(tmp_path, cotraining)


def test_only_qwen3_vl_backbones_cotrain(tmp_path: Path, cotraining: dict) -> None:
    qwen35 = _folder(tmp_path / "Qwen3.5-0.8B", {"model_type": "qwen3_5"})
    with pytest.raises(ValueError, match="supports Qwen3-VL backbones"):
        _check(tmp_path, cotraining, (f"framework.qwenvl.base_vlm={qwen35}",))
    cosmos = _folder(
        tmp_path / "Cosmos-Predict2-2B-Video2World",
        {"_class_name": "Cosmos2VideoToWorldPipeline"},
        "model_index.json",
    )
    cotraining["framework"] = {"name": "CosmoPredict2GR00T", "world_model": {"base_wm": str(cosmos)}}
    with pytest.raises(ValueError, match="supports Qwen3-VL backbones"):
        _check(tmp_path, cotraining)


def test_the_engine_checks_the_config_before_starting_a_worker(
    tmp_path: Path,
    config: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config["framework"]["qwenvl"]["base_vlm"] = str(tmp_path / "missing")
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(config))
    runner, cli_runner = Mock(), Mock(return_value=0)
    monkeypatch.setattr(engine, "run_worker", runner)
    monkeypatch.setattr(engine, "run_cli", cli_runner)

    with pytest.raises(ValueError, match="local materialized backbone"):
        engine.StarVLAEngine.run({"config_yaml": str(path)}, dataset=tmp_path, output_dir=tmp_path / "o", device="cuda")
    with pytest.raises(ValueError, match="local materialized backbone"):
        engine.StarVLAEngine.cli(["--config_yaml", str(path)])
    runner.assert_not_called()
    cli_runner.assert_not_called()
    # Without a readable config (--help), the worker answers on its own.
    assert engine.StarVLAEngine.cli(["--help"]) == 0
    # A valid config trains with the paths the check pinned, after the caller's overrides.
    backbone = _folder(tmp_path / "Qwen3-VL-2B-Instruct", {"model_type": "qwen3_vl"})
    override = f"framework.qwenvl.base_vlm={backbone}"
    engine.StarVLAEngine.run(
        {"config_yaml": str(path), "overrides": [override]},
        dataset=tmp_path,
        output_dir=tmp_path / "studio",
        device="cuda",
    )
    argv = runner.call_args.kwargs["kwargs"]["argv"]
    assert argv.index(override) < argv.index(f"framework.qwenvl.base_vlm={json.dumps(str(backbone.resolve()))}")
    assert "trainer.save_format=safetensors" in argv
