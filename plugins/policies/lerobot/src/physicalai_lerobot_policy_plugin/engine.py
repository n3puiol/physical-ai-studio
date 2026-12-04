# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Native LeRobot engine, isolated from the Studio host environment."""

from __future__ import annotations

import json
import logging
import re
import tempfile
from collections.abc import Mapping, Sequence
from importlib import import_module, metadata, resources  # nosemgrep  # Python 3.10+ only.
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar

from packaging.version import Version
from physicalai.engine import (
    BundledProject,
    Environment,
    Run,
    SyncProfile,
    TrainHooks,
    TrainingEngine,
    locked_version,
    resolve_accelerator,
    run_cli,
    run_worker,
    supported_versions,
)

from ._schema import dataclass_json_schema
from .policy_support import SUPPORTED_POLICY_TYPES, require_supported_policy

if TYPE_CHECKING:
    from lerobot.configs.train import TrainPipelineConfig

_POLICY_NAME_RE = re.compile(r"[a-zA-Z0-9_-]{1,64}")
_SETTING_NAME_RE = re.compile(r"[a-zA-Z0-9_-]+(?:\.[a-zA-Z0-9_-]+)*")
_MAX_SETTING_DEPTH = 10
_PLUGIN_DISTRIBUTION = "physicalai-lerobot-policy-plugin"
_PLUGIN_ROOT = resources.files(__package__)
_HUB_REPO_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
# LeRobot trains `reward_model` instead of `policy` when one is set; the worker also checks this.
_REWARD_MODEL_UNSUPPORTED = "LeRobot reward-model training is not supported; set only `policy` options."

logger = logging.getLogger(__name__)


_ACCELERATOR_EXTRAS = {"cpu": "cpu", "cuda": "cu132", "xpu": "xpu"}
_WORKER = _PLUGIN_ROOT / "_worker.py"


def _lerobot_env(name: str = "default") -> Environment:
    """Declare a LeRobot isolated environment from the bundled, locked ``env/`` project.

    ``default`` installs the project as is; a policy family also installs its own extra, so
    each family gets its own environment while all of them share one lock.

    Returns:
        The environment declaration.
    """
    family = () if name == "default" else (name,)
    return Environment(
        source=BundledProject(_PLUGIN_ROOT / "env"),
        profiles={
            accelerator: SyncProfile(extras=(extra, *family)) for accelerator, extra in _ACCELERATOR_EXTRAS.items()
        },
        name=name,
        owner="lerobot",
        package="lerobot",
        version_spec=">=0.7,<0.8",
        distribution=_PLUGIN_DISTRIBUTION,
    )


_SMOLVLA_ENV = _lerobot_env("smolvla")
_PI_ENV = _lerobot_env("pi")
_MOLMOACT2_ENV = _lerobot_env("molmoact2")


class LeRobotEngine(TrainingEngine):
    """Run LeRobot's own trainer in its version-locked worker environment.

    Policy families with their own dependencies (``smolvla``, the ``pi`` family and
    ``molmoact2``) train in their own environment, built from ``env/`` with that family's
    extra; every other policy uses ``env/`` without one.
    """

    framework: ClassVar[str] = "lerobot"
    env: ClassVar[Environment] = _lerobot_env()
    policy_envs: ClassVar[Mapping[str, Environment]] = MappingProxyType(
        {
            "smolvla": _SMOLVLA_ENV,
            "pi0": _PI_ENV,
            "pi05": _PI_ENV,
            "pi0_fast": _PI_ENV,
            "molmoact2": _MOLMOACT2_ENV,
        },
    )
    stock_export_formats: ClassVar[tuple[str, ...]] = ("native",)
    native_cli: ClassVar[str | None] = "lerobot-train"

    def __init__(self, *, interpreter: str | Path | None = None) -> None:
        """Create a LeRobot engine with a managed or explicitly supplied interpreter."""
        self._interpreter = Path(interpreter).expanduser() if interpreter is not None else None

    def train(self, config: TrainPipelineConfig, hooks: TrainHooks | None = None) -> Run:
        """Serialize a LeRobot config and execute LeRobot's native training CLI.

        The host and worker must use the same LeRobot version when exchanging a
        native config object. Call :meth:`cli` with native flags or a config file
        when that version cannot be matched.

        Returns:
            Native run output and checkpoint paths.

        Raises:
            FileNotFoundError: If config serialization does not write ``train_config.json``.
            TypeError: If *config* is not a native serializable LeRobot config.
            ValueError: If *config* trains a reward model or an unsupported policy, or the native
                device is unsupported by the worker environment.
        """
        save_pretrained = getattr(config, "save_pretrained", None)
        if not callable(save_pretrained):
            msg = "LeRobotEngine.train() requires a native TrainPipelineConfig with save_pretrained()."
            raise TypeError(msg)
        if getattr(config, "reward_model", None) is not None:
            raise ValueError(_REWARD_MODEL_UNSUPPORTED)

        policy = getattr(config, "policy", None)
        policy_type = require_supported_policy(getattr(policy, "type", None))
        env = self.environment_for_policy(policy_type)
        expected_version = _host_lerobot_version(env)
        configured_device = getattr(policy, "device", None)
        device, worker_accelerator = _resolve_worker_device(configured_device, allowed=env.accelerators)
        with tempfile.TemporaryDirectory(prefix="physicalai-lerobot-config-") as temporary:
            config_dir = Path(temporary)
            save_pretrained(config_dir)
            config_path = config_dir / "train_config.json"
            if not config_path.is_file():
                msg = "LeRobot TrainPipelineConfig.save_pretrained() did not write train_config.json."
                raise FileNotFoundError(msg)
            return run_worker(
                env,
                _WORKER,
                kwargs={"argv": [f"--config_path={config_path}"]},
                device=device,
                hooks=hooks,
                accelerator=worker_accelerator,
                interpreter=self._interpreter,
                expected_version=expected_version,
            )

    @classmethod
    def cli(
        cls,
        argv: Sequence[str],
        *,
        interpreter: str | Path | None = None,
    ) -> int:
        """Run ``lerobot-train`` with inherited standard streams and its exact exit code.

        In a managed environment the command runs through the plugin's worker script, which
        rejects an unsupported policy or reward model once LeRobot has resolved its command
        line and config file. A user-managed *interpreter* runs ``lerobot-train`` as given.

        Returns:
            The native command's exit status.

        Raises:
            ValueError: If the command line sets a reward model or an unsupported policy, or the
                native device has no matching worker extra.
        """
        if interpreter is not None:
            # A user-managed environment: run its LeRobot as given, without choosing a managed
            # environment (no Hub lookups) or checking the device against managed profiles.
            return super().cli(argv, interpreter=interpreter)
        if any(argument.startswith("--reward_model.") for argument in argv):
            raise ValueError(_REWARD_MODEL_UNSUPPORTED)
        options = _cli_options(argv)
        policy_type = _resolve_policy_type(
            policy_path=options.get("--policy.path"),
            policy_type=options.get("--policy.type"),
            config_path=options.get("--config_path"),
        )
        if policy_type is not None or not _asks_for_help(argv):
            require_supported_policy(policy_type)
        env = cls.environment_for_policy(policy_type)
        _, accelerator = _resolve_worker_device(_device_from_cli(options), allowed=env.accelerators)
        # The host only reads the command line to choose an environment. The worker script checks
        # what LeRobot resolves (a config file's `policy.path`, repeated flags, a Hub revision)
        # before training.
        return run_cli(env, argv, entrypoint=_WORKER, accelerator=accelerator)

    @classmethod
    def run(
        cls,
        settings: Mapping[str, Any],
        *,
        dataset: Path,
        output_dir: Path,
        device: str,
        hooks: TrainHooks | None = None,
        interpreter: str | Path | None = None,
    ) -> Run:
        """Run headless training with Studio-owned dataset/output/device overrides.

        Returns:
            Native run output and checkpoint paths.

        Raises:
            RuntimeError: If the engine does not declare a worker environment.
            ValueError: If the settings set a reward model or an unsupported policy, or the
                selected native device is unsupported.
        """
        if cls.env is None:
            msg = "LeRobotEngine requires a worker environment."
            raise RuntimeError(msg)
        # Flatten first so nested ({"policy": {"type": ...}}) and dotted ({"policy.type": ...})
        # settings select the same environment and device.
        flattened: dict[str, object] = {}
        _flatten_settings(settings, "", flattened)
        if any(
            value is not None and (name == "reward_model" or name.startswith("reward_model."))
            for name, value in flattened.items()
        ):
            raise ValueError(_REWARD_MODEL_UNSUPPORTED)
        policy_type = _resolve_policy_type(
            policy_path=flattened.get("policy.path"),
            policy_type=flattened.get("policy.type"),
            config_path=flattened.get("config_path"),
        )
        env = cls.environment_for_policy(require_supported_policy(policy_type))
        settings_device = _settings_device(flattened)
        requested_device = (
            settings_device if device.strip().lower() == "auto" and settings_device is not None else device
        )
        resolved_device, accelerator = _resolve_worker_device(requested_device, allowed=env.accelerators)
        flattened.update(
            {
                "dataset.repo_id": "local",
                "dataset.root": str(dataset),
                "output_dir": str(output_dir),
                "policy.device": resolved_device,
            },
        )
        flags = [f"--{name}={_native_value(value)}" for name, value in flattened.items()]
        return run_worker(
            env,
            _WORKER,
            kwargs={"argv": flags},
            device=resolved_device,
            hooks=hooks,
            accelerator=accelerator,
            interpreter=interpreter,
        )

    @classmethod
    def export(
        cls,
        source: Run | str | Path,
        output_path: str | Path,
        backend: str | None = "native",
    ) -> Path:
        """Package a native LeRobot checkpoint for Runtime's adapter.

        Returns:
            The Runtime package directory.

        Raises:
            ValueError: If *backend* is not the native package format.
        """
        if backend not in {None, "native"}:
            msg = f"{cls.framework} supports only the native export format, got {backend!r}."
            raise ValueError(msg)
        from .package import package_lerobot_checkpoint  # ruff: ignore[import-outside-top-level]

        return package_lerobot_checkpoint(source, Path(output_path))

    @classmethod
    def policies(cls) -> list[str]:
        """List the LeRobot policy types this plugin supports.

        Returns:
            Supported policy identifiers that LeRobot's installed config registry provides.
        """
        import_module("lerobot.policies")
        from lerobot.configs.policies import PreTrainedConfig  # ruff: ignore[import-outside-top-level]

        choices = PreTrainedConfig.get_known_choices()
        names = choices.keys() if isinstance(choices, Mapping) else choices
        return sorted(policy for policy in names if isinstance(policy, str) and policy in SUPPORTED_POLICY_TYPES)

    @classmethod
    def config_schema(cls, policy: str) -> dict[str, Any]:
        """Return LeRobot's native training schema specialized for one policy.

        Raises:
            ValueError: If *policy* is invalid or not enabled by this plugin.
        """
        if not isinstance(policy, str) or _POLICY_NAME_RE.fullmatch(policy) is None:
            msg = f"Invalid LeRobot policy name {policy!r}."
            raise ValueError(msg)
        if policy not in cls.policies():
            msg = f"LeRobot policy {policy!r} is not enabled by this plugin."
            raise ValueError(msg)

        from lerobot.configs.policies import PreTrainedConfig  # ruff: ignore[import-outside-top-level]
        from lerobot.configs.train import TrainPipelineConfig  # ruff: ignore[import-outside-top-level]

        policy_config = PreTrainedConfig.get_choice_class(policy)
        schema = dataclass_json_schema(TrainPipelineConfig)
        schema["properties"]["policy"] = dataclass_json_schema(policy_config)
        return schema


def settings_to_flags(settings: Mapping[str, Any]) -> list[str]:
    """Convert nested native settings to LeRobot dotted CLI flags.

    Returns:
        One native ``--field=value`` token per setting.
    """
    flattened: dict[str, object] = {}
    _flatten_settings(settings, "", flattened)
    return [f"--{name}={_native_value(value)}" for name, value in flattened.items()]


def _flatten_settings(
    settings: Mapping[str, Any],
    prefix: str,
    output: dict[str, object],
    *,
    depth: int = 0,
) -> None:
    if depth > _MAX_SETTING_DEPTH:
        msg = f"LeRobot settings exceed the maximum nesting depth of {_MAX_SETTING_DEPTH}."
        raise ValueError(msg)
    for raw_name, value in settings.items():
        if not isinstance(raw_name, str) or _SETTING_NAME_RE.fullmatch(raw_name) is None:
            msg = f"Invalid LeRobot setting name {raw_name!r}."
            raise ValueError(msg)
        name = f"{prefix}.{raw_name}" if prefix else raw_name
        if isinstance(value, Mapping):
            _flatten_settings(value, name, output, depth=depth + 1)
        else:
            output[name] = value


def _native_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, separators=(",", ":"), ensure_ascii=False)
    return str(value)


def _resolve_worker_device(device: object, *, allowed: tuple[str, ...]) -> tuple[str, str]:
    if not isinstance(device, str) or not device.strip() or device.strip().lower() == "auto":
        accelerator = resolve_accelerator("auto", allowed=allowed)
        return accelerator, accelerator

    accelerator = _accelerator_for_device(device)
    selected = resolve_accelerator(accelerator, allowed=allowed)
    return device, selected


def _accelerator_for_device(device: str) -> str:
    normalized = device.strip().lower()
    if normalized == "cpu":
        return "cpu"
    if normalized == "xpu" or normalized.startswith("xpu:"):
        return "xpu"
    if normalized == "cuda" or normalized.startswith("cuda:"):
        return "cuda"
    msg = f"Unsupported LeRobot device {device!r}; choose cpu, cuda, xpu, or auto."
    raise ValueError(msg)


def _settings_device(flattened: Mapping[str, object]) -> str | None:
    device = flattened.get("policy.device")
    return device if isinstance(device, str) and device.strip() else None


_CLI_OPTIONS = ("--policy.device", "--policy.type", "--policy.path", "--config_path")


def _cli_options(arguments: Sequence[str]) -> dict[str, str]:
    """Collect the native options the engine reads, in ``--name=value`` or ``--name value`` form.

    Returns:
        The last value given for each option in :data:`_CLI_OPTIONS`.
    """
    found: dict[str, str] = {}
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        for option in _CLI_OPTIONS:
            if argument.startswith(f"{option}="):
                found[option] = argument.partition("=")[2]
                break
            if argument == option and index + 1 < len(arguments):
                index += 1
                found[option] = arguments[index]
                break
        index += 1
    return found


def _asks_for_help(arguments: Sequence[str]) -> bool:
    return any(argument in {"-h", "--help"} for argument in arguments)


def _device_from_cli(options: Mapping[str, str]) -> str | None:
    configured_device = options.get("--policy.device")
    if configured_device is not None:
        return configured_device
    return _read_config_field(
        options.get("--policy.path"),
        "device",
        policy_config=True,
        fallback_top_level=True,
    ) or _read_config_field(
        options.get("--config_path"),
        "device",
        fallback_top_level=True,
    )


def _resolve_policy_type(
    *,
    policy_path: object,
    policy_type: object,
    config_path: object,
) -> str | None:
    """Resolve the native policy type with LeRobot's CLI precedence.

    Precedence follows LeRobot's ``TrainPipelineConfig._resolve_pretrained_from_cli()``:
    ``policy.path`` (local or on the Hugging Face Hub) overwrites ``self.policy`` from its
    ``config.json``, then ``policy.type``, then ``config_path``.

    Returns:
        The policy type, or ``None`` when the inputs do not determine it.
    """
    if isinstance(policy_path, str) and policy_path.strip():
        return _read_config_field(policy_path, "type", policy_config=True) or _hub_policy_type(policy_path)
    if isinstance(policy_type, str) and policy_type.strip():
        return policy_type.strip()
    if isinstance(config_path, str) and config_path.strip():
        return _read_config_field(config_path, "type")
    return None


def _read_config_field(
    config_path: str | None,
    field: str,
    *,
    policy_config: bool = False,
    fallback_top_level: bool = False,
) -> str | None:
    """Read a non-empty string field from a local policy ``config.json`` or a training config.

    Returns:
        The stripped field value, or ``None`` when *config_path* is not a readable local config
        or does not define *field*.
    """
    if config_path is None or not config_path.strip():
        return None
    path = Path(config_path).expanduser()
    if path.is_dir():
        names = ("config.json", "train_config.json") if policy_config else ("train_config.json", "config.json")
        candidates = tuple(path / name for name in names)
    elif path.is_file():
        candidates = (path,)
    else:
        return None
    for candidate in candidates:
        data = _load_native_config(candidate)
        if not isinstance(data, Mapping):
            continue
        policy = data.get("policy")
        if isinstance(policy, Mapping):
            value = policy.get(field)
            if isinstance(value, str) and value.strip():
                return value.strip()
            if not fallback_top_level:
                continue
        value = data.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _hub_policy_type(repo_id: str) -> str | None:
    """Read the policy type from a Hugging Face Hub checkpoint's ``config.json``.

    Returns:
        The policy type, or ``None`` when *repo_id* is not a Hub id or its config cannot be read.
        The engine then falls back to its default environment.
    """
    if _HUB_REPO_RE.fullmatch(repo_id) is None:
        return None
    try:
        from huggingface_hub import hf_hub_download  # ruff: ignore[import-outside-top-level]

        config_file = hf_hub_download(repo_id, "config.json")  # nosec B615  # Reads metadata only; the worker loads the model.
    except Exception as exc:  # ruff: ignore[blind-except]  # Any download failure only means the default environment.
        logger.warning(
            "Could not read the policy type of %s (%s); using the default LeRobot environment.",
            repo_id,
            exc,
        )
        return None
    return _read_config_field(config_file, "type", policy_config=True)


def _load_native_config(path: Path) -> object:
    try:
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None
    if path.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml  # ruff: ignore[import-outside-top-level]  # LeRobot accepts YAML native configs.
        except ImportError:
            return None
        try:
            return yaml.safe_load(content)
        except yaml.YAMLError:
            return None
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return None


def _host_lerobot_version(env: Environment) -> Version:
    if env.package is None:
        msg = f"Environment {env.name!r} has no package configured."
        raise RuntimeError(msg)
    try:
        host_version = Version(metadata.version(env.package))
    except (metadata.PackageNotFoundError, ValueError) as exc:
        msg = "LeRobot config objects require the host LeRobot package to be installed."
        raise RuntimeError(msg) from exc
    required_version = locked_version(env)
    supported = supported_versions(env)
    if supported is not None and host_version not in supported:
        msg = f"Host LeRobot version {host_version} is outside the plugin's supported range {supported}."
        raise RuntimeError(msg)
    if host_version != required_version:
        msg = (
            f"Host LeRobot version {host_version} does not match the worker lock's version "
            f"{required_version}; use native CLI arguments or install matching versions."
        )
        raise RuntimeError(msg)
    return host_version


__all__ = ["LeRobotEngine", "settings_to_flags"]
