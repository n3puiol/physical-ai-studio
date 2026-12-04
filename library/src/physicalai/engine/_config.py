# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shared host-side config, CLI flag, and device resolution helpers for Studio engines."""

from __future__ import annotations

import dataclasses
import json
import re
import sys
import types
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self, Union, get_args, get_origin, get_type_hints

from physicalai.isolate import resolve_accelerator

if TYPE_CHECKING:
    from pydantic_core import core_schema

_SETTING_NAME_RE = re.compile(r"[a-zA-Z0-9_-]+(?:\.[a-zA-Z0-9_-]+)*")
_DEFAULT_MAX_DEPTH = 10
_JSON_TYPES: dict[type, str] = {str: "string", int: "integer", float: "number", bool: "boolean", Path: "string"}


def dataclass_json_schema(config_type: type) -> dict[str, Any]:
    """Return the JSON schema of a native config dataclass without importing ``torch``.

    When ``torch`` is already loaded in ``sys.modules``, ``torch.dtype`` fields
    are described as strings (for example ``bfloat16``). Arbitrary types are
    permitted only while the schema is generated and restored afterwards.

    Returns:
        The JSON schema dictionary for *config_type*.
    """
    from pydantic import ConfigDict, TypeAdapter  # ruff: ignore[import-outside-top-level]
    from pydantic.json_schema import GenerateJsonSchema, JsonSchemaValue  # ruff: ignore[import-outside-top-level]

    torch_mod = sys.modules.get("torch")
    torch_dtype = getattr(torch_mod, "dtype", None) if torch_mod is not None else None

    class _NativeConfigSchema(GenerateJsonSchema):
        def is_instance_schema(self, schema: core_schema.IsInstanceSchema) -> JsonSchemaValue:
            if torch_dtype is not None and schema.get("cls") is torch_dtype:
                return {"type": "string", "description": "Torch dtype name, for example `bfloat16`."}
            return super().is_instance_schema(schema)

    had_config = "__pydantic_config__" in vars(config_type)
    previous = vars(config_type).get("__pydantic_config__")
    config_type.__pydantic_config__ = ConfigDict(arbitrary_types_allowed=True)  # type: ignore[attr-defined]
    try:
        return TypeAdapter(config_type).json_schema(schema_generator=_NativeConfigSchema)
    finally:
        if had_config:
            config_type.__pydantic_config__ = previous  # type: ignore[attr-defined]
        else:
            del config_type.__pydantic_config__  # type: ignore[attr-defined]


def flatten_dotted_settings(
    settings: Mapping[str, Any],
    *,
    max_depth: int = _DEFAULT_MAX_DEPTH,
    label: str | None = None,
) -> dict[str, object]:
    """Flatten nested settings mappings into validated dotted keys.

    Returns:
        Flat mapping of ``section.field`` names to leaf values.
    """
    output: dict[str, object] = {}
    _flatten_recursive(settings, "", output, depth=0, max_depth=max_depth, label=label)
    return output


def _flatten_recursive(
    settings: Mapping[str, Any],
    prefix: str,
    output: dict[str, object],
    *,
    depth: int,
    max_depth: int,
    label: str | None,
) -> None:
    if depth > max_depth:
        subject = f"{label} settings" if label else "Settings"
        msg = f"{subject} exceed the maximum nesting depth of {max_depth}."
        raise ValueError(msg)
    for raw_name, value in settings.items():
        if not isinstance(raw_name, str) or _SETTING_NAME_RE.fullmatch(raw_name) is None:
            subject = f"{label} setting" if label else "setting"
            msg = f"Invalid {subject} name {raw_name!r}."
            raise ValueError(msg)
        name = f"{prefix}.{raw_name}" if prefix else raw_name
        if isinstance(value, Mapping):
            _flatten_recursive(value, name, output, depth=depth + 1, max_depth=max_depth, label=label)
        else:
            output[name] = value


def format_native_value(value: object) -> str:
    """Format a Python setting value as a native CLI value string.

    Returns:
        Formatted string representation (JSON booleans/null/containers, ``str`` otherwise).
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, separators=(",", ":"), ensure_ascii=False)
    return str(value)


def settings_to_flags(
    settings: Mapping[str, Any],
    *,
    style: Literal["dotted", "kebab"] = "dotted",
    max_depth: int = _DEFAULT_MAX_DEPTH,
    label: str | None = None,
) -> list[str]:
    """Convert settings into native CLI flags in ``dotted`` or ``kebab`` style.

    - ``dotted``: ``--section.field=value`` (draccus / LeRobot style).
    - ``kebab``: ``--field-name value`` with ``--flag`` / ``--no-flag`` booleans
      and ``None`` omitted (argparse / tyro style).

    Returns:
        Ordered list of CLI flag tokens.

    Raises:
        ValueError: If *style* is not ``"dotted"`` or ``"kebab"``.
    """
    flattened = flatten_dotted_settings(settings, max_depth=max_depth, label=label)
    if style == "dotted":
        return [f"--{name}={format_native_value(value)}" for name, value in flattened.items()]
    if style == "kebab":
        flags: list[str] = []
        for name, value in flattened.items():
            flag = "--" + name.replace("_", "-")
            if isinstance(value, bool):
                flags.append(flag if value else flag.replace("--", "--no-", 1))
            elif value is not None:
                flags.extend([flag, str(value)])
        return flags
    msg = f"Unsupported flag style {style!r}; choose 'dotted' or 'kebab'."
    raise ValueError(msg)


def parse_cli_flags(argv: Sequence[str], flags: Collection[str]) -> dict[str, str]:
    """Extract values for *flags* from *argv* in ``--flag=value`` or ``--flag value`` form.

    Returns:
        The last value seen for each flag present in *argv*.
    """
    flag_set = set(flags)
    found: dict[str, str] = {}
    index = 0
    while index < len(argv):
        argument = argv[index]
        if argument in flag_set and index + 1 < len(argv):
            index += 1
            found[argument] = argv[index]
        else:
            name, sep, value = argument.partition("=")
            if sep and name in flag_set:
                found[name] = value
        index += 1
    return found


def resolve_worker_device(
    device: object,
    *,
    allowed: tuple[str, ...],
    label: str | None = None,
) -> tuple[str, str]:
    """Resolve a requested device string into ``(worker_device, accelerator_profile)``.

    Returns:
        Pair of resolved device string for the framework and accelerator profile name.
    """
    if not isinstance(device, str) or not device.strip() or device.strip().lower() == "auto":
        accelerator = resolve_accelerator("auto", allowed=allowed)
        return accelerator, accelerator
    accelerator = _accelerator_for_device(device, label=label)
    selected = resolve_accelerator(accelerator, allowed=allowed)
    return device, selected


def _accelerator_for_device(device: str, *, label: str | None = None) -> str:
    normalized = device.strip().lower()
    if normalized == "cpu":
        return "cpu"
    if normalized == "xpu" or normalized.startswith("xpu:"):
        return "xpu"
    if normalized == "cuda" or normalized.startswith("cuda:"):
        return "cuda"
    subject = f"{label} device" if label else "device"
    msg = f"Unsupported {subject} {device!r}; choose cpu, cuda, xpu, or auto."
    raise ValueError(msg)


class DataclassCliConfig:
    """Mixin for typed dataclass configs that render CLI flags and JSON schemas.

    Subclasses may define:
    - ``_cli_excluded_fields``: field names omitted from :meth:`to_argv`.
    - ``_cli_extra_args_field``: optional ``tuple[str, ...]`` field appended verbatim
      at the end of :meth:`to_argv` (defaults to ``"extra_args"``).
    - ``_schema_title``: optional JSON schema title.
    """

    _cli_excluded_fields: ClassVar[frozenset[str]] = frozenset()
    _cli_extra_args_field: ClassVar[str | None] = "extra_args"
    _schema_title: ClassVar[str | None] = None

    def to_argv(self) -> list[str]:
        """Render kebab-case CLI flags for all non-excluded dataclass fields.

        Returns:
            Ordered list of CLI argument tokens.
        """
        excluded = set(self._cli_excluded_fields)
        extra_field = self._cli_extra_args_field
        if extra_field is not None:
            excluded.add(extra_field)
        argv: list[str] = []
        for item in dataclasses.fields(self):  # type: ignore[arg-type]
            if item.name in excluded:
                continue
            value = getattr(self, item.name)
            flag = "--" + item.name.replace("_", "-")
            if isinstance(value, bool):
                argv.append(flag if value else flag.replace("--", "--no-", 1))
            elif value is not None:
                argv.extend([flag, str(value)])
        if extra_field is not None and hasattr(self, extra_field):
            argv.extend(str(token) for token in getattr(self, extra_field))
        return argv

    @classmethod
    def from_settings(
        cls,
        settings: Mapping[str, Any],
        *,
        overrides: Mapping[str, Any] | None = None,
        label: str = "settings",
    ) -> Self:
        """Build an instance from a settings mapping plus explicit *overrides*.

        Validates that *settings* contains no unknown keys and coerces sequence
        values to ``tuple`` for ``tuple[...]`` fields.

        Returns:
            Constructed config instance.

        Raises:
            ValueError: If *settings* contains keys not declared on *cls*.
        """
        fields = dataclasses.fields(cls)  # type: ignore[arg-type]
        known = {item.name for item in fields}
        unknown = sorted(set(settings) - known)
        if unknown:
            msg = f"Unknown {label}: {', '.join(unknown)}."
            raise ValueError(msg)
        hints = get_type_hints(cls)
        values = dict(settings)
        if overrides:
            values.update(overrides)
        for item in fields:
            if item.name in values and get_origin(hints.get(item.name)) is tuple:
                raw = values[item.name]
                if raw is not None and not isinstance(raw, tuple):
                    values[item.name] = tuple(raw)
        return cls(**values)

    @classmethod
    def json_schema(cls, *, title: str | None = None) -> dict[str, Any]:
        """Return a JSON schema describing this dataclass's fields.

        Returns:
            JSON schema with ``properties``, ``required``, and ``additionalProperties: False``.
        """
        hints = get_type_hints(cls)
        properties: dict[str, Any] = {}
        required: list[str] = []
        for item in dataclasses.fields(cls):  # type: ignore[arg-type]
            properties[item.name] = _json_property(hints[item.name], item)
            if item.default is dataclasses.MISSING and item.default_factory is dataclasses.MISSING:
                required.append(item.name)
        return {
            "title": title or cls._schema_title or cls.__name__,
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        }


def _json_property(annotation: Any, item: dataclasses.Field[Any]) -> dict[str, Any]:  # ruff: ignore[any-type]
    origin = get_origin(annotation)
    if origin is tuple:
        elem_args = get_args(annotation)
        elem_type = elem_args[0] if elem_args else str
        item_schema = {"type": _JSON_TYPES.get(elem_type, "string")}
        schema: dict[str, Any] = {"type": "array", "items": item_schema}
    else:
        members = get_args(annotation) if origin in {Union, types.UnionType} else (annotation,)
        names = ["null" if member is type(None) else _JSON_TYPES.get(member, "string") for member in members]
        schema = {"type": names[0] if len(names) == 1 else names}
    if item.default is not dataclasses.MISSING:
        schema["default"] = str(item.default) if isinstance(item.default, Path) else item.default
    return schema


__all__ = [
    "DataclassCliConfig",
    "dataclass_json_schema",
    "flatten_dotted_settings",
    "format_native_value",
    "parse_cli_flags",
    "resolve_worker_device",
    "settings_to_flags",
]
