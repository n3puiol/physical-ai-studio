# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Host-side Runtime adapter for isolated FLUX 3 Action packages (``.flux3``)."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, Self, override

import numpy as np
from physicalai.inference.adapters.base import RuntimeAdapter
from physicalai.inference.adapters.registry import adapter_registry
from physicalai.inference.utils import contained_path, extract_images, extract_task, to_hwc_uint8
from physicalai.isolate import require_environment

from physicalai_flux3_policy_plugin.envs import ENV, OPENVINO_ENV, OPENVINO_WORKER_DIR, WORKER_FILE

from .descriptor import (
    BACKEND,
    DEFAULT_SAMPLER,
    FORMAT_NATIVE,
    FORMAT_OPENVINO,
    FORMATS,
    OPENVINO_PRECISIONS,
    PACKAGE_FORMAT_VERSION,
    POLICY_NAME,
    normalize_cameras,
    normalize_openvino_device,
    validate_frame_hw,
    validate_optional_str,
    validate_sampler,
)

if TYPE_CHECKING:
    from physicalai.isolate import Environment, Worker

_BATCHED_STATE_NDIM = 2
_GRAY_CAMERA = "gray"
_GRAY_LEVEL = 128
_AUTO = "auto"
_CACHE_ENV = "PHYSICALAI_FLUX3_CACHE"
_ENVIRONMENTS = {FORMAT_NATIVE: ENV, FORMAT_OPENVINO: OPENVINO_ENV}


class _PackageConfig(NamedTuple):
    format: str
    model_dir: Path
    cameras: dict[str, str]
    frame_hw: tuple[int, int]
    sampler: dict[str, str | int | float]
    environment: object
    video_vae_id: str | None
    text_encoder_id: str | None


@adapter_registry.register(BACKEND, extensions=(f".{BACKEND}",))
class Flux3RuntimeAdapter(RuntimeAdapter):
    """Run packaged FLUX 3 Action models inside a persistent isolated worker process.

    Native packages run with PyTorch on CUDA; OpenVINO packages (prototype) run their graphs on an
    OpenVINO device (``GPU``, ``GPU.N``, ``CPU``) in the plugin's OpenVINO worker environment.

    Treat ``.flux3`` packages and component path overrides (``video_vae_id`` /
    ``text_encoder_id``) as trusted artifacts (like executable code): upstream
    ``flux_action.models.video_vae.load_video_vae`` may read PyTorch distributed
    checkpoint metadata when given local directory paths.
    """

    def __init__(
        self,
        device: str = _AUTO,
        *,
        seed: int | None = None,
        interpreter: str | Path | None = None,
        offline: bool = False,
        hub_offline: bool = True,
        compile: bool = False,  # ruff: ignore[builtin-argument-shadowing]
        sampler: Mapping[str, Any] | None = None,
        video_vae_id: str | None = None,
        text_encoder_id: str | None = None,
        env_override: Environment | None = None,
        cache_dir: str | Path | None = None,
        inference_precision: str | None = None,
        activations_scale_factor: float | None = None,
    ) -> None:
        """Initialize the FLUX 3 Runtime adapter.

        Args:
            device: ``"auto"`` (CUDA for native packages; GPU when available, else CPU, for OpenVINO
                packages), a CUDA device (``"cuda"``/``"cuda:N"``) for native packages, or an OpenVINO
                device (``"GPU"``, ``"GPU.N"``, ``"CPU"``, ``"xpu"``, ``"xpu:N"``) for OpenVINO packages.
            seed: Optional deterministic sampling seed forwarded to the worker.
            interpreter: Optional Python interpreter path bypassing ``uv`` provisioning.
            offline: Forward ``offline=True`` to ``uv`` environment provisioning.
            hub_offline: Force ``HF_HUB_OFFLINE=1`` inside the worker during inference.
            compile: Enable ``torch.compile`` inside ``prepare_inference``.
            sampler: Optional sampler setting overrides merged on top of ``package.json``.
            video_vae_id: Optional override for the frozen video VAE weight reference.
            text_encoder_id: Optional override for the frozen text encoder weight reference.
            env_override: Optional :class:`~physicalai.isolate.Environment` override for tests.
            cache_dir: OpenVINO compiled-model cache directory (OpenVINO packages). Defaults to a
                per-package directory under ``$PHYSICALAI_FLUX3_CACHE`` or the user cache; the package
                itself is never written.
            inference_precision: OpenVINO ``INFERENCE_PRECISION_HINT`` (``f16`` default on GPU, ``f32`` on CPU).
            activations_scale_factor: OpenVINO GPU ``ACTIVATIONS_SCALE_FACTOR`` against float16 overflow.

        Raises:
            ValueError: If *inference_precision* or *activations_scale_factor* is invalid.
        """
        super().__init__(device=device)
        if inference_precision is not None and inference_precision not in OPENVINO_PRECISIONS:
            msg = f"inference_precision must be one of {sorted(OPENVINO_PRECISIONS)}, got {inference_precision!r}."
            raise ValueError(msg)
        if activations_scale_factor is not None and (
            isinstance(activations_scale_factor, bool) or not float(activations_scale_factor) > 0
        ):
            msg = f"activations_scale_factor must be a positive number, got {activations_scale_factor!r}."
            raise ValueError(msg)
        self._cache_dir = cache_dir
        self._inference_precision = inference_precision
        self._activations_scale_factor = activations_scale_factor
        self._seed = seed
        self._interpreter = interpreter
        self._offline = offline
        self._hub_offline = hub_offline
        self._compile = compile
        self._sampler = None if sampler is None else validate_sampler(sampler)
        self._video_vae_id = validate_optional_str(video_vae_id, label="video_vae_id")
        self._text_encoder_id = validate_optional_str(text_encoder_id, label="text_encoder_id")
        self._env_override = env_override
        self._worker: Worker | None = None
        self._cameras: dict[str, str] = {}

    @override
    def default_device(self) -> str:
        """Return ``"auto"``: the device follows the package format, known only at :meth:`load`.

        Runtime probes this before loading. Native packages resolve ``auto`` to CUDA; OpenVINO packages
        to ``GPU`` when OpenVINO sees one, else ``CPU`` (decided in the worker).

        Returns:
            ``"auto"``.
        """
        return _AUTO

    def load(self, model_path: Path | str) -> None:
        """Validate a ``.flux3`` artifact, spawn its worker, and load the policy atomically.

        Args:
            model_path: Path to the ``.flux3`` artifact directory.

        Raises:
            FileNotFoundError: If *model_path* does not exist as a directory.
        """
        artifact = Path(model_path).expanduser()
        if not artifact.is_dir():
            msg = f"FLUX 3 artifact directory not found: {artifact}"
            raise FileNotFoundError(msg)

        pkg = _read_package_descriptor(artifact, sampler_override=self._sampler)
        if pkg.format == FORMAT_OPENVINO:
            worker, load_info = self._start_openvino(artifact, pkg)
        else:
            worker, load_info = self._start_native(pkg)
        try:
            _validate_camera_order(load_info, pkg.cameras)
        except Exception:
            worker.close()
            raise

        previous = self._worker
        self._worker = worker
        self._cameras = pkg.cameras
        self.model = load_info
        if previous is not None:
            previous.close()

    def _target_env(self, pkg: _PackageConfig) -> Environment:
        if self._env_override is not None:
            return self._env_override
        return require_environment(pkg.environment, (_ENVIRONMENTS[pkg.format],))

    def _start_native(self, pkg: _PackageConfig) -> tuple[Worker, Any]:
        device = "cuda" if self.device.strip().lower() == _AUTO else self.device
        _validate_cuda_device(device)
        target_env = self._target_env(pkg)
        extra_env = _cuda_visible_devices(device)
        worker = target_env.worker(
            WORKER_FILE,
            handler="InferenceServer",
            accelerator="cuda",
            interpreter=self._interpreter,
            offline=self._offline,
            extra_env=extra_env or None,
            capture_stderr=True,
            log_label="flux3 inference",
        )
        try:
            load_info = worker.call(
                "load",
                model_dir=str(pkg.model_dir),
                device="cuda",
                sampler=pkg.sampler,
                frame_hw=list(pkg.frame_hw),
                compile=self._compile,
                seed=self._seed,
                offline=self._hub_offline,
                video_vae_id=self._video_vae_id if self._video_vae_id is not None else pkg.video_vae_id,
                text_encoder_id=self._text_encoder_id if self._text_encoder_id is not None else pkg.text_encoder_id,
            )
        except Exception:
            worker.close()
            raise
        return worker, load_info

    def _start_openvino(self, artifact: Path, pkg: _PackageConfig) -> tuple[Worker, Any]:
        device = normalize_openvino_device(self.device)
        if self._video_vae_id is not None:
            msg = "video_vae_id cannot be overridden for an OpenVINO package: the VAE encoder is part of its graphs."
            raise ValueError(msg)
        if self._compile:
            msg = "compile=True applies to native packages only; OpenVINO packages are compiled by OpenVINO."
            raise ValueError(msg)
        target_env = self._target_env(pkg)
        worker = target_env.worker(
            OPENVINO_WORKER_DIR,
            handler="flux3_ov_infer:InferenceServer",
            accelerator="cpu",
            interpreter=self._interpreter,
            offline=self._offline,
            capture_stderr=True,
            log_label="flux3 openvino inference",
        )
        try:
            load_info = worker.call(
                "load",
                model_dir=str(pkg.model_dir),
                device=device,
                sampler=pkg.sampler,
                frame_hw=list(pkg.frame_hw),
                seed=self._seed,
                offline=self._hub_offline,
                text_encoder_id=self._text_encoder_id if self._text_encoder_id is not None else pkg.text_encoder_id,
                cache_dir=str(self._openvino_cache(artifact)),
                inference_precision=self._inference_precision,
                activations_scale_factor=(
                    None if self._activations_scale_factor is None else float(self._activations_scale_factor)
                ),
            )
        except Exception:
            worker.close()
            raise
        return worker, load_info

    def _openvino_cache(self, artifact: Path) -> Path:
        if self._cache_dir is not None:
            return Path(self._cache_dir).expanduser().resolve()
        key = hashlib.sha256(str(artifact.resolve()).encode("utf-8")).hexdigest()[:16]
        configured = os.environ.get(_CACHE_ENV)
        cache_home = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")).expanduser()
        root = Path(configured).expanduser() if configured else cache_home / "physicalai" / "flux3"
        return root / "openvino-cache" / key

    def predict(self, inputs: dict[str, Any]) -> dict[str, np.ndarray]:
        """Run one FLUX 3 inference step through the persistent worker.

        Args:
            inputs: Runtime observation dictionary with camera images, ``state``, and ``task``.

        Returns:
            Dictionary with ``"action"`` as a ``float32`` NumPy array.

        Raises:
            RuntimeError: If the model has not been loaded yet.
        """
        if self._worker is None:
            msg = "FLUX 3 model not loaded. Call load() first."
            raise RuntimeError(msg)

        mapped_images = _prepare_images(inputs, self._cameras)
        state_arr = _extract_state(inputs)
        task = extract_task(inputs)
        result = self._worker.call("predict", images=mapped_images, state=state_arr, task=task)
        return {"action": np.asarray(result["action"], dtype=np.float32)}

    def reset(self) -> None:
        """Reset episode state inside the isolated inference worker."""
        if self._worker is not None:
            self._worker.call("reset")

    def close(self) -> None:
        """Stop the isolated inference worker and release adapter state."""
        worker = self._worker
        self._worker = None
        self._cameras = {}
        self.model = None
        if worker is not None:
            worker.close()

    def __enter__(self) -> Self:
        """Enter the adapter context manager.

        Returns:
            This adapter instance.
        """
        return self

    def __exit__(self, *args: object) -> None:
        """Close the adapter on context exit."""
        self.close()

    @property
    def input_names(self) -> list[str]:
        """Empty input list so ``InferenceModel`` forwards structured observations unchanged.

        Raises:
            RuntimeError: If the model has not been loaded yet.
        """
        if self._worker is None:
            msg = "FLUX 3 model not loaded. Call load() first."
            raise RuntimeError(msg)
        return []

    @property
    def output_names(self) -> list[str]:
        """Output names after loading.

        Raises:
            RuntimeError: If the model has not been loaded yet.
        """
        if self._worker is None:
            msg = "FLUX 3 model not loaded. Call load() first."
            raise RuntimeError(msg)
        return ["action"]


def _validate_cuda_device(device: str) -> None:
    """Validate that *device* targets CUDA before spawning the inference worker.

    Raises:
        ValueError: If *device* is not ``"cuda"`` or ``"cuda:N"``.
    """
    normalized_device = device.strip().lower()
    if normalized_device != "cuda" and not normalized_device.startswith("cuda:"):
        msg = (
            f"Native FLUX 3 packages require a CUDA device ('cuda' or 'cuda:N'), got {device!r}; "
            "export with backend='openvino' to run on Intel GPUs or CPUs."
        )
        raise ValueError(msg)


def _cuda_visible_devices(device: str) -> dict[str, str]:
    """Return a ``CUDA_VISIBLE_DEVICES`` override for indexed ``cuda:N`` devices.

    Returns:
        Environment override dictionary (empty for unindexed devices).

    Raises:
        ValueError: If *device* is a malformed ``cuda:`` string or out of range.
    """
    normalized = device.strip().lower()
    if not normalized.startswith("cuda:"):
        return {}
    index = normalized.removeprefix("cuda:")
    if not index.isdigit():
        msg = f"Invalid CUDA device {device!r}; expected 'cuda' or 'cuda:N'."
        raise ValueError(msg)
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is None:
        return {"CUDA_VISIBLE_DEVICES": index}
    visible = [entry.strip() for entry in mask.split(",") if entry.strip()]
    if int(index) >= len(visible):
        msg = f"{device} is outside CUDA_VISIBLE_DEVICES={mask!r}, which exposes {len(visible)} device(s)."
        raise ValueError(msg)
    return {"CUDA_VISIBLE_DEVICES": visible[int(index)]}


def _read_package_descriptor(
    artifact: Path,
    *,
    sampler_override: dict[str, str | int | float] | None,
) -> _PackageConfig:
    package_file = contained_path(artifact, "package.json", kind="file")
    try:
        desc = json.loads(package_file.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        msg = f"FLUX 3 package.json is not valid JSON: {exc}"
        raise ValueError(msg) from exc
    if not isinstance(desc, dict):
        msg = "FLUX 3 package.json must contain a JSON object."
        raise TypeError(msg)
    if desc.get("format_version") != PACKAGE_FORMAT_VERSION:
        version = desc.get("format_version")
        msg = f"Unsupported FLUX 3 package format_version {version!r}; expected {PACKAGE_FORMAT_VERSION}."
        raise ValueError(msg)
    if desc.get("policy") != POLICY_NAME:
        policy = desc.get("policy")
        msg = f"Unsupported FLUX 3 package policy {policy!r}; expected {POLICY_NAME!r}."
        raise ValueError(msg)
    package_format = desc.get("format", FORMAT_NATIVE)
    if package_format not in FORMATS:
        msg = f"Unsupported FLUX 3 package format {package_format!r}; expected one of {sorted(FORMATS)}."
        raise ValueError(msg)

    model_dir = contained_path(artifact, desc.get("model_dir", ""), kind="dir")
    cameras = normalize_cameras(desc.get("cameras"))
    frame_hw = validate_frame_hw(desc.get("frame_hw"))
    desc_vae_id = validate_optional_str(desc.get("video_vae_id"), label="package.json 'video_vae_id'")
    desc_text_id = validate_optional_str(desc.get("text_encoder_id"), label="package.json 'text_encoder_id'")

    merged: dict[str, str | int | float] = dict(DEFAULT_SAMPLER)
    desc_sampler = desc.get("sampler")
    if desc_sampler is not None:
        merged.update(validate_sampler(desc_sampler))
    if sampler_override is not None:
        merged.update(sampler_override)
    return _PackageConfig(
        format=package_format,
        model_dir=model_dir,
        cameras=cameras,
        frame_hw=frame_hw,
        sampler=merged,
        environment=desc.get("environment"),
        video_vae_id=desc_vae_id,
        text_encoder_id=desc_text_id,
    )


def _validate_camera_order(load_info: object, cameras: Mapping[str, str]) -> None:
    if not isinstance(load_info, Mapping):
        msg = f"FLUX 3 worker load() returned invalid metadata: {load_info!r}."
        raise TypeError(msg)
    camera_order = load_info.get("camera_order")
    if not isinstance(camera_order, list) or not all(isinstance(key, str) for key in camera_order):
        msg = f"FLUX 3 worker load() returned invalid camera_order: {camera_order!r}."
        raise ValueError(msg)
    if set(camera_order) != set(cameras):
        msg = (
            f"FLUX 3 package cameras {sorted(cameras)} do not match loaded policy camera_order {sorted(camera_order)}."
        )
        raise ValueError(msg)


def _prepare_images(inputs: Mapping[str, Any], cameras: Mapping[str, str]) -> dict[str, np.ndarray]:
    real_cameras = [name for name in cameras.values() if name != _GRAY_CAMERA]
    only_camera = real_cameras[0] if len(real_cameras) == 1 else None
    raw_images = extract_images(inputs, default_camera=only_camera)
    if not raw_images and only_camera is not None and inputs.get("image") is not None:
        raw_images[only_camera] = inputs["image"]

    mapped: dict[str, np.ndarray] = {}
    for stream_key, obs_cam_name in cameras.items():
        if obs_cam_name == _GRAY_CAMERA:
            mapped[stream_key] = np.full((1, 1, 3), _GRAY_LEVEL, dtype=np.uint8)
            continue
        if obs_cam_name in raw_images:
            frame = raw_images[obs_cam_name]
        elif len(real_cameras) == 1 and len(raw_images) == 1:
            frame = next(iter(raw_images.values()))
        else:
            msg = (
                f"Missing required camera {obs_cam_name!r} for stream {stream_key!r}; "
                f"available cameras: {sorted(raw_images)}."
            )
            raise KeyError(msg)
        mapped[stream_key] = to_hwc_uint8(frame)
    return mapped


def _extract_state(inputs: Mapping[str, Any]) -> np.ndarray:
    raw = inputs.get("state")
    if raw is None:
        raw = inputs.get("observation.state")
    if raw is None:
        msg = "Expected 'state' (or 'observation.state') in inputs."
        raise KeyError(msg)
    state = np.asarray(raw, dtype=np.float32)
    if state.ndim == _BATCHED_STATE_NDIM and state.shape[0] == 1:
        state = state[0]
    if state.ndim != 1 or state.size == 0 or not np.isfinite(state).all():
        msg = f"Expected a non-empty finite 1D state vector, got shape {state.shape}."
        raise ValueError(msg)
    return np.ascontiguousarray(state, dtype=np.float32)
