# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Serve an OpenVINO FLUX 3 package inside the OpenVINO worker environment.

Handler ``flux3_ov_infer:InferenceServer``. Upstream ``FluxActionPolicy`` keeps everything around the
networks (observation history, canvas composition, Qwen3-VL text contexts on the CPU, noise from its seeded
CPU generator, the Euler/UniPC solver, two-pass CFG, action queue and integration); the DiT and the video
VAE encoder are replaced by shims that run the package's OpenVINO graphs. Imports nothing from
``physicalai``.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import MethodType
from typing import TYPE_CHECKING, Any

import flux3_ov_model as graphs
import flux3_ov_overrides as overrides

if TYPE_CHECKING:
    import numpy as np

_SAMPLER_KEYS = frozenset({
    "sampler",
    "num_inference_steps",
    "sampler_shift",
    "guidance_scale",
    "guidance_scale_action",
})
_PRECISIONS = frozenset({"f16", "f32", "bf16"})


def resolve_device(requested: str, available: list[str]) -> str:
    """Map a Runtime/PyTorch-style device string to an OpenVINO device.

    ``auto`` picks ``GPU`` when OpenVINO sees one, else ``CPU``; ``xpu``/``xpu:N`` map to ``GPU``/``GPU.N``.

    Returns:
        OpenVINO device name.

    Raises:
        ValueError: If the device is malformed or OpenVINO does not report it.
    """
    value = requested.strip()
    lowered = value.lower()
    if lowered in {"", "auto"}:
        return "GPU" if any(name.split(".")[0] == "GPU" for name in available) else "CPU"
    if lowered.startswith("xpu"):
        index = lowered.removeprefix("xpu").removeprefix(":")
        value = "GPU" if not index else f"GPU.{index}"
    device = value.upper()
    base, _, index = device.partition(".")
    if base not in {"CPU", "GPU", "NPU"} or (index and not index.isdigit()):
        msg = f"Unsupported OpenVINO device {requested!r}; use 'auto', 'CPU', 'GPU' or 'GPU.N'."
        raise ValueError(msg)
    visible = set(available) | {name.split(".")[0] for name in available}
    if device not in visible and not (device == "GPU.0" and "GPU" in visible):
        msg = f"OpenVINO device {device!r} is not available (found {sorted(available)})."
        raise ValueError(msg)
    return device


def compile_config(
    device: str,
    *,
    inference_precision: str | None = None,
    activations_scale_factor: float | None = None,
) -> dict[str, Any]:
    """OpenVINO compile properties: float16 on GPUs, float32 on CPUs, unless overridden.

    Returns:
        Compile properties for ``Core.compile_model``.

    Raises:
        ValueError: If *inference_precision* is unknown or *activations_scale_factor* is not positive.
    """
    precision = inference_precision or ("f16" if device.startswith("GPU") else "f32")
    if precision not in _PRECISIONS:
        msg = f"Unsupported inference precision {precision!r}; expected one of {sorted(_PRECISIONS)}."
        raise ValueError(msg)
    config: dict[str, Any] = {"INFERENCE_PRECISION_HINT": precision}
    if activations_scale_factor is not None:
        if not activations_scale_factor > 0:
            msg = f"activations_scale_factor must be positive, got {activations_scale_factor!r}."
            raise ValueError(msg)
        # Scales activations down inside the GPU plugin so float16 does not overflow (FP16 overflow guard).
        config["ACTIVATIONS_SCALE_FACTOR"] = float(activations_scale_factor)
    return config


class InferenceServer:
    """Stateful OpenVINO FLUX 3 policy for ``physicalai.isolate.Worker`` RPC calls."""

    def __init__(self) -> None:
        """Create a server with no policy loaded."""
        self._policy: Any = None
        self._frame_hw: tuple[int, int] = (256, 256)
        self._seed: int | None = None
        self._timings: dict[str, list[float]] = {}

    def load(
        self,
        ctx: Any,  # ruff: ignore[unused-method-argument]
        *,
        model_dir: str,
        device: str = "auto",
        sampler: dict[str, Any] | None = None,
        frame_hw: list[int] | tuple[int, int] = (256, 256),
        seed: int | None = None,
        offline: bool = True,
        text_encoder_id: str | None = None,
        cache_dir: str | None = None,
        inference_precision: str | None = None,
        activations_scale_factor: float | None = None,
    ) -> dict[str, Any]:
        """Compile the package's graphs on *device* and assemble the policy around them.

        Returns:
            Model metadata (``camera_order``, ``action_dim``, ``n_action_steps``, ``device``, ...).

        Raises:
            ValueError: If the package's metadata or sampler settings are invalid.
        """
        started = time.monotonic()
        if offline:
            os.environ["HF_HUB_OFFLINE"] = "1"
        overrides.apply()
        import openvino as ov
        import torch
        from flux_action.config import PolicyConfig
        from flux_action.models.text_encoder import load_text_encoder
        from flux_action.policy import FluxActionPolicy

        root = Path(model_dir)
        metadata = json.loads((root / "openvino.json").read_text(encoding="utf-8"))
        config = PolicyConfig(**json.loads((root / "config.json").read_text(encoding="utf-8")))
        unknown = sorted(str(key) for key in (sampler or {}) if key not in _SAMPLER_KEYS)
        if unknown:
            msg = f"Unsupported FLUX 3 sampler key(s) {unknown}."
            raise ValueError(msg)

        core = ov.Core()
        if cache_dir:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            core.set_property({"CACHE_DIR": cache_dir})
        resolved = resolve_device(device, core.available_devices)
        properties = compile_config(
            resolved,
            inference_precision=inference_precision,
            activations_scale_factor=activations_scale_factor,
        )
        runners = {}
        for name in graphs.GRAPHS:
            xml = root / metadata["graphs"][name]["xml"]
            runners[name] = graphs.openvino_runner(
                core.compile_model(core.read_model(xml), resolved, properties),
                graphs.GRAPH_IO[name],
            )
        compiled_seconds = time.monotonic() - started

        # The text encoder stays in PyTorch on the CPU; contexts are cached per caption.
        text_encoder = load_text_encoder(text_encoder_id or config.text_encoder_id)
        for method in ("forward_bucketed", "forward_bucketed_batch"):  # the calls text_contexts() makes
            if hasattr(text_encoder, method):
                setattr(text_encoder, method, self._timed("text_encoder", getattr(text_encoder, method)))
        policy = FluxActionPolicy(
            config,
            video_vae=graphs.GraphVideoVAE(self._timed("vae_encoder", runners[graphs.VAE_ENCODER])),
            text_encoder=text_encoder,
            _restore=True,  # builds the PyTorch DiT on the meta device: its weights are never loaded
        )
        rope = graphs.rope_embedder(config)
        policy.dit = graphs.PreparedGraphDiT(
            text=self._timed("dit_text", runners[graphs.DIT_TEXT]),
            observation=self._timed("dit_observation", runners[graphs.DIT_OBSERVATION]),
            step=self._timed("dit_step", runners[graphs.DIT_STEP]),
            rope=rope,
            action_key=f"x_{policy.modality}",
            text_length=int(metadata["shapes"]["text_length"]),
        )
        policy.dtype_ = torch.float32
        policy.config.single_frame_encode = True
        policy._inference_prepared = True
        policy._sample_prepared = MethodType(graphs.sample_prepared, policy)
        for key, value in (sampler or {}).items():
            if value is not None:
                setattr(policy.config, key, value)
        if seed is not None:
            policy.config.inference_seed = seed
        policy.config.validate_inference()
        policy.eval()
        policy.reset()

        self._policy = policy
        self._frame_hw = (int(frame_hw[0]), int(frame_hw[1]))
        self._seed = seed
        return {
            "camera_order": list(policy.config.camera_order),
            "action_dim": int(policy.config.action_dim),
            "n_action_steps": int(policy.config.n_action_steps),
            "device": resolved,
            "compile": properties,
            "compile_seconds": round(compiled_seconds, 2),
            "load_seconds": round(time.monotonic() - started, 2),
        }

    def predict(
        self,
        ctx: Any,  # ruff: ignore[unused-method-argument]
        *,
        images: dict[str, np.ndarray],
        state: np.ndarray,
        task: str,
    ) -> dict[str, np.ndarray]:
        """Run one step of upstream ``select_action`` with the OpenVINO graphs.

        Returns:
            Mapping with ``action`` as a contiguous ``(1, 1, action_dim)`` ``float32`` array.

        Raises:
            RuntimeError: If :meth:`load` has not been called yet.
        """
        if self._policy is None:
            msg = "FLUX 3 policy not loaded. Call load() first."
            raise RuntimeError(msg)

        import numpy as np
        import torch
        from torch.nn import functional

        batch: dict[str, Any] = {
            "task": [task],
            "state": torch.from_numpy(np.ascontiguousarray(state, dtype=np.float32))[None],
        }
        for key, frame in images.items():
            tensor = torch.from_numpy(np.ascontiguousarray(frame, dtype=np.uint8)).permute(2, 0, 1)[None].float()
            batch[key] = (
                functional
                .interpolate(tensor, size=self._frame_hw, mode="bilinear", align_corners=False)
                .round()
                .clamp(0, 255)
                .to(torch.uint8)
            )
        with torch.no_grad():
            action = self._policy.select_action(batch).float().cpu().numpy().reshape(1, 1, -1)
        return {"action": np.ascontiguousarray(action, dtype=np.float32)}

    def reset(
        self,
        ctx: Any,  # ruff: ignore[unused-method-argument]
    ) -> None:
        """Reset the policy's queues, caches and observation history."""
        if self._policy is not None:
            if self._seed is not None:
                self._policy.config.inference_seed = self._seed
            self._policy.reset()

    def timings(
        self,
        ctx: Any,  # ruff: ignore[unused-method-argument]
        *,
        clear: bool = False,
    ) -> dict[str, dict[str, float]]:
        """Per-graph call counts and latencies since load (or the last ``clear``).

        Returns:
            ``{graph: {"calls", "total_ms", "mean_ms"}}``.
        """
        report = {
            name: {
                "calls": len(values),
                "total_ms": round(sum(values) * 1000, 3),
                "mean_ms": round(sum(values) * 1000 / len(values), 3),
            }
            for name, values in self._timings.items()
            if values
        }
        if clear:
            self._timings.clear()
        return report

    def memory(  # ruff: ignore[no-self-use]
        self,
        ctx: Any,  # ruff: ignore[unused-method-argument]
    ) -> dict[str, float]:
        """Resident memory of the worker process (Linux ``/proc/self/status``), in GiB.

        On integrated GPUs the device allocations live in system memory but may not count as resident.

        Returns:
            ``{"rss_gb", "peak_rss_gb"}`` (empty where ``/proc`` is unavailable).
        """
        fields = {"VmRSS": "rss_gb", "VmHWM": "peak_rss_gb"}
        report: dict[str, float] = {}
        status = Path("/proc/self/status")
        if status.is_file():
            for line in status.read_text(encoding="utf-8").splitlines():
                key, _, value = line.partition(":")
                if key in fields:
                    report[fields[key]] = round(int(value.split()[0]) / 2**20, 2)  # kB
        return report

    def _timed(self, name: str, run: Any) -> Any:
        def timed(*args: Any, **kwargs: Any) -> Any:
            started = time.perf_counter()
            result = run(*args, **kwargs)
            self._timings.setdefault(name, []).append(time.perf_counter() - started)
            return result

        return timed
