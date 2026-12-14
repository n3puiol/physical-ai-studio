# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""End-to-end OpenVINO smoke test: tiny random FLUX 3 -> export(backend="openvino") -> Runtime -> parity.

Run with the plugin's interpreter (``uv run --project plugins/policies/flux3 python ...``)::

    python run_smoke.py --work DIR [--devices GPU,CPU] [--weights fp32,int8_asym] [--reference-python PY]

1. Builds a tiny random-weight checkpoint in the OpenVINO worker environment (``make_tiny_checkpoint.py``).
2. Exports it with ``Flux3Engine.export(..., backend="openvino")`` once per DiT weight format.
3. Runs ``InferenceModel(package, device=..., seed=...)`` over two action chunks of random observations.
4. Runs the native PyTorch float32 reference (``reference.py``) on the same observations and seed.

Prints a JSON report: action max/mean abs diff against the reference, and latencies.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess  # noqa: S404  # nosec B404  # ruff: ignore[noqa-comments]
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
TASK = "pick up the cube and put it in the box"
PROFILE_CAMERAS = {
    "history": {"images.scene": "scene", "images.wrist": "wrist"},
    "default": {"images.wrist": "wrist"},
}
FRAME_HW = (160, 160)


def _openvino_python() -> str:
    from physicalai_flux3_policy_plugin.envs import OPENVINO_ENV

    prepared = OPENVINO_ENV.prepare("cpu")
    return str(prepared.path / "venv" / "bin" / "python")


def _run(command: list[str], **kwargs: Any) -> str:  # ruff: ignore[any-type]
    result = subprocess.run(command, check=True, capture_output=True, text=True, **kwargs)  # noqa: S603  # nosec B603  # ruff: ignore[noqa-comments]
    return result.stdout


def _observations(path: Path, ticks: int, seed: int, cameras: dict[str, str]) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    data: dict[str, Any] = {key: rng.integers(0, 256, (ticks, *FRAME_HW, 3), dtype=np.uint8) for key in cameras}
    data["state"] = (rng.standard_normal((ticks, 6)) * 0.2).astype(np.float32)
    np.savez(path, task=np.asarray(TASK), **data)
    return data


def _runtime(
    package: Path, device: str, data: dict[str, np.ndarray], seed: int, chunk: int, cameras: dict[str, str]
) -> dict[str, Any]:
    from physicalai.inference import InferenceModel

    started = time.perf_counter()
    actions, seconds = [], []
    with InferenceModel(package, device=device, seed=seed) as model:
        load_seconds = time.perf_counter() - started
        worker = model.adapter._worker
        worker.call("timings", clear=True)
        timings = []
        for tick in range(data["state"].shape[0]):
            observation = {
                "images": {camera: data[key][tick] for key, camera in cameras.items()},
                "state": data["state"][tick],
                "task": TASK,
            }
            tick_started = time.perf_counter()
            actions.append(np.asarray(model.select_action(observation), dtype=np.float32).reshape(-1))
            seconds.append(time.perf_counter() - tick_started)
            if tick % chunk == 0:
                timings.append(worker.call("timings", clear=True))
        info = dict(model.adapter.model or {})
    return {
        "actions": np.stack(actions),
        "chunk_seconds": [round(seconds[i], 4) for i in range(0, len(seconds), chunk)],
        "load_seconds": round(load_seconds, 2),
        "graph_ms_per_chunk": timings,
        "device": info.get("device"),
        "compile": info.get("compile"),
    }


def _diff(actions: np.ndarray, reference: np.ndarray, chunk: int) -> dict[str, float]:
    diff = np.abs(actions - reference)
    return {
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "first_chunk_max_abs_diff": float(diff[:chunk].max()),
        "max_abs_ref": float(np.abs(reference).max()),
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Run the smoke test.

    Returns:
        The JSON report.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--devices", default="GPU,CPU")
    parser.add_argument("--weights", default="fp32,int8_asym")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--chunks", type=int, default=2)
    parser.add_argument("--profile", choices=tuple(PROFILE_CAMERAS), default="history")
    parser.add_argument("--qwen-dir", help="folder with Qwen3-VL's config and tokenizer (default: HF cache)")
    parser.add_argument("--reference-python", help="interpreter for reference.py (default: the OpenVINO env's)")
    args = parser.parse_args(argv)

    from physicalai.engine import Engine

    work = args.work.expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)
    ov_python = _openvino_python()
    tiny = work / "tiny"
    if not (tiny / "policy").is_dir():
        command = [ov_python, str(HERE / "make_tiny_checkpoint.py"), str(tiny), "--profile", args.profile]
        _run([*command, *(["--qwen-dir", args.qwen_dir] if args.qwen_dir else [])])
    config = json.loads((tiny / "policy" / "config.json").read_text(encoding="utf-8"))
    chunk = int(config["n_action_steps"])
    observations = work / "observations.npz"
    cameras = PROFILE_CAMERAS[args.profile]
    data = _observations(observations, chunk * args.chunks, args.seed, cameras)

    reference_out = work / "reference.npz"
    started = time.perf_counter()
    stdout = _run([
        args.reference_python or ov_python,
        str(HERE / "reference.py"),
        str(tiny / "policy"),
        str(observations),
        str(reference_out),
        "--seed",
        str(args.seed),
    ])
    reference = np.load(reference_out)
    report: dict[str, Any] = {
        "reference": {
            **json.loads(stdout.strip().splitlines()[-1]),
            "seconds": round(time.perf_counter() - started, 1),
            "chunk_seconds": [round(float(s), 4) for s in reference["seconds"][::chunk]],
        },
        "runs": [],
    }
    for weights in args.weights.split(","):
        package = work / f"package-{weights}"
        if not package.exists():
            started = time.perf_counter()
            Engine.get("flux3").export(
                tiny / "policy",
                package,
                backend="openvino",
                frame_hw=FRAME_HW,
                cameras=cameras,
                weights=weights,
                vae_weights="fp32" if weights == "fp32" else "fp16",
            )
            report.setdefault("export_seconds", {})[weights] = round(time.perf_counter() - started, 1)
        descriptor = json.loads((package / "flux3_action.flux3" / "package.json").read_text(encoding="utf-8"))
        for device in args.devices.split(","):
            run = _runtime(package, device, data, args.seed, chunk, cameras)
            actions = run.pop("actions")
            report["runs"].append({
                "weights": weights,
                **run,
                "vs_reference": _diff(actions, reference["actions"], chunk),
                "export_verification_chunk": descriptor["export"]["verification"]["chunk"],
            })
    return report


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    print(json.dumps(main(sys.argv[1:]), indent=1))  # ruff: ignore[print]
