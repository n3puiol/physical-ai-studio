# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Real-weight OpenVINO runs of FLUX 3: export, Runtime inference, parity with native PyTorch float32.

Steps run one per process so that the large ones (export, GPU session, native float32 reference) never
share the host's memory. Run with the plugin's interpreter
(``uv run --project plugins/policies/flux3 --extra train python real_weights.py ...``), offline::

    real_weights.py observations WORK [--ticks 96]
    real_weights.py export WORK POLICY_DIR --weights int8_asym
    real_weights.py runtime WORK --weights int8_asym --device GPU [--activations-scale-factor 8]
    # native float32 reference (native worker interpreter, real NATTEN):
    #   reference.py POLICY_DIR WORK/observations.npz WORK/reference.npz --seed 7 --dit-float32
    real_weights.py compare WORK

``POLICY_DIR`` is a standalone export, e.g. from ``make_trunk_policy.py``. Observations are synthetic but
shaped like SO-101 data: two 256x256 cameras of a moving coloured block on a table (scene and wrist views),
smooth joint trajectories in degrees inside the policy's normalization ranges, and a task caption.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

TASK = "pick up the red cube and place it in the box"
CAMERAS = {"images.scene": "scene", "images.wrist": "wrist"}
FRAME_HW = (256, 256)
SEED = 7


def _frame(tick: int, *, wrist: bool, rng: np.random.Generator) -> np.ndarray:
    height, width = FRAME_HW
    rows, cols = np.mgrid[0:height, 0:width].astype(np.float32)
    image = np.empty((height, width, 3), dtype=np.float32)
    image[...] = (60 + 40 * rows / height)[..., None] * np.array([0.9, 1.0, 1.1])  # wall
    table = rows > (0.35 if wrist else 0.55) * height
    image[table] = np.array([150.0, 115.0, 80.0])  # wooden table
    image[table] += 12 * np.sin(cols[table] / 5.0)[..., None]  # grain
    scale = 2.0 if wrist else 1.0
    phase = tick / 24.0
    centre = (height * (0.7 + 0.05 * np.sin(phase)), width * (0.3 + 0.25 * np.sin(0.5 * phase)))
    size = 14 * scale
    cube = (np.abs(rows - centre[0]) < size) & (np.abs(cols - centre[1]) < size)
    image[cube] = np.array([200.0, 30.0, 35.0])
    box = (np.abs(rows - 0.75 * height) < 22 * scale) & (np.abs(cols - 0.75 * width) < 30 * scale)
    image[box & ~cube] = np.array([40.0, 90.0, 180.0])
    if wrist:  # gripper jaws at the bottom of the wrist view
        image[(rows > 0.85 * height) & (np.abs(cols - width / 2) > 30) & (np.abs(cols - width / 2) < 60)] = 70.0
    image += rng.normal(0.0, 4.0, image.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


def observations(work: Path, ticks: int) -> Path:
    """Write ``observations.npz`` (``task``, per-camera frames, ``state``).

    Returns:
        The file.
    """
    rng = np.random.default_rng(SEED)
    data: dict[str, Any] = {
        key: np.stack([_frame(tick, wrist=key.endswith("wrist"), rng=rng) for tick in range(ticks)]) for key in CAMERAS
    }
    time_s = np.arange(ticks, dtype=np.float32)[:, None] / 30.0
    rest = np.array([0.0, -30.0, 40.0, 60.0, 0.0, 10.0], dtype=np.float32)
    swing = np.array([20.0, 15.0, 15.0, 10.0, 30.0, 20.0], dtype=np.float32)
    data["state"] = (rest + swing * np.sin(2 * np.pi * 0.2 * time_s + np.arange(6))).astype(np.float32)
    path = work / "observations.npz"
    np.savez(path, task=np.asarray(TASK), **data)
    return path


def export(work: Path, policy: Path, weights: str) -> dict[str, Any]:
    """Export *policy* to ``WORK/package-<weights>`` with ``backend="openvino"``.

    Returns:
        Export time and the package's export metadata (memory, verification).
    """
    from physicalai.engine import Engine

    package = work / f"package-{weights}"
    started = time.perf_counter()
    Engine.get("flux3").export(policy, package, backend="openvino", frame_hw=FRAME_HW, cameras=CAMERAS, weights=weights)
    seconds = time.perf_counter() - started
    descriptor = json.loads((package / "flux3_action.flux3" / "package.json").read_text(encoding="utf-8"))
    metadata = json.loads((package / "flux3_action.flux3" / "openvino" / "openvino.json").read_text(encoding="utf-8"))
    return {
        "weights": weights,
        "export_seconds": round(seconds, 1),
        "worker_export_seconds": metadata.get("export_seconds"),
        "export_memory": metadata.get("export_memory"),
        "verification": descriptor["export"].get("verification"),
        "package_gb": round(sum(p.stat().st_size for p in package.rglob("*") if p.is_file()) / 2**30, 2),
    }


def runtime(work: Path, weights: str, device: str, **options: Any) -> dict[str, Any]:
    """Run ``InferenceModel`` over the observations; save actions to ``WORK/actions-<weights>-<device>.npz``.

    Returns:
        Latencies per graph and per chunk, resident memory and non-finite counts.
    """
    from physicalai.inference import InferenceModel

    data = np.load(work / "observations.npz")
    config = json.loads(next((work / f"package-{weights}").rglob("config.json")).read_text(encoding="utf-8"))
    chunk = int(config["n_action_steps"])
    extra = {key: value for key, value in options.items() if value is not None}
    started = time.perf_counter()
    actions, seconds, graphs_ms = [], [], []
    with InferenceModel(work / f"package-{weights}", device=device, seed=SEED, **extra) as model:
        load_seconds = time.perf_counter() - started
        worker = model.adapter._worker
        memory = {"after_load": worker.call("memory")}
        worker.call("timings", clear=True)
        for tick in range(data["state"].shape[0]):
            observation = {
                "images": {camera: data[key][tick] for key, camera in CAMERAS.items()},
                "state": data["state"][tick],
                "task": TASK,
            }
            tick_started = time.perf_counter()
            actions.append(np.asarray(model.select_action(observation), dtype=np.float32).reshape(-1))
            seconds.append(time.perf_counter() - tick_started)
            if (tick + 1) % chunk == 0:
                graphs_ms.append(worker.call("timings", clear=True))
        memory["after_run"] = worker.call("memory")
        info = dict(model.adapter.model or {})
    stacked = np.stack(actions)
    tag = f"{weights}-{device}" + ("" if not extra else "-" + "-".join(f"{k}{v}" for k, v in sorted(extra.items())))
    np.savez(work / f"actions-{tag}.npz", actions=stacked, seconds=np.asarray(seconds))
    return {
        "tag": tag,
        "device": info.get("device"),
        "compile": info.get("compile"),
        "load_seconds": round(load_seconds, 1),
        "chunk_seconds": [round(seconds[i], 3) for i in range(0, len(seconds), chunk)],
        "queued_tick_ms": round(1000 * float(np.median([s for i, s in enumerate(seconds) if i % chunk])), 2),
        "graph_ms_per_chunk": graphs_ms,
        "memory_gb": memory,
        "non_finite_actions": int((~np.isfinite(stacked)).sum()),
    }


def compare(work: Path) -> dict[str, Any]:
    """Compare every ``actions-*.npz`` with ``reference.npz`` over the chunks both cover.

    Returns:
        Per-run max/mean abs diff and cosine, overall and per chunk (normalized by the action ranges too).
    """
    reference = np.load(work / "reference.npz")["actions"]
    config = json.loads(
        next(work.glob("package-*/flux3_action.flux3/openvino/config.json")).read_text(encoding="utf-8")
    )
    chunk = int(config["n_action_steps"])
    bounds = config.get("action_normalization") or {}
    state_bounds = config.get("state_normalization") or {}
    span = np.asarray(state_bounds["q99"]) - np.asarray(state_bounds["q01"]) if state_bounds else 1.0
    report: dict[str, Any] = {"reference_ticks": int(reference.shape[0]), "action_bounds": bounds}
    for path in sorted(work.glob("actions-*.npz")):
        actions = np.load(path)["actions"]
        ticks = min(len(actions), len(reference))
        got, want = actions[:ticks].astype(np.float64), reference[:ticks].astype(np.float64)
        diff = np.abs(got - want)
        report[path.stem.removeprefix("actions-")] = {
            "ticks": ticks,
            "max_abs_diff": float(diff.max()),
            "mean_abs_diff": float(diff.mean()),
            "max_abs_diff_per_dim": [round(float(v), 4) for v in diff.max(axis=0)],
            "max_rel_to_state_range": float((diff / span).max()),
            "cosine": float(got.ravel() @ want.ravel() / (np.linalg.norm(got) * np.linalg.norm(want))),
            "per_chunk_max_abs_diff": [float(diff[i : i + chunk].max()) for i in range(0, ticks, chunk)],
            "max_abs_ref": float(np.abs(want).max()),
            "non_finite": int((~np.isfinite(actions)).sum()),
        }
    return report


def main() -> int:
    """Dispatch a step and print its JSON report.

    Returns:
        Process exit status.
    """
    parser = argparse.ArgumentParser()
    steps = parser.add_subparsers(dest="step", required=True)
    step = steps.add_parser("observations")
    step.add_argument("work", type=Path)
    step.add_argument("--ticks", type=int, default=96)
    step = steps.add_parser("export")
    step.add_argument("work", type=Path)
    step.add_argument("policy", type=Path)
    step.add_argument("--weights", default="int8_asym")
    step = steps.add_parser("runtime")
    step.add_argument("work", type=Path)
    step.add_argument("--weights", default="int8_asym")
    step.add_argument("--device", default="GPU")
    step.add_argument("--inference-precision")
    step.add_argument("--activations-scale-factor", type=float)
    step = steps.add_parser("compare")
    step.add_argument("work", type=Path)
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    work = args.work.expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)
    if args.step == "observations":
        result: Any = {"observations": str(observations(work, args.ticks))}
    elif args.step == "export":
        result = export(work, args.policy.expanduser().resolve(), args.weights)
    elif args.step == "runtime":
        result = runtime(
            work,
            args.weights,
            args.device,
            inference_precision=args.inference_precision,
            activations_scale_factor=args.activations_scale_factor,
        )
    else:
        result = compare(work)
    print(json.dumps(result, indent=1))  # ruff: ignore[print]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
