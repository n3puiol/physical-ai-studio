# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Per-graph output statistics of an OpenVINO FLUX 3 package on one device (float16 overflow probe).

Serves the package in-process with the worker's ``InferenceServer`` (OpenVINO worker interpreter), runs one
action chunk of ``real_weights.py`` observations, and records for every graph call the largest output
magnitude and the number of non-finite values; the first call's outputs are saved so two devices or
precisions can be compared graph by graph::

    python graph_stats.py PACKAGE OBSERVATIONS.npz OUT_PREFIX --device GPU [--precision f32]
        [--activations-scale-factor 8]
    python graph_stats.py --compare A.npz B.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

OV_WORKER = Path(__file__).resolve().parents[2] / "src" / "physicalai_flux3_policy_plugin" / "ov_worker"


def _record(name: str, run: Any, stats: dict[str, Any], first: dict[str, np.ndarray]) -> Any:
    def record(feed: Any) -> Any:
        result = run(feed)
        calls = stats.setdefault(name, {})
        for key, value in result.items():
            array = value.float().numpy()
            entry = calls.setdefault(key, {"calls": 0, "max_abs": 0.0, "non_finite": 0})
            entry["calls"] += 1
            finite = array[np.isfinite(array)]
            entry["max_abs"] = max(entry["max_abs"], float(np.abs(finite).max()) if finite.size else 0.0)
            entry["non_finite"] += int((~np.isfinite(array)).sum())
            first.setdefault(f"{name}/{key}", array)
        return result

    return record


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Serve one chunk and collect statistics.

    Returns:
        Per-graph output statistics.
    """
    sys.path.insert(0, str(OV_WORKER))
    import flux3_ov_infer

    root = next(args.package.rglob("openvino.json")).parent
    sampler = json.loads(next(args.package.rglob("package.json")).read_text(encoding="utf-8"))["sampler"]
    server = flux3_ov_infer.InferenceServer()
    server.load(
        None,
        model_dir=str(root),
        sampler=sampler,  # as the Runtime adapter passes the package's sampler
        device=args.device,
        frame_hw=(256, 256),
        seed=7,
        inference_precision=args.precision,
        activations_scale_factor=args.activations_scale_factor,
    )
    policy = server._policy
    stats: dict[str, Any] = {}
    first: dict[str, np.ndarray] = {}
    dit = policy.dit
    dit._text = _record("dit_text", dit._text, stats, first)
    dit._observation = _record("dit_observation", dit._observation, stats, first)
    dit._step = _record("dit_step", dit._step, stats, first)
    vae = policy.frozen.video_vae
    vae._run = _record("vae_encoder", vae._run, stats, first)
    data = np.load(args.observations)
    actions = []
    for tick in range(int(policy.config.n_action_steps)):
        images = {key: data[key][tick] for key in data.files if key.startswith("images.")}
        result = server.predict(None, images=images, state=data["state"][tick], task=str(data["task"]))
        actions.append(result["action"].reshape(-1))
    np.savez(f"{args.out}.npz", actions=np.stack(actions), **first)
    report = {
        "device": args.device,
        "precision": args.precision,
        "asf": args.activations_scale_factor,
    }
    report["graphs"] = stats
    Path(f"{args.out}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def compare(first: Path, second: Path) -> dict[str, Any]:
    """Compare the saved first-call outputs of two runs.

    Returns:
        Max abs diff, reference scale and cosine per output.
    """
    a, b = np.load(first), np.load(second)
    report = {}
    for key in a.files:
        x, y = a[key].astype(np.float64), b[key].astype(np.float64)
        finite = np.isfinite(x) & np.isfinite(y)
        diff = np.abs(x - y)[finite]
        cosine = float(x[finite] @ y[finite] / max(np.linalg.norm(x[finite]) * np.linalg.norm(y[finite]), 1e-30))
        report[key] = {
            "max_abs_diff": float(diff.max()) if diff.size else None,
            "max_abs_ref": float(np.abs(y[finite]).max()) if finite.any() else None,
            "cosine": round(cosine, 6),
            "non_finite": int((~finite).sum()),
        }
    return report


def main() -> int:
    """Run or compare.

    Returns:
        Process exit status.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("package", type=Path, nargs="?")
    parser.add_argument("observations", type=Path, nargs="?")
    parser.add_argument("out", nargs="?")
    parser.add_argument("--device", default="GPU")
    parser.add_argument("--precision")
    parser.add_argument("--activations-scale-factor", type=float)
    parser.add_argument("--compare", nargs=2, type=Path)
    args = parser.parse_args()
    result = compare(*args.compare) if args.compare else run(args)
    print(json.dumps(result, indent=1))  # ruff: ignore[print]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
