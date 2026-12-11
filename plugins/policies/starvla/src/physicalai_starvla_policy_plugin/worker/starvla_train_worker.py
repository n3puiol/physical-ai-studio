# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Run upstream StarVLA training inside the framework's pinned environment.

Runs upstream's SFT or co-training ``main`` with a StarVLA YAML and native OmegaConf
``KEY=VALUE`` overrides, in hosted mode (progress and cancellation through ``ctx``) and as a
``torchrun`` rank (``--all_devices``, see ``starvla_distributed``). The engine checks the config
and pins its paths before starting this worker (``engine/config.py``); ``starvla_patches.finetune``
lists what Physical AI adapts around the run, and ``physicalai_run.json`` is recorded beside the
checkpoint so a later export knows the backbone and dataset.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import starvla_distributed as distributed
import starvla_patches as patches

if TYPE_CHECKING:
    from collections.abc import Sequence


def train(ctx: Any, argv: Sequence[str] | None = None) -> dict[str, str]:
    """Train with a native StarVLA config, preserving its normalization and checkpoint format.

    Returns:
        The output directory and its final checkpoint.
    """
    parser = argparse.ArgumentParser(description="StarVLA training (native OmegaConf KEY=VALUE overrides)")
    parser.add_argument("--config_yaml", required=True, help="Local StarVLA training YAML")
    parser.add_argument(
        "--all_devices",
        action="store_true",
        help="Train on every visible GPU, one data-parallel process per GPU",
    )
    arguments = sys.argv[1:] if argv is None else list(argv)
    args, overrides = parser.parse_known_args(arguments)
    if any("=" not in token for token in overrides):
        parser.error("Overrides must use KEY=VALUE or --KEY=VALUE tokens.")
    rank_directory = os.environ.get(distributed.DISTRIBUTED_DIR_VARIABLE)
    if rank_directory is not None:
        ctx = distributed.RankContext(ctx, Path(rank_directory))
    patches.prepare_upstream()
    run = patches.TrainRun.load(args.config_yaml, overrides)
    result = {"output_dir": str(run.output_dir), "checkpoint": str(run.checkpoint)}
    if args.all_devices and rank_directory is None:
        distributed.train_on_all_gpus(ctx, arguments)
    else:
        with patches.finetune(ctx, run, data_parallel=rank_directory is not None) as native:
            native.main(run.config)
        if rank_directory is not None:  # The supervisor records the run.
            return result
    run.record()
    return result
