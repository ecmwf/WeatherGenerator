# ruff: noqa: T201

# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""
Regression check of the learning rate and optimizer momentum schedules of the training stages of
sdnbfpve (configs/lr_schedule_sdnbfpve.yml). It complements numerics.py, which covers one step of
the model and the loss, but neither the learning rate scheduler nor the optimizer settings.

For each stage, the optimizer is built by build_optimizer for a dummy parameter and stepped through
the whole schedule by LearningRateScheduler, as in Trainer. The learning rate and beta1 (momentum
for Muon) of every parameter group are recorded at every step. On the baseline code version the
`generate` command stores them, together with the stage configs, in <ref_dir>/lr_schedule/. The
`compare` command recomputes them with the current code from the stored configs and requires them
to be identical: this is CPU arithmetic, so no tolerance is needed.

Not covered: how Trainer derives lr_steps and the batch size (they are given in the config) and
what it does with the optimizer apart from stepping the scheduler.

This runs on CPU in seconds:

    uv run python integration_tests/numerics/lr_schedule.py generate --ref-dir <dir>
    uv run python integration_tests/numerics/lr_schedule.py compare --ref-dir <dir>
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from omegaconf import OmegaConf

from weathergen.train.lr_scheduler import LearningRateScheduler
from weathergen.train.optimizer.utils import build_optimizer

NUMERICS_DIR = Path(__file__).parent
STAGES_CONFIG = NUMERICS_DIR / "configs" / "lr_schedule_sdnbfpve.yml"
BATCH_SIZE_PER_GPU = 1


def compute_schedule(stage) -> dict[str, NDArray[np.float64]]:
    """
    Learning rate and beta1 / momentum of each parameter group at every step of a stage, and after
    the last step (the scheduler then keeps its final value).
    """
    model = torch.nn.Linear(1, 1)  # stands in for the model: only the parameter groups matter
    kappa = stage.world_size_original * BATCH_SIZE_PER_GPU  # as Trainer.get_batch_size_total
    built = build_optimizer(model, stage.optimizer, stage.learning_rate_scheduling, kappa)
    schedulers = [
        LearningRateScheduler(opt, BATCH_SIZE_PER_GPU, stage.world_size, 0, stage.lr_steps, lr_cfg)
        for opt, lr_cfg in zip(built.optimizers, built.lr_cfgs, strict=True)
    ]
    records = {}
    for step in range(stage.lr_steps + 1):
        for name, opt in zip(built.optimizer_names, built.optimizers, strict=True):
            for i, group in enumerate(opt.param_groups):
                beta1 = group["betas"][0] if "betas" in group else group["momentum"]
                records.setdefault(f"{name}.{i}.lr", []).append(group["lr"])
                records.setdefault(f"{name}.{i}.beta1", []).append(beta1)
        if step == stage.lr_steps:
            break
        # as in Trainer.train: optimizer step (a no-op, there are no gradients), then schedule step
        for opt, scheduler in zip(built.optimizers, schedulers, strict=True):
            opt.step()
            scheduler.step()
    return {k: np.array(v, dtype=np.float64) for k, v in records.items()}


def _commit() -> str:
    cmd = ["git", "-C", str(NUMERICS_DIR), "describe", "--always", "--dirty", "--abbrev=40"]
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip() or "unknown"


def generate(ref_dir: Path, overwrite: bool = False) -> None:
    out_dir = ref_dir / "lr_schedule"
    if out_dir.exists() and not overwrite:
        raise FileExistsError(f"{out_dir} exists; pass --overwrite to replace the reference.")
    stages = OmegaConf.load(STAGES_CONFIG)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, stage in stages.items():
        schedule = compute_schedule(stage)
        np.savez(out_dir / f"{name}.npz", **schedule)
        lr, beta1 = schedule["adamw.0.lr"], schedule["adamw.0.beta1"]
        print(
            f"{name}: {stage.lr_steps} steps, lr max {lr.max():.3e}, final {lr[-1]:.3e}, "
            f"beta1 {beta1.min():.4f}..{beta1.max():.4f}"
        )
    meta = {"commit": _commit(), "stages": OmegaConf.to_container(stages, resolve=True)}
    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)


def compare(ref_dir: Path) -> bool:
    """Recompute the schedules from the stored stage configs; True if all are identical."""
    with open(ref_dir / "lr_schedule" / "meta.json") as f:
        stages = OmegaConf.create(json.load(f)["stages"])
    passed = True
    for name, stage in stages.items():
        expected = dict(np.load(ref_dir / "lr_schedule" / f"{name}.npz"))
        actual = compute_schedule(stage)
        problems = []
        if set(actual) != set(expected):
            problems.append(f"recorded series differ: {sorted(actual)} != {sorted(expected)}")
        for key in sorted(set(actual) & set(expected)):
            a, e = actual[key], expected[key]
            if a.shape != e.shape:
                problems.append(f"{key}: {len(a)} steps != {len(e)}")
            elif not np.array_equal(a, e):
                step = int(np.flatnonzero(a != e)[0])
                problems.append(f"{key}: first differs at step {step}: {a[step]!r} != {e[step]!r}")
        print(f"{name}: " + ("PASS" if not problems else "FAIL\n  " + "\n  ".join(problems)))
        passed &= not problems
    return passed


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("command", choices=["generate", "compare"])
    parser.add_argument("--ref-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true", help="replace an existing reference")
    args = parser.parse_args(argv)
    if args.command == "generate":
        generate(args.ref_dir, args.overwrite)
        return 0
    return 0 if compare(args.ref_dir) else 1


if __name__ == "__main__":
    sys.exit(main())
