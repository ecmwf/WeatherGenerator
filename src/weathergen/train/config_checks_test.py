"""
Tests for the config checks, built on config/default_config.yml.

Each test starts from the default config, changes the options it is about, and checks that
`training_config_problems` accepts or rejects the result with a message naming the option.
"""

import subprocess
import sys
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from weathergen.train import config_checks
from weathergen.train.config_checks import training_config_problems
from weathergen.train.lr_scheduler import LearningRateScheduler

DEFAULT_CONFIG = Path(__file__).parents[3] / "config" / "default_config.yml"


def problems_of(overrides: dict | None = None, world_size: int = 1) -> str:
    """The problems found in the default config merged with overrides, one per line."""
    cf = OmegaConf.merge(OmegaConf.load(DEFAULT_CONFIG), overrides or {})
    return "\n".join(training_config_problems(cf, world_size))


@pytest.mark.parametrize("world_size", [1, 4, 64])
def test_default_config_passes(world_size):
    assert problems_of(world_size=world_size) == ""


def test_warmup_longer_than_short_run():
    message = problems_of({"training_config": {"num_mini_epochs": 1, "samples_per_mini_epoch": 64}})
    assert "num_steps_warmup (512) + num_steps_cooldown (512)" in message
    assert "the 64 optimizer steps of the run" in message


def test_world_size_shortens_the_run():
    message = problems_of(world_size=256)
    assert "the 512 optimizer steps of the run (num_mini_epochs 32 x 16 steps" in message


def test_batch_size_shortens_the_run():
    model_input = {"forecasting": {"num_samples": 4}}
    message = problems_of({"training_config": {"model_input": model_input}}, world_size=64)
    assert "// batch size per GPU 4)" in message


def test_all_problems_reported_together():
    message = problems_of(
        {
            "train_logging": {"metrics": 0, "checkpoint": None},
            "training_config": {"num_mini_epochs": 1, "samples_per_mini_epoch": 64},
        }
    )
    assert "train_logging.metrics must be a positive integer, got 0." in message
    assert "train_logging.checkpoint must be a positive integer, got None." in message
    assert "num_steps_warmup" in message


def test_missing_sections_are_reported():
    message = "\n".join(training_config_problems(OmegaConf.create({"training_config": {}}), 1))
    assert "train_logging.terminal must be a positive integer, got None." in message
    assert "training_config.learning_rate_scheduling is missing." in message


def test_unsupported_cooldown_policy_with_cooldown_steps():
    lr = {"policy_cooldown": "cosine", "num_steps_cooldown": 8}
    message = problems_of({"training_config": {"learning_rate_scheduling": lr}})
    assert "policy_cooldown must be one of ('linear',)" in message


def test_unsupported_cooldown_policy_without_cooldown_steps():
    lr = {"policy_cooldown": "cosine", "num_steps_cooldown": 0}
    assert problems_of({"training_config": {"learning_rate_scheduling": lr}}) == ""


def test_scheduler_rejects_what_the_check_rejects():
    lr_cfg = OmegaConf.load(DEFAULT_CONFIG).training_config.learning_rate_scheduling
    optimizer = torch.optim.SGD(torch.nn.Linear(2, 1).parameters(), lr=1e-3)
    with pytest.raises(ValueError, match="num_steps_warmup"):
        LearningRateScheduler(optimizer, 1, 1, 0, 64, lr_cfg)


def test_loads_by_path_without_torch_or_weathergen():
    """Launchers load the file by its path, in an environment with omegaconf only."""
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('checks', {config_checks.__file__!r})\n"
        "spec.loader.exec_module(importlib.util.module_from_spec(spec))\n"
        "print(sorted(m for m in sys.modules if m.split('.')[0] in ('torch', 'weathergen')))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"
