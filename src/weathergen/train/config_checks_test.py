"""
Tests for the up-front config checks, built on config/default_config.yml.

Each test starts from the default config, changes the options it is about, and checks that
`check_training_config` accepts or rejects the result with a message naming the option.
"""

from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from weathergen.train.config_checks import ConfigError, RunContext, check_training_config
from weathergen.train.lr_scheduler import LearningRateScheduler

DEFAULT_CONFIG = Path(__file__).parents[3] / "config" / "default_config.yml"


def make_context(overrides: dict | None = None, world_size: int = 1) -> RunContext:
    """RunContext for the default config merged with overrides, one sample per batch."""
    cf = OmegaConf.merge(OmegaConf.load(DEFAULT_CONFIG), overrides or {})
    return RunContext(cf, cf.training_config, world_size, batch_size_per_gpu=1)


def problems_of(ctx: RunContext) -> str:
    """The message of the ConfigError for ctx, or an empty string if all checks pass."""
    try:
        check_training_config(ctx)
    except ConfigError as e:
        return str(e)
    return ""


@pytest.mark.parametrize("world_size", [1, 4, 64])
def test_default_config_passes(world_size):
    assert problems_of(make_context(world_size=world_size)) == ""


def test_warmup_longer_than_short_run():
    ctx = make_context({"training_config": {"num_mini_epochs": 1, "samples_per_mini_epoch": 64}})
    message = problems_of(ctx)
    assert "num_steps_warmup (512) + num_steps_cooldown (512)" in message
    assert "the 64 optimizer steps of the run" in message


def test_world_size_shortens_the_run():
    message = problems_of(make_context(world_size=256))
    assert "the 512 optimizer steps of the run (num_mini_epochs 32 x 16 steps" in message


def test_all_problems_reported_together():
    ctx = make_context(
        {
            "train_logging": {"metrics": 0},
            "training_config": {"num_mini_epochs": 1, "samples_per_mini_epoch": 64},
        }
    )
    message = problems_of(ctx)
    assert "train_logging.metrics must be a positive integer, got 0." in message
    assert "num_steps_warmup" in message


def test_unsupported_cooldown_policy_with_cooldown_steps():
    lr = {"policy_cooldown": "cosine", "num_steps_cooldown": 8}
    message = problems_of(make_context({"training_config": {"learning_rate_scheduling": lr}}))
    assert "policy_cooldown must be one of ('linear',)" in message


def test_unsupported_cooldown_policy_without_cooldown_steps():
    lr = {"policy_cooldown": "cosine", "num_steps_cooldown": 0}
    assert problems_of(make_context({"training_config": {"learning_rate_scheduling": lr}})) == ""


def test_scheduler_rejects_what_the_check_rejects():
    lr_cfg = make_context().training_cfg.learning_rate_scheduling
    optimizer = torch.optim.SGD(torch.nn.Linear(2, 1).parameters(), lr=1e-3)
    with pytest.raises(ValueError, match="num_steps_warmup"):
        LearningRateScheduler(optimizer, 1, 1, 0, 64, lr_cfg)
