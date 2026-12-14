# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""
Checks of the merged run config that run before the trainer loads data or builds the model.

Some combinations of options only fail deep inside a run: a learning rate warm-up and cool-down
longer than the whole run fails after data loading and model construction, and a logging
frequency of zero fails at the first batch. `check_training_config` runs every function in
`TRAINING_CHECKS` when training starts and raises one `ConfigError` that lists all problems, so
such a run stops within seconds and names every option to fix at once.

A check takes a `RunContext` and returns its problems as sentences; an empty list means the
config passed. Rules that belong to one component, such as the learning rate schedule, live next
to that component and are called from here, so the up-front check and the component that would
otherwise fail later cannot disagree. A new check is a function added to `TRAINING_CHECKS`,
with a test in config_checks_test.py.
"""

import dataclasses
from collections.abc import Callable

from weathergen.common.config import Config
from weathergen.train.lr_scheduler import schedule_problems


class ConfigError(ValueError):
    """The run config failed one or more checks."""


@dataclasses.dataclass(frozen=True)
class RunContext:
    """The merged config and the values the trainer derives from it when training starts."""

    cf: Config
    training_cfg: Config
    world_size: int
    batch_size_per_gpu: int


def is_positive_int(value) -> bool:
    """True for integers above zero; bools are not accepted as integers."""
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def check_logging_frequencies(ctx: RunContext) -> list[str]:
    """The terminal and metrics logging frequencies are positive numbers of batches."""
    problems = []
    for key in ("terminal", "metrics"):
        value = ctx.cf.train_logging.get(key)
        if not is_positive_int(value):
            problems.append(f"train_logging.{key} must be a positive integer, got {value!r}.")
    return problems


def estimate_optimizer_steps(ctx: RunContext) -> tuple[int, str]:
    """
    Number of optimizer steps the run takes, from the config alone, and how it was computed.

    Follows the data sampler: each rank gets samples_per_mini_epoch // world_size samples per
    mini-epoch, in whole batches, and at least one batch. The sampler shortens a mini-epoch when
    the date range holds fewer samples, so the real number can be smaller.
    """
    samples = ctx.training_cfg.samples_per_mini_epoch
    num_mini_epochs = ctx.training_cfg.num_mini_epochs
    steps_per_mini_epoch = max(1, (samples // ctx.world_size) // ctx.batch_size_per_gpu)
    origin = (
        f" (num_mini_epochs {num_mini_epochs} x {steps_per_mini_epoch} steps per mini-epoch,"
        f" from samples_per_mini_epoch {samples} // world size {ctx.world_size}"
        f" // batch size per GPU {ctx.batch_size_per_gpu})"
    )
    return num_mini_epochs * steps_per_mini_epoch, origin


def check_lr_schedule(ctx: RunContext) -> list[str]:
    """The learning rate schedule can run for the optimizer steps the run takes."""
    samples = ctx.training_cfg.get("samples_per_mini_epoch")
    num_mini_epochs = ctx.training_cfg.get("num_mini_epochs")
    if not (is_positive_int(samples) and is_positive_int(num_mini_epochs)):
        return [
            "training_config.samples_per_mini_epoch and num_mini_epochs must be positive"
            f" integers, got {samples!r} and {num_mini_epochs!r}."
        ]
    lr_steps, origin = estimate_optimizer_steps(ctx)
    lr_cfg = ctx.training_cfg.learning_rate_scheduling
    return [
        f"training_config.learning_rate_scheduling: {problem}"
        for problem in schedule_problems(lr_cfg, lr_steps, origin)
    ]


TRAINING_CHECKS: tuple[Callable[[RunContext], list[str]], ...] = (
    check_logging_frequencies,
    check_lr_schedule,
)


def check_training_config(ctx: RunContext) -> None:
    """Run all TRAINING_CHECKS and raise one ConfigError listing every problem found."""
    problems = [problem for check in TRAINING_CHECKS for problem in check(ctx)]
    if problems:
        raise ConfigError("The run config has problems:\n" + "\n".join(f"- {p}" for p in problems))
