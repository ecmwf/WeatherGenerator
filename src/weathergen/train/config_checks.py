# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""
Checks of a training run's config, for a launcher to run before it submits the job.

Some combinations of options only fail deep inside a run, after the queue wait, data loading
and model construction: a learning rate warm-up and cool-down longer than the whole run, or a
logging frequency of zero. `training_config_problems` lists every such problem of a merged run
config, so that a launcher can refuse to submit the job and name all options to fix at once.

Launchers load this file by its path into their own environment, since the run's environment
may not exist yet when they submit, so it imports only the standard library and omegaconf.
The learning rate rules live here for the same reason; LearningRateScheduler applies them too,
so the launcher and the run cannot disagree. A new check is a function added to
`TRAINING_CHECKS`, with a test in config_checks_test.py.
"""

from collections.abc import Callable

from omegaconf import DictConfig

WARMUP_POLICIES = ("linear", "cosine")
DECAY_POLICIES = ("linear", "exponential", "cosine", "sqrt", "constant")
COOLDOWN_POLICIES = ("linear",)
PARALLEL_SCALING_POLICIES = ("const", "sqrt", "linear")


def is_positive_int(value) -> bool:
    """True for integers above zero; bools are not accepted as integers."""
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def schedule_problems(lr_cfg, lr_steps: int, lr_steps_origin: str = "") -> list[str]:
    """
    List why LearningRateScheduler cannot run lr_cfg for lr_steps optimizer steps.

    The scheduler raises if this list is not empty. `check_lr_schedule` calls it with an
    estimate of lr_steps, so that a schedule that does not fit fails before the job is
    submitted. lr_steps_origin, if given, is appended to the message about the step budget to
    explain where lr_steps comes from. An empty list means the schedule can run.
    """
    problems = []
    n_warmup = lr_cfg.num_steps_warmup
    n_cooldown = lr_cfg.num_steps_cooldown
    if n_warmup < 0 or n_cooldown < 0:
        problems.append(
            f"num_steps_warmup ({n_warmup}) and num_steps_cooldown ({n_cooldown})"
            " must not be negative."
        )
    if n_warmup + n_cooldown > lr_steps:
        problems.append(
            f"num_steps_warmup ({n_warmup}) + num_steps_cooldown ({n_cooldown}) is more than"
            f" the {lr_steps} optimizer steps of the run{lr_steps_origin}. Lower them or train"
            " for more steps."
        )
    if n_warmup > 0 and lr_cfg.policy_warmup not in WARMUP_POLICIES:
        problems.append(f"policy_warmup must be one of {WARMUP_POLICIES}.")
    if lr_cfg.policy_decay not in DECAY_POLICIES:
        problems.append(f"policy_decay must be one of {DECAY_POLICIES}.")
    if lr_cfg.policy_decay == "cosine" and lr_cfg.policy_warmup != "cosine":
        problems.append("policy_decay 'cosine' requires policy_warmup 'cosine'.")
    if n_cooldown > 0 and lr_cfg.policy_cooldown not in COOLDOWN_POLICIES:
        problems.append(f"policy_cooldown must be one of {COOLDOWN_POLICIES}.")
    if lr_cfg.parallel_scaling_policy not in PARALLEL_SCALING_POLICIES:
        problems.append(f"parallel_scaling_policy must be one of {PARALLEL_SCALING_POLICIES}.")
    if lr_cfg.lr_final_decay < lr_cfg.lr_final:
        problems.append(
            f"lr_final_decay ({lr_cfg.lr_final_decay}) must not be smaller than"
            f" lr_final ({lr_cfg.lr_final})."
        )
    return problems


def check_logging_frequencies(cf: DictConfig, world_size: int) -> list[str]:
    """
    The terminal and metrics logging frequencies and the checkpoint frequency of `_latest`
    are positive numbers of batches.
    """
    problems = []
    train_logging = cf.get("train_logging") or {}
    for key in ("terminal", "metrics", "checkpoint"):
        value = train_logging.get(key)
        if not is_positive_int(value):
            problems.append(f"train_logging.{key} must be a positive integer, got {value!r}.")
    return problems


def batch_size_per_gpu(training_cfg: DictConfig) -> int:
    """Samples per batch on one GPU, counted like the trainer: num_samples of enabled inputs."""
    return sum(
        source.get("num_samples", 1)
        for source in training_cfg.get("model_input", {}).values()
        if source.get("enabled", True)
    )


def estimate_optimizer_steps(training_cfg: DictConfig, world_size: int) -> tuple[int, str]:
    """
    Number of optimizer steps the run takes, from the config alone, and how it was computed.

    Follows the data sampler: each rank gets samples_per_mini_epoch // world_size samples per
    mini-epoch, in whole batches, and at least one batch. The sampler shortens a mini-epoch when
    the date range holds fewer samples, so the real number can be smaller.
    """
    samples = training_cfg.samples_per_mini_epoch
    num_mini_epochs = training_cfg.num_mini_epochs
    batch_size = batch_size_per_gpu(training_cfg)
    steps_per_mini_epoch = max(1, (samples // world_size) // batch_size)
    origin = (
        f" (num_mini_epochs {num_mini_epochs} x {steps_per_mini_epoch} steps per mini-epoch,"
        f" from samples_per_mini_epoch {samples} // world size {world_size}"
        f" // batch size per GPU {batch_size})"
    )
    return num_mini_epochs * steps_per_mini_epoch, origin


def check_lr_schedule(cf: DictConfig, world_size: int) -> list[str]:
    """The learning rate schedule can run for the optimizer steps the run takes."""
    training_cfg = cf.get("training_config") or {}
    lr_cfg = training_cfg.get("learning_rate_scheduling")
    if lr_cfg is None:
        return ["training_config.learning_rate_scheduling is missing."]
    samples = training_cfg.get("samples_per_mini_epoch")
    num_mini_epochs = training_cfg.get("num_mini_epochs")
    if not (is_positive_int(samples) and is_positive_int(num_mini_epochs)):
        return [
            "training_config.samples_per_mini_epoch and num_mini_epochs must be positive"
            f" integers, got {samples!r} and {num_mini_epochs!r}."
        ]
    if batch_size_per_gpu(training_cfg) < 1:
        return ["training_config.model_input must enable at least one input."]
    lr_steps, origin = estimate_optimizer_steps(training_cfg, world_size)
    return [
        f"training_config.learning_rate_scheduling: {problem}"
        for problem in schedule_problems(lr_cfg, lr_steps, origin)
    ]


TRAINING_CHECKS: tuple[Callable[[DictConfig, int], list[str]], ...] = (
    check_logging_frequencies,
    check_lr_schedule,
)


def training_config_problems(cf: DictConfig, world_size: int) -> list[str]:
    """
    Every problem that TRAINING_CHECKS find in the merged config cf of a run on world_size GPUs.

    An empty list means the config passed.
    """
    return [problem for check in TRAINING_CHECKS for problem in check(cf, world_size)]
