"""
Small test for the Weather Generator.
This test must run on a GPU machine.
It performs a training and inference of the Weather Generator model.

Command:
uv run pytest  ./integration_tests/small1.py
"""

import json
import logging
import math
import os
import shutil
from pathlib import Path

import omegaconf
import pytest

from weathergen.evaluate.run_evaluation import evaluate_from_config
from weathergen.run_train import main
from weathergen.utils.metrics import get_train_metrics_path

logger = logging.getLogger(__name__)

# Read from git the current commit hash and take the first 5 characters:
try:
    from git import Repo

    repo = Repo(search_parent_directories=False)
    commit_hash = repo.head.object.hexsha[:5]
    logger.info(f"Current commit hash: {commit_hash}")
except Exception as e:
    commit_hash = "unknown"
    logger.warning(f"Could not get commit hash: {e}")

WEATHERGEN_HOME = Path(__file__).parent.parent


@pytest.fixture()
def setup(test_run_id):
    logger.info(f"setup fixture with {test_run_id}")
    shutil.rmtree(WEATHERGEN_HOME / "results" / test_run_id, ignore_errors=True)
    shutil.rmtree(WEATHERGEN_HOME / "models" / test_run_id, ignore_errors=True)
    yield
    logger.info("end fixture")


@pytest.mark.parametrize("test_run_id", ["test_small1_" + commit_hash])
def test_train(setup, test_run_id):
    logger.info(f"test_train with run_id {test_run_id} {WEATHERGEN_HOME}")

    main(
        [
            "train",
            f"--base-config={WEATHERGEN_HOME}/integration_tests/small1.yml",
            "--run-id",
            test_run_id,
        ]
    )

    infer(test_run_id)
    evaluate_results(test_run_id)
    assert_missing_metrics_file(test_run_id)
    assert_train_loss_below_threshold(test_run_id)
    assert_val_loss_below_threshold(test_run_id)
    assert_monitoring_metrics(test_run_id)
    logger.info("end test_train")


def infer(run_id):
    logger.info("run inference")
    main(
        [
            "inference",
            "--mini-epoch",
            "0",
            "--from-run-id",
            run_id,
            "--run-id",
            run_id,
            "--config",
            f"{WEATHERGEN_HOME}/integration_tests/small1.yml",
        ]
    )


def evaluate_results(run_id):
    logger.info("run evaluation")
    cfg = omegaconf.OmegaConf.create(
        {
            "global_plotting_options": {
                "image_format": "png",
                "dpi_val": 300,
            },
            "evaluation": {
                "regions": ["global"],
                "metrics": ["rmse", "l1", "mse"],
                "verbose": True,
                "summary_plots": True,
                "summary_dir": "./plots/",
                "print_summary": True,
            },
            "run_ids": {
                run_id: {  # would be nice if this could be done with option
                    "streams": {
                        "ERA5": {
                            "results_base_dir": "./results/",
                            "channels": ["t_850"],  # "all" indicator would be nice
                            "evaluation": {"forecast_steps": "all", "sample": "all"},
                            "plotting": {
                                "sample": [0, 1],
                                "forecast_step": [0],
                                "data_plots": [
                                    {"maps": {"predictions": ["image", "video"]}},
                                    {"histograms": ["image", "video"]},
                                ],
                            },
                        }
                    },
                    "label": "MTM ERA5",
                    "mini_epoch": 0,
                    "rank": 0,
                }
            },
        }
    )
    # Not passing the mlflow client for tests.
    evaluate_from_config(cfg, None)


def load_metrics(run_id):
    """Helper function to load metrics"""
    file_path = get_train_metrics_path(base_path=WEATHERGEN_HOME / "results" / run_id, run_id=run_id)
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Metrics file not found for run_id: {run_id}")
    with open(file_path) as f:
        json_str = f.readlines()
    return json.loads("[" + r"".join([s.replace("\n", ",") for s in json_str])[:-1] + "]")


def assert_missing_metrics_file(run_id):
    """Test that a missing metrics file raises FileNotFoundError."""
    file_path = get_train_metrics_path(base_path=WEATHERGEN_HOME / "results"/ run_id, run_id=run_id)
    assert os.path.exists(file_path), f"Metrics file does not exist for run_id: {run_id}"
    metrics = load_metrics(run_id)
    logger.info(f"Loaded metrics for run_id: {run_id}: {metrics}")
    assert metrics is not None, f"Failed to load metrics for run_id: {run_id}"


def assert_train_loss_below_threshold(run_id):
    """Test that the 'LossPhysical.ERA5.mse.avg' metric is below a threshold."""
    metrics = load_metrics(run_id)
    loss_avg_name = "LossPhysical.ERA5.mse.avg"
    loss_metric = next(
        (
            metric.get(loss_avg_name, None)
            for metric in reversed(metrics)
            if metric.get("stage") == "train"
        ),
        None,
    )
    assert loss_metric is not None, f"'{loss_avg_name}' metric is missing in metrics file"
    # Check that the loss does not explode in a single mini_epoch
    # This is meant to be a quick test, not a convergence test
    target = 0.25
    assert loss_metric < target, (
        f"'{loss_avg_name}' is {loss_metric}, expected to be below {target}"
    )


def assert_val_loss_below_threshold(run_id):
    """Test that the 'LossPhysical.ERA5.mse.avg' metric is below a threshold."""
    metrics = load_metrics(run_id)
    loss_avg_name = "LossPhysical.ERA5.mse.avg"
    loss_metric = next(
        (
            metric.get(loss_avg_name, None)
            for metric in reversed(metrics)
            if metric.get("stage") == "val"
        ),
        None,
    )
    assert loss_metric is not None, f"'{loss_avg_name}' metric is missing in metrics file"
    # Check that the loss does not explode in a single mini_epoch
    # This is meant to be a quick test, not a convergence test
    assert loss_metric < 0.2, f"'{loss_avg_name}' is {loss_metric}, expected to be below 0.2"


MONITOR_TYPES = ["grads", "weights", "updates", "activations", "attention", "adam_state"]


def assert_monitoring_metrics(run_id):
    """Training-time monitoring is wired into the trainer and logs finite values.

    Checks only that each monitor type logged at least one `mon/<type>/` key and that every
    `mon/*` value is finite (the logger writes NaN/inf as strings). Exact keys are not pinned.
    """
    metrics = load_metrics(run_id)
    mon_values = {}
    for record in metrics:
        for key, value in record.items():
            if key.startswith("mon/"):
                mon_values.setdefault(key, []).append(value)
    assert mon_values, f"No 'mon/' metrics logged for run_id: {run_id}"

    for mon_type in MONITOR_TYPES:
        assert any(k.startswith(f"mon/{mon_type}/") for k in mon_values), (
            f"No 'mon/{mon_type}/' metric logged for run_id: {run_id}"
        )

    non_finite = {
        key: value
        for key, values in mon_values.items()
        for value in values
        if isinstance(value, str) or not math.isfinite(value)
    }
    assert not non_finite, f"Non-finite monitoring metrics: {non_finite}"
