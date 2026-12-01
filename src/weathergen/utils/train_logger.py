# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import datetime
import json
import logging
import math
import time
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch

import weathergen.common.config as config

# from weathergen.train.trainer import cfg_keys_to_filter
from weathergen.train.utils import Stage, flatten_dict
from weathergen.utils.distributed import ddp_average, ddp_union_keys
from weathergen.utils.inference_logger import AnalyticsOutputWriter
from weathergen.utils.metrics import get_train_metrics_path, read_metrics_file

_weathergen_timestamp = "weathergen.timestamp"
_weathergen_reltime = "weathergen.reltime"
_weathergen_time = "weathergen.time"

_logger = logging.getLogger(__name__)

RunId = str


@dataclass
class Metrics:
    run_id: RunId
    stage: Stage
    train: pl.DataFrame
    val: pl.DataFrame
    system: pl.DataFrame

    def by_mode(self, s: str) -> pl.DataFrame:
        match s:
            case "train":
                return self.train
            case "val":
                return self.val
            case "system":
                return self.system
            case _:
                raise ValueError(f"Unknown mode {s}. Use 'train', 'val' or 'system'.")


class TrainLogger:
    #######################################
    def __init__(self, cf, path_results: Path) -> None:
        self.cf = cf
        self.path_results = path_results

    def log_metrics(self, stage: Stage, metrics: dict[str, float], step: int | None = None) -> None:
        """
        Log metrics to a file.
        For now, just scalar values are expected. There is no check.
        """
        ## Clean all the metrics to convert to float.
        #  Any other type (numpy etc.) will trigger a serialization error.
        clean_metrics = {
            _weathergen_timestamp: time.time_ns() // 1_000_000,
            _weathergen_time: int(datetime.datetime.now().strftime("%Y%m%d%H%M%S")),
            "stage": stage,
        }
        if step is not None:
            clean_metrics["weathergen.step"] = step
        for key, value in metrics.items():
            v = float(value)
            if math.isnan(v) or math.isinf(v):
                v = str(v)
            clean_metrics[key] = v

        # TODO: performance: we repeatedly open the file for each call. Better for multiprocessing
        # but we can probably do better and rely for example on the logging module.

        metrics_path = get_train_metrics_path(
            base_path=self.path_results, run_id=self.cf.general.run_id
        )
        with open(metrics_path, "ab") as f:
            s = json.dumps(clean_metrics) + "\n"
            f.write(s.encode("utf-8"))

    #######################################
    def add_logs(
        self,
        stage: Stage,
        samples: int,
        losses_all: dict,
        stddev_all: dict,
        avg_loss: list[float] = None,
        lr: float = None,
        elapsed_training_time_seconds: float | None = None,
    ) -> None:
        """
        Log training or validation data.
        """
        metrics: dict[str, float] = dict(num_samples=samples)

        if stage == "train":
            val = np.nan if np.isnan(avg_loss).all() else np.nanmean(avg_loss)
            metrics["loss_avg_mean"] = val
            metrics["learning_rate"] = lr
            metrics["num_samples"] = int(samples)
            if elapsed_training_time_seconds is not None:
                metrics["elapsed_training_time_seconds"] = elapsed_training_time_seconds
                metrics["average_samples_per_second"] = (
                    samples / elapsed_training_time_seconds
                    if elapsed_training_time_seconds > 0
                    else 0
                )

        for key, value in losses_all.items():
            val = np.nan if np.isnan(value).all() else np.nanmean(value)
            metrics[key] = val

        for key, value in stddev_all.items():
            val = np.nan if np.isnan(value).all() else np.nanmean(value)
            metrics[key] = val

        self.log_metrics(stage, metrics)

    #######################################
    @staticmethod
    def read(
        run_id: str,
        model_path: str = None,
        mini_epoch: int | None = None,
        cols_patterns: list[str] | None = None,
    ) -> Metrics:
        """
        Read data for run_id
        """

        # Load config from given model_path if provided, otherwise use path from private config
        if model_path:
            cf = config.load_run_config(run_id=run_id, mini_epoch=mini_epoch, model_path=model_path)
        else:
            cf = config.load_merge_configs(
                private_home=None, from_run_id=run_id, mini_epoch=mini_epoch
            )
        run_id = cf.general.run_id

        result_dir_base = config.get_path_results(cf)

        # define cols for training
        cols1 = [_weathergen_timestamp, "num_samples", "loss_avg_mean", "learning_rate"]
        cols1_patterns = ["loss_avg"] + cols_patterns

        metrics_train = read_metrics(cf, run_id, "train", cols1, cols1_patterns, result_dir_base)

        # define cols for validation
        cols2 = [_weathergen_timestamp, "num_samples"]
        cols2_patterns = ["loss_avg"] + cols_patterns

        metrics_val = read_metrics(cf, run_id, "val", cols2, cols2_patterns, result_dir_base)

        return Metrics(run_id, "train", metrics_train, metrics_val, None)


class ScalarMetricsJSONLWriter(AnalyticsOutputWriter):
    """
    Appends one JSON line per :meth:`write` call, each a flat ``dict[str, float]``.

    This is a thin :class:`AnalyticsOutputWriter` adapter around :meth:`TrainLogger.log_metrics`,
    the append-only metrics file already used for scalar training/validation metrics, so that
    scalar dev metrics - e.g. SSL collapse indicators - follow the same enable-flag +
    rank-0-only contract as the inference-only writers in
    ``weathergen.utils.inference_logger``, without changing how ``CollapseMonitor`` itself
    computes or caches metrics.
    """

    def __init__(
        self,
        cf: config.Config,
        name: str,
        log_fn,
        enabled: bool,
    ) -> None:
        """
        Args:
            log_fn: Callable with the same signature as
                ``TrainLogger.log_metrics(stage, metrics, step=None)``.
        """
        super().__init__(cf, name, enabled)
        self._log_fn = log_fn

    def _write(self, payload: tuple[str, Mapping[str, float]]) -> None:
        stage, metrics = payload
        self._log_fn(stage, metrics)


def read_metrics(
    cf: config.Config,
    run_id: RunId | None,
    stage: Stage | None,
    cols: list[str] | None,
    cols_patterns: list[str] | None,
    results_path: Path,
) -> pl.DataFrame:
    """
    Read metrics for run_id

    stage: stage to load ("train", "val" or empty). If None, all stages are loaded.
    cols: list of columns to load. If None, all columns are loaded.
    run_id: run_id to load. If None, the run_id form the config is used.
    """

    assert cols is None or cols, "cols must be non empty or None"
    if run_id is None:
        run_id = cf.general.run_id
    assert run_id, "run_id must be provided"

    metrics_path = get_train_metrics_path(base_path=results_path, run_id=run_id)
    # TODO: this should be a config option
    df = read_metrics_file(metrics_path)

    if cols_patterns is not None:
        for col_pattern in cols_patterns:
            cols += [col for col in df.columns if col_pattern in col]

    if stage is not None:
        df = df.filter(pl.col("stage") == stage)
    df = df.drop("stage")
    df = clean_df(df, cols)
    return df


def clean_df(df, columns: list[str] | None):
    """
    Selects the required data from the dataframe, and ensures thath all columns are numeric.
    """
    # Convert all string columns to float. type == str they contained nan/inf values
    for k, v in df.schema.items():
        if v == pl.String:
            df = df.with_columns(df[k].cast(pl.Float64).alias(k))

    # Convert timestamp column to date
    df = df.with_columns(
        pl.from_epoch(df[_weathergen_timestamp], time_unit="ms").alias(_weathergen_timestamp)
    )
    df = df.with_columns(
        (df[_weathergen_timestamp] - df[_weathergen_timestamp].min()).alias(_weathergen_reltime)
    )

    if columns:
        columns = list(set(columns))  # remove duplicates
        # Backwards compatibility of "loss_avg_mean" (old) and "loss_avg_0_mean" (new) metric name
        if "loss_avg_mean" not in df.columns:
            idcs = [i for i in range(len(columns)) if columns[i] == "loss_avg_mean"]
            if len(idcs) > 0:
                columns[idcs[0]] = "loss_avg_0_mean"
        df = df.select(columns)
        # Remove all rows where all columns are null
        df = df.filter(~pl.all_horizontal(pl.col(c).is_null() for c in columns))

    return df


def prepare_losses_for_logging(
    loss_hist: list,
    losses_unweighted_hist: list[dict],
    stddev_unweighted_hist: list[dict],
) -> tuple[list, dict, dict]:
    """
    Aggregates across ranks loss and standard deviation data for logging.

    Returns:
        real_loss (list): List of ddp-averaged scaler losses used for backpropagation.
        losses_all (dict): Dictionary mapping each stream name to its
            per-channel loss tensor.
        stddev_all (dict): Dictionary mapping each stream name to its
            per-channel standard deviation tensor.
    """

    real_loss = [ddp_average(loss).item() for loss in loss_hist]

    device = loss_hist[0].device if loss_hist else torch.device("cuda")
    losses = [flatten_dict(d) for d in losses_unweighted_hist]
    stddevs = [{k: v for k, v in flatten_dict(d).items() if v} for d in stddev_unweighted_hist]

    return real_loss, _average_entries(losses, device), _average_entries(stddevs, device)


def _average_entries(hist: list[dict], device: torch.device) -> dict[str, list[float]]:
    """
    Average each entry of each step across ranks. An entry that some rank does not have, e.g. the
    loss of a stream without data there, is NaN, as for spoofed streams. The ranks agree on the
    entries first, since each average is a collective call that all of them have to make.
    """
    averages = defaultdict(list)
    for d, keys in zip(hist, ddp_union_keys([list(d) for d in hist]), strict=True):
        for key in keys:
            value = torch.as_tensor(d.get(key, torch.nan), dtype=torch.float32, device=device)
            averages[key].append(ddp_average(value).item())
    return averages
