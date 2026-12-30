# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Cutting one (run, stream) into chunks of samples × forecast steps.

A chunk task is one ``_process_stream(**task, chunk=window)`` call with ``window`` one chunk
of the stream: ``{"mode": "evaluation" | "plotting", "sample": [...], "forecast_step": [...]}``,
which replaces the ``sample`` / ``forecast_step`` of the config's ``mode`` block
(``Reader.check_availability``); the run config itself is not touched, so every task of a
run can use the same reader.  Scoring chunk tasks cover the stream's ``evaluation`` windows,
plotting chunk tasks its ``plotting`` windows.  The config block::

    distributed:
      enabled: false        # auto | true | false
      chunks:
        forecast_step: 10   # window size, or "all"
        sample: all
"""

import logging

import omegaconf as oc

from weathergen.evaluate import run_evaluation
from weathergen.evaluate.plotting.colour_ranges import configured_colour_range, data_colour_ranges

_logger = logging.getLogger(__name__)


def parse_distributed_config(cfg: dict) -> tuple[bool, int | None, int | None]:
    """``(enabled, sample window, forecast-step window)`` of the ``distributed`` block.

    A window of ``None`` means one chunk along that dimension.  ``enabled: auto`` is
    ``False`` here; an MPI run resolves it to ``True`` when it has more than one rank.
    """
    block = cfg.get("distributed") or {}
    enabled = block.get("enabled", False)
    if enabled == "auto":
        enabled = False
    if not isinstance(enabled, bool):
        raise ValueError(f"distributed.enabled must be auto, true or false, got {enabled!r}.")

    chunks = block.get("chunks") or {}
    sizes = []
    for name in ("sample", "forecast_step"):
        size = chunks.get(name, "all")
        if size in ("all", None):
            sizes.append(None)
        elif isinstance(size, int) and not isinstance(size, bool) and size > 0:
            sizes.append(size)
        else:
            raise ValueError(
                f"distributed.chunks.{name} must be a positive window size or 'all', got {size!r}."
            )
    return bool(enabled), sizes[0], sizes[1]


def windows(values: list, size: int | None) -> list[list]:
    """Consecutive windows of at most *size* of the sorted *values*; one window for ``None``."""
    values = sorted(values)
    if size is None:
        return [values]
    return [values[i : i + size] for i in range(0, len(values), size)]


def build_scoring_chunk_tasks(
    task: dict,
    samples: list[int],
    fsteps: list[int],
    metrics_to_compute: dict[str, dict],
    sample_size: int | None,
    fstep_size: int | None,
) -> list[dict]:
    """The ``_process_stream`` chunk tasks that score one (run, stream).

    Parameters
    ----------
    task:
        The (run, stream) task of ``build_stream_tasks``.
    samples, fsteps:
        The stream's evaluation samples and forecast steps (``check_availability``).
    metrics_to_compute:
        ``{region: {metric: parameters}}`` (``cached_scores_and_metrics_to_compute``).  A
        chunk computes the union of the metrics for all these regions.
    sample_size, fstep_size:
        The chunk windows (``parse_distributed_config``).

    Returns
    -------
    list[dict]
        The tasks, forecast-step-major so that consecutive tasks read the same files.  A
        chunk's ``forecast_step`` is the window it scores; what it loads is decided where
        it loads (``_process_stream``: the step after the window too for ``froct`` /
        ``troct``).
    """
    metrics = {m: p for by_metric in metrics_to_compute.values() for m, p in by_metric.items()}
    return [
        task
        | {
            "regions": list(metrics_to_compute),
            "metrics": metrics,
            "chunk": {
                "mode": "evaluation",
                "sample": list(sample_window),
                "forecast_step": list(window),
            },
        }
        for window in windows(fsteps, fstep_size)
        for sample_window in windows(samples, sample_size)
    ]


def build_plotting_chunk_tasks(
    task: dict,
    samples: list[int],
    fsteps: list[int],
    channels: list[str],
    sample_size: int | None,
    fstep_size: int | None,
    colour_ranges: dict[str, dict] | None = None,
) -> list[dict]:
    """The ``_process_stream`` chunk tasks that draw the field plots of one (run, stream).

    Parameters
    ----------
    task:
        The (run, stream) task of ``build_stream_tasks``.
    samples, fsteps, channels:
        The stream's plotting samples, forecast steps and channels (``check_availability``).
    sample_size, fstep_size:
        The chunk windows (``parse_distributed_config``).
    colour_ranges:
        ``data_colour_ranges`` of the whole (run, stream), per channel.  They go into the
        tasks' plotting options for the stream, where the config has not fixed a range, so
        every chunk draws with the same colour ranges.

    Notes
    -----
    The plots across samples (the across-samples histograms, the timeseries) are computed
    per chunk as per-sample statistics of its window and merged by the chunked run, so a
    chunk's ``data_plots`` are the stream's.
    """
    stream = task["stream"]
    sample_windows = windows(samples, sample_size)
    fstep_windows = windows(fsteps, fstep_size)
    # the colour ranges of the whole (run, stream), under the config's own entries
    global_plotting_opts = oc.OmegaConf.create(
        oc.OmegaConf.to_container(task["global_plotting_opts"], resolve=True)
        if isinstance(task["global_plotting_opts"], oc.DictConfig)
        else task["global_plotting_opts"]
    )
    if colour_ranges:
        # a stream or channel entry whose options are all commented out loads as None
        if not isinstance(global_plotting_opts.get(stream), oc.DictConfig):
            global_plotting_opts[stream] = {}
        stream_opts = global_plotting_opts[stream]
        for channel, by_key in colour_ranges.items():
            for key, value in by_key.items():
                if configured_colour_range(stream_opts, channel, key) is None:
                    if not isinstance(stream_opts.get(channel), oc.DictConfig):
                        stream_opts[channel] = {}
                    stream_opts[channel][key] = value

    return [
        task
        | {
            "global_plotting_opts": global_plotting_opts,
            "chunk": {
                "mode": "plotting",
                "sample": list(sample_window),
                "forecast_step": list(fstep_window),
            },
        }
        for fstep_window in fstep_windows
        for sample_window in sample_windows
    ]


def chunk_colour_ranges(
    task: dict,
    run_id: str,
    samples: list[int],
    fsteps: list[int],
    channels: list[str],
    ensemble: list[str],
    readers: dict | None = None,
) -> dict[str, dict]:
    """``data_colour_ranges`` of one chunk of the *task*'s (run, stream), loaded here.

    A task of ``run_tasks`` like the chunk tasks (``_run_stream_in_chunks``), run wherever
    they run; *run_id* names the run so that whoever runs it hands over its *readers* (the
    readers of that process, see ``run_evaluation.get_reader``).  The reader comes from
    ``run_evaluation.get_reader``: the two modules import each other as modules, not by
    name, since either may be imported first.
    """
    run, stream = task["run"], task["stream"]
    reader = run_evaluation.get_reader(
        run.get("type", "zarr"),
        run,
        run_id,
        task["private_paths"],
        task["regions"],
        task["metrics"],
        readers,
    )
    data = reader.get_data(
        stream, fsteps=fsteps, samples=samples, channels=channels, ensemble=ensemble
    )
    data = reader.select_utc_hours(data, stream, "plotting")
    return data_colour_ranges(data.target, data.prediction, channels) if data.target else {}
