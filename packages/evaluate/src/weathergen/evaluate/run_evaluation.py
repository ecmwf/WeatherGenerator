#!/usr/bin/env -S uv run
# /// script
# dependencies = [
#   "weathergen-evaluate",
#   "weathergen-common",
#   "weathergen-metrics",
# ]
# [tool.uv.sources]
# weathergen-evaluate = { path = "../../../../../packages/evaluate" }
# ///

# Standard library
import argparse
import functools
import logging
import sys
from collections import defaultdict
from pathlib import Path

import xarray as xr
from joblib import delayed
from mlflow.client import MlflowClient
from omegaconf import DictConfig, OmegaConf, open_dict

# Local application / package
from weathergen.common.logger import init_loggers
from weathergen.common.paths import _REPO_ROOT
from weathergen.common.platform_env import get_platform_env
from weathergen.evaluate.distributed import chunking
from weathergen.evaluate.distributed.merge import in_window, merge_results, merge_statistics
from weathergen.evaluate.io.csv_reader import CsvReader
from weathergen.evaluate.io.data.io_orchestration import dispatch_parallel, get_num_workers
from weathergen.evaluate.io.merge_reader import WeatherGenMergeReader
from weathergen.evaluate.io.wegen_reader import (
    WeatherGenJsonReader,
    WeatherGenZarrReader,
)
from weathergen.evaluate.plotting.animations import build_animations
from weathergen.evaluate.plotting.colour_ranges import (
    colour_ranges_configured,
    data_colour_ranges,
    merge_colour_ranges,
)
from weathergen.evaluate.plotting.plot_orchestration import plot_evaluation, plot_stream_data
from weathergen.evaluate.plotting.score_maps import plot_score_maps, score_map_ranges
from weathergen.evaluate.scores.init_hour import compute_scores_by_init_hour
from weathergen.evaluate.scores.score_orchestration import (
    MetricResult,
    calc_scores_per_stream,
    metric_list_to_json,
    results_to_dict,
)
from weathergen.evaluate.utils.clim_utils import get_climatology, needs_climatology
from weathergen.evaluate.utils.config_compat import get_plot_score_options, parse_plot_config
from weathergen.evaluate.utils.dict_utils import merge, parse_metric_params
from weathergen.evaluate.utils.mlflow_utils import (
    setup_mlflow_client,
    upload_scores_to_mlflow,
)

_DEFAULT_PLOT_DIR = _REPO_ROOT / "plots"

_logger = logging.getLogger(__name__)
_platform_env = get_platform_env()


#################################################################


def evaluate() -> None:
    """entry point for evaluation script."""
    evaluate_from_args(sys.argv[1:])


def evaluate_from_args(argl: list[str]) -> None:
    """
    Wrapper of evaluate_from_config.

    Parameters
    ----------
    argl:
       List of arguments passed from terminal
    """
    # configure logging
    init_loggers()
    cf, push_metrics = config_from_args(argl)
    evaluate_from_config(cf, setup_mlflow_client() if push_metrics else None)


def config_from_args(argl: list[str]) -> tuple[DictConfig, bool]:
    """The evaluation config of the command line (``evaluate --help``), and whether to push
    the scores to MLflow (``--push-metrics``): the caller sets the client up, once."""
    parser = argparse.ArgumentParser(description="Fast evaluation of WeatherGenerator runs.")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to the configuration yaml file for plotting. e.g. config/plottig_config.yaml",
    )
    parser.add_argument(
        "--push-metrics",
        required=False,
        action="store_true",
        help="(optional) Upload scores to MLFlow.",
    )
    parser.add_argument(
        "--options",
        nargs="+",
        default=[],
        help=(
            "Overwrite individual config options."
            " Individual items should be of the form: parent_obj.nested_obj=value."
            " NOTE: cannot be used for run_ids (use --run-ids instead)."
        ),
    )
    parser.add_argument(
        "--run-ids",
        nargs="+",
        default=None,
        help=(
            "Filter run_ids from the config to only these."
            " E.g. --run-ids wu4wy9os fy6fgscn so67dku1"
        ),
    )

    args = parser.parse_args(argl)
    if args.config:
        config = Path(args.config)
    else:
        _logger.info(
            "No config file provided, using the default template config (please edit accordingly)"
        )
        config = Path(_REPO_ROOT / "config" / "evaluate" / "eval_config.yml")

    cf = OmegaConf.load(config)
    assert isinstance(cf, DictConfig)

    # Disable struct flag so that --options and --run-ids can freely modify keys.
    OmegaConf.set_struct(cf, False)

    if args.options:
        # Filter out any run_ids= items — those must use --run-ids instead.
        cli_items = [item for item in args.options if not item.startswith("run_ids=")]
        if len(cli_items) != len(args.options):
            _logger.warning(
                "run_ids= in --options is not supported (it's a dict, not a list). "
                "Use --run-ids instead. Ignoring run_ids= items."
            )
        if cli_items:
            cli_overwrite = OmegaConf.from_cli(cli_items)
            cf = OmegaConf.merge(cf, cli_overwrite)
            _logger.info(f"Applied --options overwrites: {cli_items}")

    if args.run_ids:
        existing = cf.get("run_ids", {})
        cf.run_ids = {k: existing.get(k, {}) for k in args.run_ids}
        _logger.info(f"Overwritten run_ids to: {args.run_ids}")
    return cf, bool(args.push_metrics)


def get_reader(
    reader_type: str,
    run: dict,
    run_id: str,
    private_paths: dict[str, str],
    region: str | None = None,
    metric: dict[str, object] | None = None,
    readers: dict | None = None,
):
    """The reader of *run*.

    *readers* are the zarr readers built so far in this process, by run id (``run_chunked``
    keeps one dict for all its chunk tasks, an MPI worker one for the tasks it is sent): the
    reader of a run is built once and returned to every later call for the run, so what it
    reads from the rank files (metadata, the rank-sample index, coordinates) is read once.
    The chunk tasks of a run share it: a chunk is a window given to ``_process_stream``,
    not a change of the run config.
    """
    if readers is not None and run_id in readers:
        return readers[run_id]
    if reader_type in ("zarr", "anemoi-target"):
        reader = WeatherGenZarrReader(run, run_id, private_paths)
        if readers is not None:
            readers[run_id] = reader
    elif reader_type == "csv":
        reader = CsvReader(run, run_id, private_paths)
    elif reader_type == "json":
        reader = WeatherGenJsonReader(run, run_id, private_paths, region, metric)
    elif reader_type == "merge":
        reader = WeatherGenMergeReader(run, run_id, private_paths)
    elif reader_type == "jsonmerge":
        reader = WeatherGenMergeReader(
            run, run_id, private_paths, region, metric, reader_type="json"
        )
    else:
        raise ValueError(f"Unknown reader type: {reader_type}")
    return reader


def _process_stream(
    run_id: str,
    run: dict,
    stream: str,
    private_paths: dict[str, str],
    global_plotting_opts: dict[str, object],
    regions: list[str],
    metrics: dict[str, object],
    plot_score_options: dict[str, object],
    chunk: dict | None = None,
    collect_colour_ranges: bool = False,
    readers: dict | None = None,
) -> tuple[str, str, dict[str, dict[str, MetricResult]], dict[int, dict], dict[str, xr.Dataset]]:
    """
    Worker function for a single stream of a single run, or for one chunk of it.

    Returns ``(run_id, stream, results, colour_ranges, statistics)`` with
    ``results[region][metric] -> MetricResult``: the scores loaded from the JSON files,
    overridden by the ones computed here, empty when the stream is not scored; with
    *collect_colour_ranges*, the ``data_colour_ranges`` of the plotting samples per
    plotting forecast step loaded here (empty otherwise), from which the chunked run sets
    the colour ranges of the whole (run, stream); and the plots across samples as
    ``{name: Dataset}`` of per-sample quantities of the plotting samples (``plot_data``:
    ``region_means``, ``histogram_counts``), empty when none is requested.

    The data loaded for scoring is the evaluation subset plus, when the colour ranges of
    the maps are wanted (*collect_colour_ranges*, or a serial call that plots), the
    plotting samples over the plotting forecast steps of the window: those are plotted and
    give the colour ranges, and are left out of the scoring.
    Parameters
    ----------

    run_id:
        Run identification string.
    run:
        Configuration dictionary for the given run.
    stream:
        String to be processed
    private_paths:
        List of private paths to be used to retrieve directories
    global_plotting_opts:
        Dictionary containing all common plotting options
    regions:
        List of regions to be processed.
    metrics:
        Dict of metrics to be processed and their parameters.
    plot_score_options:
        Dictionary containing all common score calculation options.
    chunk:
        The call is one chunk of samples × forecast steps of the (run, stream)
        (``distributed.chunking``): ``{"mode": "evaluation" | "plotting", "sample": [...],
        "forecast_step": [...]}``, the window that replaces the config's for the ``mode``
        block (``Reader.check_availability``); the other block is not processed.  A scoring
        chunk computes the ``metrics`` given for all ``regions`` without consulting the JSON
        score files and writes nothing to them; the score maps and videos are left to the
        end of the whole (run, stream).
    collect_colour_ranges:
        Load the plotting samples with the evaluation data and return their colour ranges,
        for the ones the config does not fix: set by ``_run_stream_in_chunks`` on the
        scoring chunks of a stream that is also plotted (a scoring chunk draws nothing).
    readers:
        The readers of this process by run id (``get_reader``): set by whoever runs the
        chunk tasks, so that the tasks of a run share one reader.
    """
    type_ = run.get("type", "zarr")
    reader = get_reader(type_, run, run_id, private_paths, regions, metrics, readers)

    stream_dict = reader.get_stream(stream)
    if not stream_dict:
        _logger.info(f"Stream {stream} not found for run {run_id}. Skipping.")
        return run_id, stream, {}, {}, {}

    # Data plots, score maps and init-hour scores need the data: readers that load it only;
    # a chunk is of one mode only
    reads_data = type_ in ("zarr", "anemoi-target")
    mode = None if chunk is None else chunk["mode"]
    needs_plotting = stream_dict.get("plotting") and reads_data and mode in (None, "plotting")
    needs_scoring = stream_dict.get("evaluation", False) and mode in (None, "evaluation")

    do_score_maps = plot_score_options.get("plot_score_maps", False) and reads_data
    plot_score_init_hour = plot_score_options.get("plot_score_init_hour", False) and reads_data

    # --- Determine scoring state before loading any data ---
    results: dict[str, dict[str, MetricResult]] = {}
    metrics_to_compute: dict = {}
    recomputable_metrics: dict = {}
    if needs_scoring and chunk is not None:
        metrics_to_compute = {r: metrics for r in regions}
    elif needs_scoring:
        results, metrics_to_compute, recomputable_metrics = cached_scores_and_metrics_to_compute(
            reader, stream, regions, metrics, plot_score_options, reads_data
        )

    # --- Load data only when necessary ---
    output_data = None  # the evaluation data, with the plotting samples when wanted
    scoring_data = None  # its evaluation subset
    plotting_data = None  # the plotting samples over the plotting steps of the window
    available_data = None
    if metrics_to_compute and reads_data:
        available_data = reader.check_availability(stream, mode="evaluation", window=chunk)
        score_fsteps = available_data.fsteps
        if chunk is not None and any(m in ("froct", "troct") for m in metrics):
            # A chunk loads the step after its window too, as the next step of its last one:
            # the stream's next evaluation step, as in a serial run (the merge of the chunks
            # keeps the scores of the window only).  With windows of one step every step
            # but the first is loaded twice, so these metrics want windows of several steps.
            steps = reader.check_availability(
                stream, mode="evaluation", window={"sample": chunk["sample"]}
            ).fsteps
            score_fsteps = score_fsteps + steps[steps.index(score_fsteps[-1]) + 1 :][:1]
        load_fsteps = score_fsteps
        load_samples = available_data.samples
        plotting = None
        plot_fsteps: list[int] = []
        if (collect_colour_ranges or needs_plotting) and stream_dict.get("plotting"):
            plotting = reader.check_availability(stream, mode="plotting")
            # the ens dimension is dropped on loading only for an ensemble reduced to
            # [mean] / [std]
            has_ens = list(plotting.ensemble) not in (["mean"], ["std"])
            if not plotting.score_availability or colour_ranges_configured(
                global_plotting_opts.get(stream) or {}, list(plotting.channels), has_ens
            ):
                plotting = None
        if plotting is not None:
            # the plotting samples over the plotting steps of this window, with the
            # evaluation data: their colour ranges are those of the maps
            plot_fsteps = [f for f in plotting.fsteps if chunk is None or f in score_fsteps]
            if plot_fsteps:
                load_samples = sorted(set(load_samples) | set(plotting.samples))
                load_fsteps = sorted(set(score_fsteps) | set(plot_fsteps))
        if available_data.score_availability:
            output_data = reader.get_data(
                stream,
                fsteps=load_fsteps,
                samples=load_samples,
                channels=available_data.channels,
                ensemble=available_data.ensemble,
            )
            _logger.info(f"RUN {run_id} - {stream}: Data loaded successfully.")
            scoring_data = output_data
            if (
                load_samples != available_data.samples
                or load_fsteps != score_fsteps
                or reader.get_utc_hours(stream, "evaluation", "forecast_step")
            ):
                scoring_data = output_data.subset(
                    available_data.samples,
                    reader.substep_labels(stream, score_fsteps, "evaluation"),
                )
                scoring_data = reader.select_valid_hours(scoring_data, stream, "evaluation")
            if plot_fsteps:
                plotting_data = output_data.subset(
                    plotting.samples, reader.substep_labels(stream, plot_fsteps, "plotting")
                )
                plotting_data = reader.select_valid_hours(plotting_data, stream, "plotting")

    # the colour ranges of the plotting samples of this chunk, per plotting forecast step:
    # the chunked run merges them over the chunks (_run_stream_in_chunks)
    colour_ranges: dict[int, dict] = {}
    if collect_colour_ranges and plotting_data is not None:
        # The steps are reduced on threads: numpy releases the GIL and the arrays stay in
        # this process.
        steps = list(plotting_data.target)
        ranges = dispatch_parallel(
            [
                delayed(data_colour_ranges)(
                    {f: plotting_data.target[f]},
                    {f: plotting_data.prediction[f]},
                    [str(c) for c in plotting_data.target[f].channel.values],
                )
                for f in steps
            ],
            n_workers=get_num_workers(max_workers=reader.eval_cfg.get("max_workers")),
            backend="threading",
            desc=(
                f"Colour ranges {run_id} - {stream} of plotting samples {plotting.samples}, "
                f"steps {steps} (sub-steps)"
            ),
        )
        colour_ranges = dict(zip(steps, ranges, strict=True))

    # Field plots: pass pre-loaded data if available, otherwise plot_data loads its own subset
    statistics = {}
    if needs_plotting:
        statistics = plot_stream_data(
            reader,
            stream,
            global_plotting_opts,
            output_data=output_data,
            available_data=reader.check_availability(stream, mode="plotting", window=chunk),
        )

    # Scoring per stream
    computed: dict[str, dict[str, MetricResult]] = {}
    if metrics_to_compute:
        # The climatology is aligned once and shared by both scoring calls.
        climatology = (
            get_climatology(reader, scoring_data.target, stream)
            if scoring_data is not None and needs_climatology(metrics_to_compute)
            else None
        )
        # Per-sample scores plus, for the score maps, the sample-aggregated scores.
        computed = calc_scores_per_stream(
            reader,
            stream,
            list(metrics_to_compute),
            metrics_to_compute,
            output_data=scoring_data,
            climatology=climatology,
            compute_spatial=do_score_maps,
            available_data=available_data,
        )
        if plot_score_init_hour and scoring_data is not None:
            compute_scores_by_init_hour(
                reader, stream, computed, scoring_data, metrics_to_compute, climatology
            )
        write_missing_scores(reader, stream, computed, recomputable_metrics)

    # Score maps and videos need the whole (run, stream): a serial call is the whole, so it
    # draws them here; a chunk is not, so _run_stream_in_chunks draws them after all chunks.
    if chunk is None:
        if do_score_maps and computed:
            plot_score_maps(reader, stream, computed, global_plotting_options=global_plotting_opts)
        if reads_data:
            build_animations(reader, stream, global_plotting_opts, plot_score_options)

    for region, by_metric in computed.items():
        results.setdefault(region, {}).update(by_metric)
    return run_id, stream, results, colour_ranges, statistics


def cached_scores_and_metrics_to_compute(
    reader,
    stream: str,
    regions: list[str],
    metrics: dict[str, object],
    plot_score_options: dict[str, object],
    reads_data: bool,
) -> tuple[dict[str, dict[str, MetricResult]], dict, dict]:
    """What is already in the JSON score files of a scored (run, stream), and what to compute.

    Parameters
    ----------
    reader:
        Reader of the run.
    stream:
        Stream name.
    regions, metrics:
        Regions and ``{metric: parameters}`` requested.
    plot_score_options:
        ``get_plot_score_options(...)``: score maps and init-hour scores need the data, so
        they force a recomputation of every metric.
    reads_data:
        Whether the reader loads data (zarr readers); the two options above are warned
        about and ignored otherwise.

    Returns
    -------
    tuple[dict, dict, dict]
        ``cached[region][metric] -> MetricResult`` (the scores found in the files),
        ``metrics_to_compute[region][metric] -> parameters`` (the missing ones, or all of
        them when the score maps / init-hour scores are requested) and
        ``recomputable_metrics[region][metric] -> parameters`` (the missing ones only: what
        has to be written back).

    Notes
    -----
    A metric that can only come out NaN for the stream is skipped, so that it is neither
    computed, nor written, nor the reason to load the data: ``psd`` of a stream that is
    not gridded (no spherical harmonic transform), and the metrics that need a climatology
    (``needs_climatology``) when the stream has none.
    """
    for option, name in (("plot_score_maps", "score_map"), ("plot_score_init_hour", "init_hour")):
        if plot_score_options.get(option, False) and not reads_data:
            _logger.warning(
                f"RUN {reader.run_id} - {stream}: '{name}' not supported for this run type."
            )
    needs_data = reads_data and (
        plot_score_options.get("plot_score_maps", False)
        or plot_score_options.get("plot_score_init_hour", False)
    )
    skipped = {}
    if reads_data and "psd" in metrics and not reader.is_gridded_data(stream):
        skipped["psd"] = "the stream is not gridded"
    if (
        reads_data
        and needs_climatology({stream: metrics})
        and reader.get_climatology_filename(stream) is None
    ):
        for metric, parameters in metrics.items():
            if needs_climatology({stream: {metric: parameters}}):
                skipped[metric] = "the stream has no climatology"
    for metric, why in skipped.items():
        _logger.warning(f"RUN {reader.run_id} - {stream}: skipping {metric}: {why}.")
    metrics = {m: p for m, p in metrics.items() if m not in skipped}
    stream_loaded_scores, recomputable_metrics = reader.load_scores(stream, regions, metrics)

    # cached scores as MetricResults; the ones computed later override them
    cached: dict[str, dict[str, MetricResult]] = {}
    for region, by_metric in stream_loaded_scores.items():
        for metric, score in by_metric.items():
            cached.setdefault(region, {})[metric] = MetricResult(
                metric, region, stream, reader.run_id, score, curves=score.attrs.pop("curves", None)
            )

    if recomputable_metrics:
        metrics_to_compute = recomputable_metrics
    elif needs_data:
        metrics_to_compute = {r: metrics for r in regions}
    else:
        metrics_to_compute = {}
    return cached, metrics_to_compute, recomputable_metrics


def write_missing_scores(
    reader,
    stream: str,
    computed: dict[str, dict[str, MetricResult]],
    recomputable_metrics: dict,
) -> None:
    """Write to the JSON score files the computed scores that were missing from them.

    The others were recomputed for the score maps / init-hour scores and are the cached
    ones again, so they are not written (and not reported as replaced).
    """
    missing = {
        region: {m: r for m, r in by_metric.items() if m in recomputable_metrics.get(region, {})}
        for region, by_metric in computed.items()
    }
    missing = {region: by_metric for region, by_metric in missing.items() if by_metric}
    if missing:
        metric_list_to_json(reader, stream, missing, list(missing))


def evaluate_from_config(cfg: dict, mlflow_client: MlflowClient | None) -> None:
    """
    Main function that controls evaluation plotting and scoring.
    Parameters
    ----------
    cfg:
        Configuration input stored as dictionary.
    mlflow_client:
        Optional MLFlow client for uploading scores.
    """
    enabled, sample_size, fstep_size = chunking.parse_distributed_config(cfg)
    if enabled:
        run_chunked(cfg, sample_size, fstep_size, mlflow_client)
        return
    tasks = build_stream_tasks(cfg)
    results = [_process_stream(**task) for task in tasks]
    finalise(cfg, *accumulate_stream_results(results), mlflow_client)


def run_chunked(
    cfg: dict,
    sample_size: int | None,
    fstep_size: int | None,
    mlflow_client: MlflowClient | None,
) -> None:
    """``evaluate_from_config`` with every (run, stream) cut into chunks (``distributed``).

    *sample_size* and *fstep_size* are the chunk windows (``parse_distributed_config``).
    The chunk tasks run in this process, ``distributed.workers`` at a time on processes
    (one after the other by default, sharing one reader per run, ``get_reader``); an MPI run
    (``distributed.runner``) hands the same tasks to its workers.
    """
    # distributed.workers chunk tasks at a time, on processes; each keeps its own pool of
    # max_workers threads, so workers x max_workers is what the node should hold.  The
    # readers of this process are shared by the tasks that run in it (not on processes).
    workers = int(cfg.get("distributed", {}).get("workers", 1))
    readers: dict = {}
    run = (
        functools.partial(run_tasks_parallel, n_workers=workers)
        if workers > 1
        else functools.partial(run_tasks, readers=readers)
    )
    stream_results = [
        _run_stream_in_chunks(task, sample_size, fstep_size, run, readers)
        for task in build_stream_tasks(cfg)
    ]
    finalise(cfg, *accumulate_stream_results(stream_results), mlflow_client)
    for reader in readers.values():
        reader.close()


def run_tasks(tasks: list[tuple], readers: dict | None = None) -> list:
    """Call the *tasks* in this process, one after the other; their return values.

    Parameters
    ----------
    tasks : list[tuple]
        ``(function, kwargs, description)`` each (``_run_stream_in_chunks``).
    readers : dict or None
        The readers of this process by run id (``get_reader``); given to a task of a run
        (its kwargs name a ``run_id``), so that the tasks of a run share one reader.

    Returns
    -------
    list
        The return values of the tasks, in order.
    """
    outputs = []
    for fn, kwargs, description in tasks:
        _logger.info(description)
        if readers is not None and "run_id" in kwargs:
            kwargs = kwargs | {"readers": readers}
        outputs.append(fn(**kwargs))
    return outputs


def run_tasks_parallel(tasks: list[tuple], n_workers: int) -> list:
    """``run_tasks`` with the *tasks* of a batch run *n_workers* at a time, on processes
    (``distributed.workers`` of a chunked run in one process); their return values, in order.
    The MPI run hands the same batches to its ranks instead."""
    if n_workers <= 1 or len(tasks) <= 1:
        return run_tasks(tasks)
    for _, _, description in tasks:
        _logger.info(description)
    return dispatch_parallel(
        [delayed(fn)(**kwargs) for fn, kwargs, _ in tasks],
        n_workers=min(n_workers, len(tasks)),
        backend="loky",
        desc=f"{len(tasks)} chunk tasks",
    )


def _run_stream_in_chunks(
    task: dict,
    sample_size: int | None,
    fstep_size: int | None,
    run_tasks=run_tasks,
    readers: dict | None = None,
) -> tuple[str, str, dict[str, dict[str, MetricResult]], dict, dict[str, xr.Dataset]]:
    """``_process_stream`` of one (run, stream), as batches of chunk tasks.

    A task is ``(function, kwargs, description)``, the description being its log line for
    whoever runs it.  The tasks of a batch are independent of each other and *run_tasks*
    runs them and returns their return values in order: in this process by default, on the
    workers of an MPI run (``distributed.runner``).  *readers* are the readers of this
    process by run id (``get_reader``): the tasks that run in this process use the reader
    built here; on the MPI master, whose tasks run elsewhere, there are none.

    Scoring chunk tasks first (their results merged, the missing scores written), then the
    plotting chunk tasks with the colour ranges of the whole (run, stream) (their data
    statistics merged), then
    ``finish_stream``: the score maps, one scoring window at a time with the colour ranges
    of the whole stream, and last the videos.  A run whose reader does not load data has
    nothing to chunk and goes through ``_process_stream`` as it is.

    The colour ranges are those of the plotting samples over the plotting forecast steps,
    as in a serial run: loaded by the scoring chunks with their evaluation data when the
    stream is scored here (returned by the scoring chunk tasks), else loaded chunk by chunk
    (``chunk_colour_ranges``); a range the config fixes is never computed.
    """
    run_id, run, stream = task["run_id"], task["run"], task["stream"]
    type_ = run.get("type", "zarr")
    whole = f"RUN {run_id} - {stream}: the whole stream in one task (nothing to chunk)"
    if type_ not in ("zarr", "anemoi-target"):
        return run_tasks([(_process_stream, task, whole)])[0]
    reader = get_reader(
        type_, run, run_id, task["private_paths"], task["regions"], task["metrics"], readers
    )
    stream_cfg = reader.get_stream(stream)
    if not stream_cfg:
        return run_tasks([(_process_stream, task, whole)])[0]
    plot_score_options = dict(task["plot_score_options"])

    results: dict[str, dict[str, MetricResult]] = {}
    computed: dict[str, dict[str, MetricResult]] = {}
    score_windows: list[list[int]] = []  # the forecast steps (sub-steps) of each scoring chunk
    chunk_ranges: list[dict[int, dict]] = []  # colour ranges per scoring chunk, per step
    statistics: dict = {}  # the data statistics of the plotting samples, merged over the chunks
    if stream_cfg.get("evaluation"):
        available = reader.check_availability(stream, mode="evaluation")
        task = task | {"plot_score_options": plot_score_options}
        results, metrics_to_compute, recomputable_metrics = cached_scores_and_metrics_to_compute(
            reader, stream, task["regions"], task["metrics"], plot_score_options, True
        )
        if metrics_to_compute:
            if reader.get_utc_hours(stream, "evaluation", "forecast_step") and (
                plot_score_options.get("plot_score_maps", False)
                or plot_score_options.get("plot_score_init_hour", False)
                or any(m in ("psd", "qq_analysis", "rank_histogram") for m in task["metrics"])
            ):
                # the samples may differ between the forecast steps, and the merge of these
                # over chunks of samples weighs all the steps of a chunk alike
                sample_size_scoring = None
            else:
                sample_size_scoring = sample_size
            tasks = chunking.build_scoring_chunk_tasks(
                task,
                available.samples,
                available.fsteps,
                metrics_to_compute,
                sample_size_scoring,
                fstep_size,
            )
            collect = bool(stream_cfg.get("plotting"))
            outputs = run_tasks(
                [
                    (
                        _process_stream,
                        t | {"collect_colour_ranges": collect},
                        _chunk_description(t, i, len(tasks)),
                    )
                    for i, t in enumerate(tasks)
                ]
            )
            # the chunks are cut in zarr steps; their scores come back labelled by sub-step,
            # and a chunk that loaded the step after its window (froct / troct) scored it too
            score_windows = [
                reader.substep_labels(stream, t["chunk"]["forecast_step"], "evaluation")
                for t in tasks
            ]
            computed = merge_results([o[2] for o in outputs], fsteps=score_windows)
            chunk_ranges = [o[3] for o in outputs]
            write_missing_scores(reader, stream, computed, recomputable_metrics)
            for region, by_metric in computed.items():
                results.setdefault(region, {}).update(by_metric)

    if stream_cfg.get("plotting"):
        available = reader.check_availability(stream, mode="plotting")
        plot_steps = reader.substep_labels(stream, available.fsteps, "plotting")
        colour_ranges = merge_colour_ranges(
            [by_fstep[f] for by_fstep in chunk_ranges for f in plot_steps if f in by_fstep]
        )
        # the ens dimension is dropped on loading only for an ensemble reduced to [mean] / [std]
        has_ens = list(available.ensemble) not in (["mean"], ["std"])
        stream_opts = task["global_plotting_opts"].get(stream) or {}
        if not colour_ranges_configured(stream_opts, available.channels, has_ens, colour_ranges):
            # ranges neither configured nor from the scoring chunks (stream not scored here,
            # or e.g. plotted channels / ensemble members the scoring did not load): those of
            # the plotting subset, one chunk at a time, filling only the missing ones
            data = {"channels": available.channels, "ensemble": available.ensemble}
            plot_ranges = run_tasks(
                [
                    (
                        chunking.chunk_colour_ranges,
                        {"task": task, "run_id": run_id, "samples": s, "fsteps": f} | data,
                        f"RUN {run_id} - {stream}: colour ranges of samples {s}, steps {f}",
                    )
                    for f in chunking.windows(available.fsteps, fstep_size)
                    for s in chunking.windows(available.samples, sample_size)
                ]
            )
            for channel, by_key in merge_colour_ranges(plot_ranges).items():
                for key, value in by_key.items():
                    colour_ranges.setdefault(channel, {}).setdefault(key, value)
        tasks = chunking.build_plotting_chunk_tasks(
            task,
            available.samples,
            available.fsteps,
            available.channels,
            sample_size,
            fstep_size,
            colour_ranges,
        )
        outputs = run_tasks(
            [
                (_process_stream, t, _chunk_description(t, i, len(tasks)))
                for i, t in enumerate(tasks)
            ]
        )
        statistics = merge_statistics([o[4] for o in outputs])

    # The spatial scores of a whole stream are too big for one task (GBs: an MPI message
    # must stay under 2 GiB): the maps are drawn one scoring window at a time, with the
    # colour ranges of the whole stream; the videos are then built from the frames on disk.
    spatial = {
        region: {
            m: r.curve("spatial") for m, r in by_metric.items() if r.curve("spatial") is not None
        }
        for region, by_metric in computed.items()
    }
    if plot_score_options.get("plot_score_maps", False) and any(spatial.values()):
        ranges = score_map_ranges({r: m for r, m in spatial.items() if m})
        run_tasks(
            [
                (
                    finish_stream,
                    task
                    | {
                        "computed": {
                            region: {m: in_window(r, window) for m, r in by_metric.items()}
                            for region, by_metric in computed.items()
                        },
                        "score_ranges": ranges,
                        "animations": False,
                    },
                    f"RUN {run_id} - {stream}: score maps {i + 1}/{len(score_windows)}: "
                    f"forecast steps {window}",
                )
                for i, window in enumerate(score_windows)
            ]
        )
    run_tasks([(finish_stream, task, f"RUN {run_id} - {stream}: videos of the whole stream")])
    return run_id, stream, results, {}, statistics


def finish_stream(
    run_id: str,
    run: dict,
    stream: str,
    private_paths: dict[str, str],
    regions: list[str],
    metrics: dict[str, object],
    global_plotting_opts: dict[str, object],
    plot_score_options: dict[str, object],
    computed: dict[str, dict[str, MetricResult]] | None = None,
    score_ranges: dict | None = None,
    animations: bool = True,
    readers: dict | None = None,
) -> None:
    """Score maps of *computed* (a window of the stream's forecast steps, drawn with the
    colour ranges *score_ranges* of the whole stream) and / or the videos of one (run,
    stream), once all its frames are on disk.

    What a serial ``_process_stream`` call does at its end; here with a reader of its own
    (from *readers*, the readers of this process by run id, when given), so that it can run
    wherever the chunk tasks ran.
    """
    reader = get_reader(
        run.get("type", "zarr"), run, run_id, private_paths, regions, metrics, readers
    )
    if plot_score_options.get("plot_score_maps", False) and computed:
        plot_score_maps(
            reader,
            stream,
            computed,
            global_plotting_options=global_plotting_opts,
            score_ranges=score_ranges,
        )
    if animations:
        build_animations(reader, stream, global_plotting_opts, plot_score_options)


def _chunk_description(task: dict, index: int, count: int) -> str:
    """The log line of a chunk task: which chunk of the (run, stream) it is, and its window.

    Parameters
    ----------
    task : dict
        A chunk task (``build_scoring_chunk_tasks``, ``build_plotting_chunk_tasks``).
    index, count : int
        The task's position among the chunk tasks of its kind, and their number.

    Returns
    -------
    str
        The log line.
    """
    window = task["chunk"]
    kind = "scoring" if window["mode"] == "evaluation" else "plotting"
    return (
        f"RUN {task['run_id']} - {task['stream']}: {kind} chunk {index + 1}/{count}: "
        f"samples {list(window['sample'])}, forecast steps {list(window['forecast_step'])}"
    )


def build_stream_tasks(cfg: dict) -> list[dict]:
    """Parse the config and build one ``_process_stream`` task per (run, stream).

    Readers are not built here; ``_process_stream`` builds its own.

    Parameters
    ----------
    cfg:
        Configuration input stored as dictionary; its metrics and plot options are
        normalised in place.

    Returns
    -------
    list[dict]
        The keyword arguments of ``_process_stream``, one dict per (run, stream).
    """
    with open_dict(cfg):
        cfg.evaluation.metrics = parse_metric_params(cfg.evaluation.metrics)
    runs = cfg.run_ids
    _logger.info(f"Detected {len(runs)} runs")
    private_paths = cfg.get("private_paths")
    metrics = cfg.evaluation.metrics

    # backward-compatibility with old way of specifying plotting options (bools) instead of lists:
    # TODO: remove this in a few weeks once all users moved to the new style.
    with open_dict(cfg):
        parse_plot_config(cfg)

    plot_score_options = get_plot_score_options(cfg.evaluation)

    global_plotting_opts = cfg.get("global_plotting_options", {})
    default_streams = cfg.get("default_streams", {})
    max_workers = cfg.get("max_workers")  # global hard cap for parallel workers

    tasks = []
    for run_id, run in runs.items():
        if "streams" not in run:
            run["streams"] = default_streams

        # Propagate top-level max_workers into each run dict so that readers
        # and orchestration code can pick it up via eval_cfg.get("max_workers").
        if max_workers is not None and "max_workers" not in run:
            run["max_workers"] = max_workers

        for stream in run.get("streams", {}):
            # a stream's own regions win over the default of the evaluation section
            regions = run["streams"][stream].get(
                "regions", cfg.evaluation.get("regions", ["global"])
            )
            tasks.append(
                {
                    "run_id": run_id,
                    "run": run,
                    "stream": stream,
                    "private_paths": private_paths,
                    "global_plotting_opts": global_plotting_opts,
                    "regions": regions,
                    "metrics": metrics,
                    "plot_score_options": plot_score_options,
                }
            )
    return tasks


def accumulate_stream_results(
    stream_results: list[tuple[str, str, dict[str, dict[str, MetricResult]], dict, object]],
) -> tuple[dict, dict, dict]:
    """Nest the ``_process_stream`` results of all (run, stream) for the cross-run steps.

    Parameters
    ----------
    stream_results:
        ``(run_id, stream, results[region][metric] -> MetricResult, colour_ranges,
        statistics)`` per (run, stream), as ``_process_stream`` returns them.

    Returns
    -------
    tuple[dict, dict, dict]
        ``scores_dict[metric][region][stream][run_id] -> MetricResult.score``,
        ``curves`` with the same nesting for ``MetricResult.curves``, and
        ``statistics[name][stream][run_id] -> Dataset`` for the data statistics.
    """
    scores_dict = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    curves: dict = {}
    statistics: dict = {}
    for run_id, stream, results, _colour_ranges, stream_statistics in stream_results:
        for metric, regions_dict in results_to_dict(results, "score").items():
            for region, streams_dict in regions_dict.items():
                for stream_key, runs_dict in streams_dict.items():
                    scores_dict[metric][region][stream_key].update(runs_dict)
        merge(curves, results_to_dict(results, "curves"))
        for name, dataset in stream_statistics.items():
            statistics.setdefault(name, {}).setdefault(stream, {})[run_id] = dataset
    return scores_dict, curves, statistics


def finalise(
    cfg: dict,
    scores_dict: dict,
    curves: dict,
    statistics: dict,
    mlflow_client: MlflowClient | None,
) -> None:
    """Steps across runs, once all (run, stream) are done: MLflow upload, score plots and
    the plots across samples.

    Parameters
    ----------
    cfg:
        Configuration input stored as dictionary.
    scores_dict, curves, statistics:
        Output of ``accumulate_stream_results``.
    mlflow_client:
        Optional MLFlow client for uploading scores.
    """
    runs = cfg.run_ids
    private_paths = cfg.get("private_paths")
    summary_dir = Path(cfg.evaluation.get("summary_dir", _DEFAULT_PLOT_DIR))

    # MLFlow logging
    if mlflow_client:
        upload_scores_to_mlflow(mlflow_client, runs, scores_dict, private_paths)

    # verification plots and plots across samples, across runs
    if scores_dict or statistics:
        plot_evaluation(cfg, scores_dict, curves, statistics, summary_dir)


if __name__ == "__main__":
    evaluate()
