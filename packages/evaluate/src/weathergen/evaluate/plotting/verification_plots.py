# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Plots of the scores comparing all runs: lead time, ratio, heat map, score card, bar, Q-Q, PSD,
by init hour.

They are drawn from the scores (``MetricResult``) of all runs, once all runs are evaluated.
The drawing itself is done by ``LinePlots``, ``BarPlots``, ``ScoreCards`` and
``QuantilePlots``.
"""

import logging
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from joblib import delayed

from weathergen.evaluate.io.data.io_orchestration import dispatch_parallel, get_num_workers
from weathergen.evaluate.plotting.bar_plots import BarPlots
from weathergen.evaluate.plotting.line_plots import LinePlots
from weathergen.evaluate.plotting.pdf_merge import merge_pdf_subdirectories
from weathergen.evaluate.plotting.plot_utils import (
    PlotSubdir,
    _assign_time_coord,
    apply_font_settings,
    collect_channels,
    collect_streams,
    create_filename,
)
from weathergen.evaluate.plotting.quantile_plots import QuantilePlots
from weathergen.evaluate.plotting.score_cards import ScoreCards

_logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Score plots across runs
# ---------------------------------------------------------------------------


def plot_scores(cfg: dict, scores_dict: dict, curves: dict, summary_dir: Path) -> None:
    """Plot the scores of all runs: one figure per ``score_plots`` entry, metric and region.

    Parameters
    ----------
    cfg : dict
        Configuration dictionary.
    scores_dict : dict
        ``scores_dict[metric][region][stream][run_id] -> DataArray`` (``MetricResult.score``).
    curves : dict
        Same nesting with the ``MetricResult.curves``: ``by_init_hour`` for the init-hour
        plots, the spectra of ``psd`` and the quantiles of ``qq_analysis``.
    summary_dir : Path
        Directory to write plots to.
    """
    runs = cfg.run_ids
    metrics = cfg.evaluation.metrics
    print_summary = cfg.evaluation.get("print_summary", False)
    # image_format / dpi_val etc. live at the top level of the config,
    # not under a "global_plotting_options" sub-key.
    plt_opt = cfg.get("global_plotting_options", cfg)
    eval_opt = cfg.get("evaluation", {})

    plot_cfg = {
        "image_format": plt_opt.get("image_format", "png"),
        "dpi_val": plt_opt.get("dpi_val", 300),
        "fig_size": plt_opt.get("fig_size", (8, 10)),
        "log_scale": eval_opt.get("log_scale", False),
        "add_grid": eval_opt.get("add_grid", False),
        "plot_ensemble": eval_opt.get("plot_ensemble", False),
        "baseline": eval_opt.get("baseline", None),
        "font_size": plt_opt.get("font_size"),
        "font_type": plt_opt.get("font_type"),
    }

    apply_font_settings(plot_cfg)
    # Prefix the output directory with a run_ids identifier so that
    # different evaluation configs can coexist in the same base directory.
    run_ids_str = "_".join(sorted(runs.keys()))
    output_basedir = summary_dir / run_ids_str

    plotter = LinePlots(plot_cfg, output_basedir)
    sc_plotter = ScoreCards(plot_cfg, output_basedir)
    br_plotter = BarPlots(plot_cfg, output_basedir)
    quantile_plotter = QuantilePlots(plot_cfg, output_basedir)

    # Resolve which summary plots to produce: prefer new-style score_plots list,
    # fall back to old-style individual booleans.
    score_plots_list = eval_opt.get("score_plots", [])
    _sp = set(score_plots_list)
    do_metric_plots = "metric_plots" in _sp
    do_ratio = "ratio" in _sp or eval_opt.get("ratio_plots", False)
    do_heatmap = "heatmap" in _sp or eval_opt.get("heat_maps", False)
    do_scorecard = "scorecard" in _sp or eval_opt.get("score_cards", False)
    do_bar = "bar" in _sp or eval_opt.get("bar_plots", False)
    # by-init-hour scores are only computed when init_hour is requested (_process_stream)
    do_init_hour = any(
        "by_init_hour" in ds
        for by_region in curves.values()
        for by_stream in by_region.values()
        for by_run in by_stream.values()
        for ds in by_run.values()
    )
    # Drawn with raw matplotlib: own directory and dpi default until it goes through LinePlots.
    init_hour_dir = summary_dir / "_".join(runs) / "score_by_init_hour"
    init_hour_dpi = plt_opt.get("dpi_val", 150)
    # the by-init-hour and PSD figures (one per channel and step) are drawn in a loky pool
    n_workers = get_num_workers(check_process_headroom=True, max_workers=cfg.get("max_workers"))
    init_hour_calls = []

    # Map each resolved plot option to the subdir(s) it produces, so PDF merging
    # can reuse the same flags without re-deriving them from eval_opt.
    plot_option_subdirs = {
        "metric_plots": [
            PlotSubdir.line_plots,
            PlotSubdir.psd,
            PlotSubdir.qq_analysis,
            PlotSubdir.rank_histogram,
        ],
        "ratio": [PlotSubdir.ratio_plots],
        "heatmap": [PlotSubdir.heat_maps],
        "scorecard": [PlotSubdir.score_cards],
        "bar": [PlotSubdir.bar_plots],
    }
    enabled_opts = {
        "metric_plots": do_metric_plots,
        "ratio": do_ratio,
        "heatmap": do_heatmap,
        "scorecard": do_scorecard,
        "bar": do_bar,
    }

    for metric in metrics:
        for region in scores_dict[metric].keys():
            # Set metric/region subdirectory for all plotters
            plotter.set_subdir(metric, region)
            sc_plotter.set_subdir(metric, region)
            br_plotter.set_subdir(metric, region)
            quantile_plotter.set_subdir(metric, region)

            # metric_plots draws each metric in its standard form: the spectra for psd, the
            # Q-Q plot for qq_analysis, the histogram for rank_histogram, and score vs lead
            # time for all others.  The three curve metrics get no other score plot.
            if metric == "psd":
                if do_metric_plots:
                    psd_plot_metric_region(
                        metric, region, runs, curves, scores_dict, plotter, n_workers
                    )
                continue
            if metric == "qq_analysis":
                if do_metric_plots:
                    quantile_plot_metric_region(metric, region, runs, curves, quantile_plotter)
                continue
            if metric == "rank_histogram":
                if do_metric_plots:
                    rank_histogram_plot_metric_region(
                        metric, region, runs, curves, plotter, n_workers
                    )
                continue

            if do_metric_plots:
                lead_time_plot_metric_region(
                    metric, region, runs, scores_dict, plotter, print_summary
                )
            if do_ratio:
                ratio_plot_metric_region(metric, region, runs, scores_dict, plotter, print_summary)
            if do_heatmap:
                heat_maps_metric_region(metric, region, runs, scores_dict, plotter)
            if do_scorecard:
                score_card_metric_region(metric, region, runs, scores_dict, sc_plotter)
            if do_bar:
                bar_plot_metric_region(metric, region, runs, scores_dict, br_plotter)
            if do_init_hour and region in curves.get(metric, {}):
                # the by_init_hour curves of this metric and region only: a loky task gets
                # its arguments pickled, and the curves hold the score maps (``spatial``) too
                by_init_hour = {
                    stream: {
                        run_id: ds[["by_init_hour"]]
                        for run_id, ds in by_run.items()
                        if "by_init_hour" in ds
                    }
                    for stream, by_run in curves[metric][region].items()
                }
                init_hour_calls.append(
                    delayed(init_hour_metric_region)(
                        metric,
                        region,
                        runs,
                        {metric: {region: by_init_hour}},
                        plot_cfg["image_format"],
                        init_hour_dpi,
                        init_hour_dir,
                    )
                )

    if init_hour_calls:
        dispatch_parallel(
            init_hour_calls, n_workers=n_workers, backend="loky", desc="Scores by init hour"
        )
        _logger.info(f"Scores by initialisation hour plots saved to {init_hour_dir}.")

    # Merge individual PDFs into combined documents for easier browsing
    if plot_cfg["image_format"] == "pdf":
        enabled_subdirs = [
            subdir
            for opt, subdirs in plot_option_subdirs.items()
            if enabled_opts[opt]
            for subdir in subdirs
        ]
        merge_pdf_subdirectories(output_basedir, run_ids=list(runs.keys()), subdirs=enabled_subdirs)


# ---------------------------------------------------------------------------
# Drivers: one (metric, region) with all runs on the figure
# ---------------------------------------------------------------------------


def lead_time_plot_metric_region(
    metric: str,
    region: str,
    runs: dict,
    scores_dict: dict,
    plotter: object,
    print_summary: bool,
) -> None:
    """Plot data for all streams and channels for a given metric and region.

    Parameters
    ----------
    metric: str
        String specifying the metric to plot
    region: str
        String specifying the region to plot
    runs: dict
        Dictionary containing the config for all runs
    scores_dict : dict
        The dictionary containing all computed metrics.
    plotter:
        Plotter object to handle the plotting part
    print_summary: bool
        Option to print plot values to screen

    """
    streams_set = collect_streams(runs)
    channels_set = collect_channels(scores_dict, metric, region, runs)

    for stream in streams_set:
        for ch in channels_set:
            selected_data, labels, run_ids, colors = [], [], [], []

            for run_id, data in scores_dict[metric][region].get(stream, {}).items():
                # skip if channel is missing or contains NaN
                if ch not in np.atleast_1d(data.channel.values) or data.isnull().all():
                    continue

                selected_data.append(data.sel(channel=ch))
                label = runs[run_id].get("label", run_id)
                if label != run_id:
                    label = f"{run_id} - {label}"
                labels.append(label)
                run_ids.append(run_id)
                colors.append(runs[run_id].get("color", None))

            if selected_data:
                _logger.info(f"Creating plot for {metric} - {region} - {stream} - {ch}.")

                name = create_filename(
                    prefix=[metric, region], middle=sorted(set(run_ids)), suffix=[stream, ch]
                )

                selected_data, time_dim = _assign_time_coord(selected_data)

                title = f"{metric.upper()} | {stream} | {ch}"

                ref_line_dict = {"ssr_adj": 1.0}
                line = ref_line_dict.get(metric)

                plotter.plot(
                    selected_data,
                    labels,
                    tag=name,
                    x_dim=time_dim,
                    y_dim=metric,
                    print_summary=print_summary,
                    title=title,
                    colors=colors,
                    line=line,
                )


def ratio_plot_metric_region(
    metric: str,
    region: str,
    runs: dict,
    scores_dict: dict,
    plotter: object,
    print_summary: bool,
) -> None:
    """Plot ratio data for all streams and channels for a given metric and region.

    Parameters
    ----------
    metric: str
        String specifying the metric to plot
    region: str
        String specifying the region to plot
    runs: dict
        Dictionary containing the config for all runs
    scores_dict : dict
        The dictionary containing all computed metrics.
    plotter:
        Plotter object to handle the plotting part
    print_summary: bool
        Option to print plot values to screen

    """
    streams_set = collect_streams(runs)

    for stream in streams_set:
        selected_data = []
        labels = []
        run_ids = []
        colors = []
        for run_id, run_data in runs.items():
            data = scores_dict.get(metric, {}).get(region, {}).get(stream, {}).get(run_id)
            if data is None or data.isnull().all():
                continue
            selected_data.append(data)
            label = run_data.get("label", run_id)
            if label != run_id:
                label = f"{run_id} - {label}"
            labels.append(label)
            run_ids.append(run_id)
            colors.append(run_data.get("color", None))

        if len(selected_data) > 0:
            _logger.info(f"Creating ratio plot for {metric} - {stream}")

            name = create_filename(
                prefix=[metric, region], middle=sorted(set(run_ids)), suffix=[stream]
            )
            plotter.ratio_plot(
                data=selected_data,
                run_ids=run_ids,
                labels=labels,
                y_dim=metric,
                tag=name,
                print_summary=print_summary,
                colors=colors,
            )


def heat_maps_metric_region(
    metric: str,
    region: str,
    runs: dict,
    scores_dict: dict,
    plotter: object,
) -> None:
    """Plot heat map data for all streams and channels for a given metric and region.

    Parameters
    ----------
    metric: str
        String specifying the metric to plot
    region: str
        String specifying the region to plot
    runs: dict
        Dictionary containing the config for all runs
    scores_dict : dict
        The dictionary containing all computed metrics.
    plotter:
        Plotter object to handle the plotting part
    print_summary: bool
        Option to print plot values to screen

    """
    streams_set = collect_streams(runs)

    for stream in streams_set:
        selected_data = []
        labels = []
        run_ids = []
        for run_id in runs:
            data = scores_dict.get(metric, {}).get(region, {}).get(stream, {}).get(run_id)
            if data is None or data.isnull().all():
                continue

            selected_data.append(data)
            label = runs[run_id].get("label", run_id)
            if label != run_id:
                label = f"{run_id} - {label}"
            labels.append(label)
            run_ids.append(run_id)

        if len(selected_data) > 0:
            _logger.info(f"Creating heat maps for {metric} - {stream}")
            name = create_filename(
                prefix=[metric, region], middle=sorted(set(run_ids)), suffix=[stream]
            )
            selected_data, time_dim = _assign_time_coord(selected_data)

            plotter.heat_map(
                selected_data,
                labels,
                metric=metric,
                tag=name,
                x_dim=time_dim,
            )


def score_card_metric_region(
    metric: str,
    region: str,
    runs: dict,
    scores_dict: dict,
    sc_plotter: object,
) -> None:
    """
    Create score cards for all streams and channels for a given metric and region.

    Parameters
    ----------
    metric: str
        String specifying the metric to plot
    region: str
        String specifying the region to plot
    runs: dict
        Dictionary containing the config for all runs
    scores_dict : dict
        The dictionary containing all computed metrics.
    sc_plotter:
        Plotter object to handle the plotting part
    """
    streams_set = collect_streams(runs)
    channels_set = collect_channels(scores_dict, metric, region, runs)

    for stream in streams_set:
        selected_data, run_ids = [], []
        for run_id, data in scores_dict[metric][region].get(stream, {}).items():
            if data.isnull().all():
                continue
            selected_data.append(data)
            run_ids.append(run_id)

        if len(selected_data) >= 2:
            _logger.info(f"Creating score cards for {metric} - {region} - {stream}.")
            name = "_".join([metric, region, stream])
            sc_plotter.plot(selected_data, run_ids, metric, channels_set, name)
        elif len(selected_data) == 1:
            _logger.info(
                f"Skipping score card for {metric} - {region} - {stream}: "
                f"only one run available (need at least 2 to compare)."
            )


def bar_plot_metric_region(
    metric: str,
    region: str,
    runs: dict,
    scores_dict: dict,
    br_plotter: object,
) -> None:
    """
    Create bar plots for all streams and run_ids for a given metric and region.

    Parameters
    ----------
    metric: str
        String specifying the metric to plot
    region: str
        String specifying the region to plot
    runs: dict
        Dictionary containing the config for all runs
    scores_dict : dict
        The dictionary containing all computed metrics.
    plotter:
        Plotter object to handle the plotting part
    """
    streams_set = collect_streams(runs)
    channels_set = collect_channels(scores_dict, metric, region, runs)

    for stream in streams_set:
        selected_data, run_ids = [], []

        for run_id, data in scores_dict[metric][region].get(stream, {}).items():
            if data.isnull().all():
                continue
            selected_data.append(data)
            run_ids.append(run_id)

        if selected_data:
            _logger.info(f"Creating bar plots for {metric} - {region} - {stream}.")
            name = "_".join([metric, region, stream])
            br_plotter.plot(selected_data, run_ids, metric, channels_set, name)


def quantile_plot_metric_region(
    metric: str,
    region: str,
    runs: dict,
    curves: dict,
    plotter: object,
) -> None:
    """Q-Q plots of all runs on one figure, per stream, channel and forecast step, from
    the ``curves`` of ``qq_analysis`` (``curves[metric][region][stream][run_id]``: the
    quantiles over ``quantile``, ``forecast_step``, ``channel`` and the other dims, averaged
    over those for the figure).

    Parameters
    ----------
    metric: str
        String specifying the metric to plot
    region: str
        String specifying the region to plot
    runs: dict
        Dictionary containing the config for all runs
    curves: dict
        ``curves[metric][region][stream][run_id] -> Dataset``
    plotter: QuantilePlots
        Plotter object to handle Q-Q plot creation.
    """
    for stream, by_run in curves.get(metric, {}).get(region, {}).items():
        channels = sorted(
            {str(c) for ds in by_run.values() for c in np.atleast_1d(ds.channel.values)}
        )
        fsteps = sorted({int(f) for ds in by_run.values() for f in ds.forecast_step.values})
        for ch in channels:
            for fstep in fsteps:
                qq_datasets, labels, run_ids = [], [], []
                for run_id, ds in by_run.items():
                    if fstep not in ds.forecast_step.values or ch not in np.atleast_1d(
                        ds.channel.values
                    ):
                        continue
                    at = ds.sel(forecast_step=fstep)
                    at = at.sel(channel=ch) if "channel" in at.dims else at
                    extra = [d for d in at.dims if d != "quantile"]
                    at = at.mean(extra) if extra else at
                    qq_dataset = xr.Dataset(
                        {
                            "quantile_levels": (["quantile"], at["quantile"].values),
                            "p_quantiles": (["quantile"], at.p_quantiles.values),
                            "gt_quantiles": (["quantile"], at.gt_quantiles.values),
                            "qq_deviation": (["quantile"], at.qq_deviation.values),
                            "qq_deviation_normalized": (
                                ["quantile"],
                                at.qq_deviation_normalized.values,
                            ),
                            "extreme_low_mse": ([], float(at.extreme_low_mse)),
                            "extreme_high_mse": ([], float(at.extreme_high_mse)),
                        }
                    )
                    qq_dataset.attrs["extreme_percentiles"] = tuple(ds.attrs["extreme_percentiles"])
                    qq_datasets.append(qq_dataset)
                    label = runs[run_id].get("label", run_id)
                    labels.append(label if label == run_id else f"{run_id} - {label}")
                    run_ids.append(run_id)
                if not qq_datasets:
                    continue
                name = create_filename(
                    prefix=[region],
                    middle=sorted(set(run_ids)),
                    suffix=[stream, ch, f"fstep{fstep}"],
                )
                plotter.qq_plot(
                    qq_datasets,
                    labels,
                    tag=name,
                    metric=metric,
                    extreme_percentiles=qq_datasets[0].attrs["extreme_percentiles"],
                )
    _logger.info(f"Q-Q plots saved successfully into: {plotter.out_plot_dir}")


def rank_histogram_plot_metric_region(
    metric: str,
    region: str,
    runs: dict,
    curves: dict,
    plotter: object,
    n_workers: int = 1,
) -> None:
    """Rank histograms of all runs on one figure, per stream, channel and forecast step,
    from the ``curves`` of ``rank_histogram`` (``curves[metric][region][stream][run_id]``:
    ``rank_histogram`` over ``forecast_step``, ``channel`` and ``rank_bin``).  The figures
    are drawn by up to *n_workers* loky workers."""
    calls = []
    for stream, by_run in curves.get(metric, {}).get(region, {}).items():
        channels = sorted(
            {str(c) for ds in by_run.values() for c in np.atleast_1d(ds.channel.values)}
        )
        fsteps = sorted({int(f) for ds in by_run.values() for f in ds.forecast_step.values})
        for ch in channels:
            for fstep in fsteps:
                histograms, labels, run_ids = [], [], []
                for run_id, ds in by_run.items():
                    if fstep not in ds.forecast_step.values or ch not in np.atleast_1d(
                        ds.channel.values
                    ):
                        continue
                    at = ds.sel(forecast_step=fstep)
                    at = at.sel(channel=ch) if "channel" in at.dims else at
                    extra = [d for d in at.rank_histogram.dims if d != "rank_bin"]
                    curve = at.rank_histogram.mean(extra) if extra else at.rank_histogram
                    histograms.append(
                        {"rank_bins": at.rank_bin.values, "rank_histogram": curve.values}
                    )
                    labels.append(runs[run_id].get("label", run_id))
                    run_ids.append(run_id)
                if not histograms:
                    continue
                name = create_filename(
                    prefix=[metric, region],
                    middle=sorted(set(run_ids)),
                    suffix=[stream, ch, f"fstep{fstep}"],
                )
                calls.append(
                    delayed(plotter.rank_histogram_plot)(
                        histograms, labels, tag=name, variable=ch, forecast_step=str(fstep)
                    )
                )
    dispatch_parallel(
        calls, n_workers=n_workers, backend="loky", desc=f"Rank histogram plots {metric}"
    )
    _logger.info(f"Rank histogram plots saved successfully into: {plotter.out_plot_dir_rank}")


def psd_plot_metric_region(
    metric: str,
    region: str,
    runs: dict,
    curves: dict,
    scores_dict: dict,
    plotter: object,
    n_workers: int = 1,
) -> None:
    """Create PSD plots for a given metric and region: one figure per stream, channel and
    forecast step with the spectra of every run (its own target when the runs' targets
    differ, e.g. on different grids; the initialisation-time period of the run's samples in
    the legend), from the ``curves`` of ``psd`` (``curves[metric][region][stream][run_id]``:
    ``psd_target`` / ``psd_prediction`` over ``forecast_step``, ``channel`` and
    ``wavenumber``) and the ``init_times`` of the scores.  The figures are drawn by up to
    *n_workers* loky workers.
    """
    calls = []
    for stream, by_run in curves.get(metric, {}).get(region, {}).items():
        scores = scores_dict.get(metric, {}).get(region, {}).get(stream, {})
        channels = sorted(
            {str(c) for ds in by_run.values() for c in np.atleast_1d(ds.channel.values)}
        )
        fsteps = sorted({int(f) for ds in by_run.values() for f in ds.forecast_step.values})
        for ch in channels:
            for fstep in fsteps:
                psd_datasets, labels, run_ids = [], [], []
                for run_id, ds in by_run.items():
                    if fstep not in ds.forecast_step.values or ch not in np.atleast_1d(
                        ds.channel.values
                    ):
                        continue
                    at = ds.sel(forecast_step=fstep)
                    at = at.sel(channel=ch) if "channel" in at.dims else at
                    psd_datasets.append(
                        {
                            "frequencies": at.wavenumber.values,
                            "psd_target": at.psd_target.values,
                            "psd_prediction": at.psd_prediction.values,
                            "psd_method": ds.attrs.get("psd_method", "sht"),
                        }
                    )
                    label = runs[run_id].get("label", run_id)
                    if run_id in scores:
                        label = _period_label(label, scores[run_id])
                    labels.append(label)
                    run_ids.append(run_id)
                if not psd_datasets:
                    continue
                name = create_filename(
                    prefix=[metric, psd_datasets[0]["psd_method"], region],
                    middle=sorted(set(run_ids)),
                    suffix=[stream, ch, f"fstep{fstep}"],
                )
                calls.append(
                    delayed(plotter.psd_plot)(
                        psd_datasets, labels, tag=name, variable=ch, forecast_step=str(fstep)
                    )
                )
    dispatch_parallel(calls, n_workers=n_workers, backend="loky", desc=f"PSD plots {metric}")
    _logger.info(f"PSD plots saved successfully into: {plotter.out_plot_dir_psd}")


def _period_label(label: str, data: xr.DataArray) -> str:
    """*label* with the initialisation-time period of the scored samples, when known."""
    if "init_times" not in data.coords:
        return label
    times = data.init_times.values.ravel()
    if np.issubdtype(times.dtype, np.integer):
        times = times.astype("datetime64[ns]")  # nanoseconds since the epoch (JSON)
    if not np.issubdtype(times.dtype, np.datetime64):
        return label
    times = times[~np.isnat(times)]
    if times.size == 0:
        return label
    start, end = (np.datetime_as_string(t, unit="D") for t in (times.min(), times.max()))
    return f"{label} [{start}]" if start == end else f"{label} [{start} to {end}]"


def init_hour_metric_region(
    metric: str,
    region: str,
    runs: dict,
    curves: dict,
    image_format: str,
    dpi_val: int,
    out_dir: Path,
) -> None:
    """Plot the score against the initialisation hour of the day, all runs on one figure.

    One figure per stream, channel and forecast step.

    Parameters
    ----------
    metric: str
        String specifying the metric to plot
    region: str
        String specifying the region to plot
    runs: dict
        Dictionary containing the config for all runs
    curves : dict
        ``curves[metric][region][stream][run_id] -> Dataset``; its ``by_init_hour`` has dims
        ``(init_hour, forecast_step, channel[, ens])`` (the ``by_init_hour`` curve).
    image_format : str
        Image format of the figures.
    dpi_val : int
        Resolution of the figures.
    out_dir : Path
        Directory to write the figures to.
    """
    matplotlib.use("Agg")  # a loky worker
    out_dir.mkdir(parents=True, exist_ok=True)

    for stream, by_run in curves[metric][region].items():
        run_dict = {
            run_id: ds["by_init_hour"] for run_id, ds in by_run.items() if "by_init_hour" in ds
        }
        if not run_dict:
            continue

        # forecast steps and channels of all runs (runs may have evaluated different ones)
        fsteps = sorted({int(f) for s in run_dict.values() for f in s.forecast_step.values})
        has_channel = all("channel" in s.dims for s in run_dict.values())
        channels = (
            sorted({str(c) for s in run_dict.values() for c in s.channel.values})
            if has_channel
            else [None]
        )

        _logger.info(
            f"Creating scores-by-init-hour plots for {metric} - {region} - {stream}: "
            f"{len(channels) if has_channel else 'no'} channel(s) x {len(fsteps)} "
            "forecast step(s), one figure each."
        )
        for channel in channels:
            for fstep in fsteps:
                # runs without this channel or step (other channels evaluated) are left out
                plotted = {
                    run_id: fstep_scores
                    for run_id, fstep_scores in run_dict.items()
                    if fstep in fstep_scores.forecast_step.values
                    and (channel is None or channel in fstep_scores.channel.values)
                }
                if not plotted:
                    continue
                plt.figure(figsize=(10, 6), dpi=dpi_val)

                for run_id, fstep_scores in plotted.items():
                    score = fstep_scores.sel(forecast_step=fstep)
                    score_vals = score.sel(channel=channel) if channel is not None else score
                    hours = score_vals.coords["init_hour"].values
                    values = score_vals.values.flatten()
                    run_label = runs[run_id].get("label", run_id)
                    label = f"{run_label} ({run_id})"
                    color = runs[run_id].get("color", None)
                    plt.plot(
                        hours,
                        values,
                        marker="o",
                        linewidth=2,
                        label=label,
                        color=color,
                    )

                ch_label = channel if channel is not None else "all"
                title = (
                    f"{metric.upper()} vs initialisation hour | "
                    f"{ch_label} | fstep {fstep} | {region} | {stream}"
                )
                plt.title(title)
                plt.xlabel("Initialisation hour [UTC]")
                plt.ylabel(metric.upper())
                if hours is not None and len(hours) > 0:
                    plt.xlim(min(hours) - 0.5, max(hours) + 0.5)
                    plt.xticks(sorted(hours))
                plt.grid(True, alpha=0.3)
                plt.legend()
                plt.tight_layout()

                run_ids_str = "_".join(sorted(run_dict.keys()))
                plot_path = (
                    out_dir / f"{metric}_{ch_label}_{region}_{stream}"
                    f"_{run_ids_str}"
                    f"_fstep_{fstep}_by_init_hour.{image_format}"
                )
                plt.savefig(plot_path, bbox_inches="tight")
                plt.close()
