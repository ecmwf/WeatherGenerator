# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Score maps: the spatial scores (the ``spatial`` curve of a ``MetricResult``) of one (run,
stream) as maps.

They are drawn from scores averaged over samples, so from complete (merged) results.
The drawing itself is done by ``Plotter.scatter_plot``; the videos by ``animations``.
"""

import logging
from collections.abc import Mapping
from pathlib import Path

import matplotlib
import omegaconf as oc
import xarray as xr
from joblib import delayed

from weathergen.evaluate.io.data.io_orchestration import dispatch_parallel, get_num_workers
from weathergen.evaluate.io.io_reader import Reader
from weathergen.evaluate.plotting.colour_ranges import common_ranges, data_colour_ranges
from weathergen.evaluate.plotting.plot_utils import apply_font_settings, build_plotter_cfg
from weathergen.evaluate.plotting.plotter import Plotter
from weathergen.evaluate.scores.score_orchestration import MetricResult

_logger = logging.getLogger(__name__)

# Default look of the score maps per kind of metric. Where a metric has a good and a bad
# direction, dark red always means worse.
# errors (>= 0, lower is better): sequential, scale from 0
_ERROR_METRICS = frozenset({"l1", "l2", "mae", "mse", "rmse", "vrmse", "crps", "rps", "seeps"})
# skill scores (higher is better): the same colours reversed
_SKILL_METRICS = frozenset({"acc", "ets", "pss", "nse", "rpss", "psnr"})
# signed or ratio metrics with a reference value: diverging, symmetric around it
_CENTRED_METRICS = {"bias": 0.0, "fbi": 1.0, "ssr": 1.0, "grad_amplitude": 1.0}
_ERROR_COLORMAP = "YlOrRd"
_SKILL_COLORMAP = "YlOrRd_r"
_CENTRED_COLORMAP = "RdBu_r"
_DEFAULT_COLORMAP = "viridis"  # magnitudes without a good/bad direction (spread, activity...)


def score_map_kwargs(
    metric: str, channel: str, data_range: dict, score_map_opts: dict | None = None
) -> dict:
    """Plotting options of one score map: the metric's default look, then the config.

    Parameters
    ----------
    metric, channel : str
        Metric and channel of the map.
    data_range : dict
        ``vmin`` / ``vmax`` of the scores (``score_map_ranges``).
    score_map_opts : dict | None
        The stream's ``score_maps`` entry of the global plotting options.  Plain values
        apply to every score map; an entry named after a metric to that metric, where again
        plain values apply to all its channels and an entry named after a channel (or a glob
        pattern such as ``"q_*"``) to that channel only.  Any map option is accepted
        (``colormap``, ``vmin``, ``vmax``, ``colors``, ``levels``, ``colorbar_scale``,
        ``colorbar_label``...)::

            score_maps:
              colormap: "magma_r"       # every score map of the stream
              rmse:
                vmax: 5                 # rmse, all channels
                2t: {vmin: 0, vmax: 3}  # rmse of 2t

    Returns
    -------
    dict
        ``scatter_plot`` map options; the more specific config entries win.
    """
    vmin, vmax = data_range.get("vmin"), data_range.get("vmax")
    if metric in _CENTRED_METRICS and vmin is not None and vmax is not None:
        centre = _CENTRED_METRICS[metric]
        half = max(abs(vmin - centre), abs(vmax - centre))
        kwargs = {"vmin": centre - half, "vmax": centre + half, "colormap": _CENTRED_COLORMAP}
    elif metric in _ERROR_METRICS:
        lower = 0.0 if vmin is not None and vmin >= 0 else vmin
        kwargs = {"vmin": lower, "vmax": vmax, "colormap": _ERROR_COLORMAP}
    elif metric in _SKILL_METRICS:
        kwargs = {"vmin": vmin, "vmax": vmax, "colormap": _SKILL_COLORMAP}
    else:
        kwargs = {"vmin": vmin, "vmax": vmax, "colormap": _DEFAULT_COLORMAP}
    kwargs["colorbar_label"] = f"{metric} · {channel}"

    opts = score_map_opts or {}
    metric_opts = opts.get(metric)
    metric_opts = metric_opts if isinstance(metric_opts, Mapping) else {}
    kwargs |= {k: v for k, v in opts.items() if not isinstance(v, Mapping)}
    kwargs |= {k: v for k, v in metric_opts.items() if not isinstance(v, Mapping)}
    kwargs |= Plotter._match_glob_kwargs(metric_opts, channel)
    return kwargs


def score_map_ranges(spatial: dict[str, dict[str, xr.DataArray]]) -> dict:
    """Colour range of each (metric, region, channel) over all the forecast steps.

    ``spatial[region][metric]`` are the ``spatial`` curves of the results; the ranges are
    ``{metric: {region: {channel: ...}}}`` as ``common_ranges`` gives them.  Computed from
    the whole (run, stream) so that the maps of all its forecast steps share one scale.
    """
    # the scores are passed as both inputs of common_ranges, which takes targets and predictions
    score_ranges_dict: dict = {}
    for region, by_metric in spatial.items():
        for metric, da in by_metric.items():
            channels = [str(c) for c in da.channel.values]
            ranges = common_ranges(
                data_colour_ranges({0: da}, {0: da}, channels), channels, oc.DictConfig({})
            )
            score_ranges_dict.setdefault(metric, {})[region] = oc.OmegaConf.to_container(ranges)
    return score_ranges_dict


def plot_score_maps(
    reader: Reader,
    stream: str,
    results: dict[str, dict[str, MetricResult]],
    global_plotting_options: dict | None = None,
    score_ranges: dict | None = None,
) -> None:
    """Plot spatial score maps for all regions and forecast steps.

    The videos of the maps are built from them by ``animations.build_animations``.

    Parameters
    ----------
    reader : Reader
        Reader object containing all info about a particular run.
    stream : str
        Stream name to plot score maps for.
    results : dict[str, dict[str, MetricResult]]
        ``results[region][metric] -> MetricResult`` with the ``spatial`` field filled
        (``calc_scores_per_stream(..., compute_spatial=True)``).
    global_plotting_options : dict | None
        Global plotting options. These can be passed to the plotter and can be used to set options.
    score_ranges : dict | None
        ``score_map_ranges`` of the whole (run, stream), when *results* holds only part of its
        forecast steps (a chunk); computed from *results* otherwise.
    """

    if not reader.is_gridded_data(stream):
        _logger.debug(f"RUN {reader.run_id} - {stream}: Skipping score maps (non-gridded data).")
        return

    # {region: {metric: spatial DataArray(ipoint, forecast_step, channel[, ens])}}
    spatial = {
        region: {
            m: r.curve("spatial") for m, r in by_metric.items() if r.curve("spatial") is not None
        }
        for region, by_metric in results.items()
    }
    spatial = {region: by_metric for region, by_metric in spatial.items() if by_metric}
    if not spatial:
        _logger.warning(f"RUN {reader.run_id} - {stream}: No spatial scores. Skipping score maps.")
        return

    map_dir = reader.runplot_dir / "plots" / stream / "score_maps"
    map_dir.mkdir(parents=True, exist_ok=True)
    _logger.info(f"RUN {reader.run_id} - {stream}: Saving score maps to {map_dir}")

    n_plot_workers = get_num_workers(
        check_process_headroom=True,
        max_workers=reader.eval_cfg.get("max_workers", None),
    )

    plotter_cfg = build_plotter_cfg(global_plotting_options)

    output_basedir = str(reader.runplot_dir)
    apply_font_settings(plotter_cfg)
    run_id = reader.run_id

    score_ranges_dict = score_ranges if score_ranges is not None else score_map_ranges(spatial)
    stream_opts = (global_plotting_options or {}).get(stream) or {}
    score_map_opts = stream_opts.get("score_maps") or {}
    if isinstance(score_map_opts, oc.DictConfig):
        score_map_opts = oc.OmegaConf.to_container(score_map_opts, resolve=True)
    # the stream's map projection applies to its score maps too
    if stream_opts.get("map_projection") is not None:
        score_map_opts = {"map_projection": stream_opts["map_projection"], **score_map_opts}

    regions = list(spatial)
    fsteps = sorted(
        {
            int(f)
            for by_metric in spatial.values()
            for da in by_metric.values()
            for f in da.forecast_step.values
        }
    )
    fstep_tasks: list[dict] = []
    for region, by_metric in spatial.items():
        for fstep in fsteps:
            fstep_tasks.append(
                {
                    "plotter_cfg": plotter_cfg,
                    "score_ranges_dict": score_ranges_dict,
                    "score_map_opts": score_map_opts,
                    "output_basedir": output_basedir,
                    "map_dir": str(map_dir),
                    "stream": stream,
                    "region": region,
                    "spatial_scores": {
                        m: da.sel(forecast_step=fstep, drop=True)
                        for m, da in by_metric.items()
                        if fstep in da.forecast_step.values
                    },
                    "fstep": fstep,
                    "run_id": run_id,
                }
            )

    # one task per map: every worker busy whatever the number of steps (a chunk's window)
    plot_tasks = [t for fstep_task in fstep_tasks for t in _score_map_tasks(**fstep_task)]
    _logger.info(
        f"RUN {run_id} - {stream}: Plotting {len(plot_tasks)} score maps "
        f"({len(regions)} region(s) × {len(fsteps)} fstep(s)) "
        f"with up to {n_plot_workers} worker(s)."
    )

    calls = [delayed(_plot_score_map)(**t) for t in plot_tasks]
    dispatch_parallel(calls, n_workers=n_plot_workers, backend="loky", desc=f"Score maps {stream}")


def _score_map_tasks(
    plotter_cfg: dict,
    score_ranges_dict: dict,
    output_basedir: str,
    map_dir: str,
    stream: str,
    region: str,
    spatial_scores: dict[str, xr.DataArray],
    fstep: int,
    run_id: str = "",
    score_map_opts: dict | None = None,
) -> list[dict]:
    """The ``_plot_score_map`` calls of one (region, fstep): one per metric, channel and
    ensemble member, as a list of keyword arguments.

    Parameters
    ----------
    plotter_cfg : dict
        The plotter's config (``Plotter.plotter_cfg``).
    score_ranges_dict : dict
        ``{metric: {region: ranges}}`` colour ranges of the maps (``score_map_ranges``).
    output_basedir, map_dir : str
        The plots' base directory and the score-map directory under it.
    stream, region : str
        Stream and region of the maps.
    spatial_scores : dict[str, xr.DataArray]
        ``spatial_scores[metric]`` are ``DataArray(ipoint, channel[, ens])`` with
        ``lat``/``lon`` coordinates on ``ipoint``.
    fstep : int
        Forecast step of the maps.
    run_id : str
        Run identification string, for the file names.
    score_map_opts : dict | None
        The stream's ``score_maps`` plotting options (see ``score_map_kwargs``).

    Returns
    -------
    list[dict]
        The keyword arguments of one ``_plot_score_map`` call each; empty when no score
        has an ``ipoint`` dimension.
    """

    valid = [
        (metric, result) for metric, result in spatial_scores.items() if "ipoint" in result.dims
    ]
    if not valid:
        return []

    ens_metrics = {metric for metric, result in valid if "ens" in result.dims}

    plot_metrics = xr.concat(
        [result for _, result in valid],
        dim="metric",
        coords="minimal",
        combine_attrs="drop_conflicts",
    )
    plot_metrics = plot_metrics.assign_coords(metric=[metric for metric, _ in valid]).compute()

    all_ens = plot_metrics.coords["ens"].values if "ens" in plot_metrics.dims else [None]

    plot_tasks: list[dict] = []
    for metric in plot_metrics.coords["metric"].values:
        metric_has_ens = str(metric) in ens_metrics and "ens" in plot_metrics.dims
        ens_values = all_ens if metric_has_ens else [None]
        for ens_val in ens_values:
            tag = "score_maps" + (f"_ens_{ens_val}" if ens_val is not None else "") + f"_{metric}"
            for channel in plot_metrics.coords["channel"].values:
                sel = {"metric": metric, "channel": channel}
                if ens_val is not None:
                    sel["ens"] = ens_val
                data = plot_metrics.sel(**sel)
                if ens_val is None and "ens" in data.dims:
                    data = data.isel(ens=0, drop=True)
                data = data.squeeze()
                title = f"{metric} - {channel}: fstep {fstep}" + (
                    f", ens {ens_val}" if ens_val is not None else ""
                )
                data_range = score_ranges_dict.get(metric, {}).get(region, {}).get(channel, {})
                scores_cfg = score_map_kwargs(str(metric), str(channel), data_range, score_map_opts)
                plot_tasks.append(
                    {
                        "plotter_cfg": plotter_cfg,
                        "scores_cfg": scores_cfg,
                        "output_basedir": output_basedir,
                        "stream": stream,
                        "data": data,
                        "map_dir": str(map_dir),
                        "channel": str(channel),
                        "region": region,
                        "fstep": fstep,
                        "tag": tag,
                        "title": title,
                    }
                )

    return plot_tasks


def _plot_score_map(
    plotter_cfg: dict,
    scores_cfg: dict,
    output_basedir: str,
    stream: str,
    data: xr.DataArray,
    map_dir: str,
    channel: str,
    region: str,
    fstep: int,
    tag: str,
    title: str,
) -> None:
    """Plot a single score-map scatter plot (picklable for loky workers)."""
    matplotlib.use("Agg")
    plotter = Plotter(plotter_cfg, Path(output_basedir), stream)
    plotter.update_data_selection({"sample": None, "stream": stream, "forecast_step": fstep})
    # as a DictConfig, like the options of the other maps (list options such as ``colors``)
    plotter.scatter_plot(
        data,
        Path(map_dir),
        channel,
        region,
        tag=tag,
        map_kwargs=oc.OmegaConf.create(scores_cfg),
        title=title,
    )
