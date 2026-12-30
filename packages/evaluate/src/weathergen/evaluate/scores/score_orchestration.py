# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Score orchestration: per-fstep scoring, stream aggregation, and JSON output.

``calc_scores_per_stream`` is the scoring entry point.  It scores the loaded data
through ``compute_scores_for_region`` / ``_score_single_fstep`` with different
``agg_dims``:

* ``score``: aggregated over ``ipoint``; one value per (sample, forecast step, channel).
* ``spatial``: aggregated over ``sample``; one value per (forecast step, point, channel).
  Used for score maps.

Scores by initialisation hour are computed in ``scores/init_hour.py``.  All outputs of
one metric are held together in a :class:`MetricResult`.
"""

import json
import logging
from dataclasses import dataclass

import numpy as np
import xarray as xr
from joblib import delayed

from weathergen.evaluate.io.data.io_orchestration import dispatch_parallel, get_num_workers
from weathergen.evaluate.io.io_reader import DataAvailability, Reader, ReaderOutput
from weathergen.evaluate.scores.score import VerifiedData, get_score
from weathergen.evaluate.utils.array_utils import scalar_coord_to_dim
from weathergen.evaluate.utils.clim_utils import get_climatology, needs_climatology
from weathergen.evaluate.utils.regions import RegionBoundingBox

_logger = logging.getLogger(__name__)


@dataclass
class MetricResult:
    """One metric's outputs for one region of one stream of one run.

    Attributes
    ----------
    name, region, stream, run_id
        What the result belongs to.
    score
        Per-sample score, dims ``(sample, forecast_step, channel, ens)`` with a scalar
        ``metric`` coordinate.  Its ``attrs`` are the metric parameters.  This is what the
        JSON score files store, with the ``curves``.
    curves
        What is computed besides the per-sample score, per forecast step, as one Dataset:
        ``spatial``, the score per point averaged over the samples (``ipoint``, for the
        score maps; not stored in the JSON files); ``by_init_hour``, the score averaged over
        the samples of each initialisation hour (``init_hour``), with ``by_init_hour_counts``
        the number of samples per hour; the spectra of ``psd`` (``psd_target`` /
        ``psd_prediction`` over ``channel`` and ``wavenumber``); the quantiles of
        ``qq_analysis`` (over ``quantile`` and the other dims).  ``None`` when there is none.
        A chunk's curves merge exactly: per-sample ones concatenate, counts add up, the
        others are means over the chunk's samples and average with the counts as weights.
        ``spatial`` has dims ``(ipoint, forecast_step, channel[, ens])`` with ``lat`` /
        ``lon`` on ``ipoint``, ``by_init_hour`` ``(init_hour, forecast_step, channel[, ens])``:
        the dim order of ``score`` with ``ipoint`` / ``init_hour`` in place of ``sample``.
    """

    name: str
    region: str
    stream: str
    run_id: str
    score: xr.DataArray
    curves: xr.Dataset | None = None

    def curve(self, name: str) -> xr.DataArray | None:
        """The curve *name*, ``None`` when the result has none."""
        return self.curves[name] if self.curves is not None and name in self.curves else None

    def add_curve(self, name: str, da: xr.DataArray, stored: bool = True) -> None:
        """Add the curve *name*; ``stored=False`` keeps it out of the JSON files (``spatial``)."""
        curves = self.curves if self.curves is not None else xr.Dataset()
        self.curves = curves.assign({name: da.assign_attrs(stored=stored)})


def results_to_dict(results: dict[str, dict[str, MetricResult]], field: str = "score") -> dict:
    """``d[metric][region][stream][run_id] -> MetricResult.<field>`` (``None`` fields skipped).

    With ``field="score"`` this is the nested shape ``plot_scores``, ``collect_channels``
    and the MLflow upload consume; ``field="curves"`` gives the whole Datasets; any other
    *field* is a curve by name (``by_init_hour`` for ``init_hour_metric_region``).
    """
    d: dict = {}
    for region, by_metric in results.items():
        for metric, r in by_metric.items():
            value = {"score": r.score, "curves": r.curves}.get(field, r.curve(field))
            if value is not None:
                d.setdefault(metric, {}).setdefault(region, {}).setdefault(r.stream, {})[
                    r.run_id
                ] = value
    return d


def get_next_fstep_data(fstep, da_preds, da_tars, fsteps):
    """Get the next forecast step data for the given forecast step."""
    fstep_idx = fsteps.index(fstep)
    next_fstep = fsteps[fstep_idx + 1] if fstep_idx + 1 < len(fsteps) else None
    if next_fstep is not None:
        preds_next = da_preds.get(next_fstep, None)
        tars_next = da_tars.get(next_fstep, None)
        # a selection by UTC hour: the next step may be valid for other samples
        if not np.array_equal(da_preds[fstep].sample, da_preds[next_fstep].sample):
            preds_next, tars_next = None, None
    else:
        preds_next = None
        tars_next = None
    return preds_next, tars_next


def _score_single_fstep(
    fstep: int,
    tars: xr.DataArray,
    preds: xr.DataArray,
    preds_next: xr.DataArray | None,
    tars_next: xr.DataArray | None,
    climatology: xr.DataArray | None,
    bbox: "RegionBoundingBox",
    metrics: dict,
    group_by_coord: str | None,
    agg_dims: str | list[str] = "ipoint",
) -> tuple[int, xr.DataArray, dict[tuple[int, str], dict]] | None:
    """Score all metrics for one fstep in one region. Stateless, thread-safe.

    Parameters
    ----------
    fstep : int
        Forecast step index.
    tars, preds : xr.DataArray
        Target and prediction data for this fstep.
    preds_next, tars_next : xr.DataArray | None
        Next-step data for froct/troct metrics.
    climatology : xr.DataArray | None
        Aligned climatology for this fstep.
    bbox : RegionBoundingBox
        Region bounding box to apply.
    metrics : dict
        Metric name → parameters dict.
    group_by_coord : str | None
        Coordinate to group by (None for gridded, "sample" for scatter).

    Returns
    -------
    (fstep, combined_metrics, metric_attrs) or None if no valid scores.
    """
    # The climatology is aligned to the full target, so it is masked with the data.
    tars, preds, tars_next, preds_next, climatology = [
        bbox.apply_mask(x) if x is not None else None
        for x in (tars, preds, tars_next, preds_next, climatology)
    ]

    # Checked after masking: the region itself may contain no points, or the step no samples.
    if 0 in (preds.sizes.get("ipoint"), preds.sizes.get("sample")):
        return None

    score_data = VerifiedData(preds, tars, preds_next, tars_next, climatology)

    valid_scores = []
    valid_metric_names = []

    for metric, parameters in metrics.items():
        score = get_score(
            score_data,
            metric,
            agg_dims=agg_dims,
            group_by_coord=group_by_coord,
            parameters=parameters,
        )
        if score is not None:
            valid_scores.append(score)
            valid_metric_names.append(metric)

    if not valid_scores:
        return None

    metric_attrs = {}
    for metric_name, score in zip(valid_metric_names, valid_scores, strict=False):
        if score.attrs:
            metric_attrs[(int(fstep), metric_name)] = score.attrs.copy()
            score.attrs.pop("curves", None)  # a Dataset: not for the concat below

    combined = xr.concat(
        valid_scores,
        dim="metric",
        coords="minimal",
        combine_attrs="drop_conflicts",
    )
    combined = combined.assign_coords(metric=valid_metric_names)
    combined = combined.compute()

    for coord in ["channel", "sample", "ens"]:
        combined = scalar_coord_to_dim(combined, coord)

    return fstep, combined, metric_attrs


def calc_scores_per_stream(
    reader: Reader,
    stream: str,
    regions: list[str],
    metrics_dict: dict,
    output_data: ReaderOutput | None = None,
    climatology: dict | None = None,
    *,
    compute_spatial: bool = False,
    available_data: DataAvailability | None = None,
) -> dict[str, dict[str, MetricResult]]:
    """Calculate scores for a given run and stream using the specified metrics.

    Parameters
    ----------
    reader : Reader
        Reader object containing all info about a particular run.
    stream :
        Stream name to calculate scores for.
    regions :
        List of regions to calculate scores on.
    metrics_dict :
        Dictionary mapping regions to lists of metric names to calculate.
    output_data : ReaderOutput | None
        Pre-loaded data.  When provided, reader.get_data() is skipped — this
        avoids the double-load when data is already loaded for plotting.
    climatology : dict | None
        Climatology aligned to the targets (``get_climatology``).  Computed here when
        not given and a metric needs it.
    compute_spatial : bool
        Also compute the sample-aggregated score per point (``MetricResult.spatial``),
        used for score maps.  Gridded streams only.
    available_data : DataAvailability | None
        ``reader.check_availability(stream, mode="evaluation")`` when the caller has it
        (a chunk's window, ``_process_stream``); asked of the reader otherwise.

    Returns
    -------
    dict[str, dict[str, MetricResult]]
        ``results[region][metric] -> MetricResult``.
    """
    results: dict[str, dict[str, MetricResult]] = {}

    if available_data is None:
        available_data = reader.check_availability(stream, mode="evaluation")
    if not available_data.score_availability:
        _logger.warning(f"RUN {reader.run_id} - {stream}: Skipping scoring.")
        return {}
    fsteps = available_data.fsteps
    samples = available_data.samples
    channels = available_data.channels
    ensemble = available_data.ensemble
    is_gridded_data = reader.is_gridded_data(stream)
    group_by_coord = None if is_gridded_data else "sample"

    if output_data is None:
        output_data = reader.get_data(
            stream,
            fsteps=fsteps,
            samples=samples,
            channels=channels,
            ensemble=ensemble,
        )

    da_preds = output_data.prediction
    da_tars = output_data.target
    fsteps = sorted(list(da_preds.keys()))

    if climatology is None and needs_climatology(metrics_dict):
        climatology = get_climatology(reader, da_tars, stream)

    max_workers = reader.eval_cfg.get("max_workers", None)
    agg_dims = reader.eval_cfg.get("agg_dims", "ipoint")

    compute_spatial = compute_spatial and is_gridded_data

    for region in regions:
        bbox = RegionBoundingBox.from_region_name(region)
        metrics = metrics_dict[region]

        fstep_results, all_metric_attrs = compute_scores_for_region(
            reader.run_id,
            stream,
            region,
            da_preds,
            da_tars,
            fsteps,
            climatology,
            is_gridded_data,
            group_by_coord,
            bbox,
            metrics,
            max_workers,
            agg_dims,
        )

        results[region] = store_metrics_for_region(
            reader.run_id,
            stream,
            region,
            fstep_results,
            all_metric_attrs,
            metrics,
            samples,
            fsteps,
            channels,
            ensemble,
            da_preds,
        )

        # PSD, Q-Q and the rank histogram describe distributions, not one value per point:
        # no score maps for them.
        sample_agg_metrics = {
            m: p for m, p in metrics.items() if m not in ("psd", "qq_analysis", "rank_histogram")
        }
        if compute_spatial and sample_agg_metrics:
            # Same scoring as above aggregated over samples; the per-fstep arrays carry a
            # scalar `forecast_step` coordinate, so one concat stacks them.
            per_fstep, _ = compute_scores_for_region(
                reader.run_id,
                stream,
                region,
                da_preds,
                da_tars,
                fsteps,
                climatology,
                is_gridded_data,
                None,
                bbox,
                sample_agg_metrics,
                max_workers,
                "sample",
            )
            spatial = xr.concat(
                [c for _, c, _ in per_fstep],
                dim="forecast_step",
                coords="different",
                compat="equals",
            )
            # same dim order as score, with ipoint in place of sample
            spatial = spatial.transpose("ipoint", "forecast_step", ...)
            for metric in spatial.metric.values:
                results[region][str(metric)].add_curve(
                    "spatial", spatial.sel(metric=metric, drop=True), stored=False
                )

    return results


def compute_scores_for_region(
    run_id: str,
    stream: str,
    region: str,
    da_preds: dict,
    da_tars: dict,
    fsteps: list[int],
    aligned_clim_data: dict | None,
    is_gridded_data: bool,
    group_by_coord: str | None,
    bbox: "RegionBoundingBox",
    metrics: dict,
    max_workers: int | None,
    agg_dims: str | list[str] = "ipoint",
) -> tuple[list, dict]:
    """Dispatch parallel scoring for all fsteps in one region.

    Parameters
    ----------
    run_id : str
        Run identifier (used for logging).
    stream : str
        Stream name.
    region : str
        Region name.
    da_preds, da_tars : dict
        Prediction and target dicts keyed by forecast step.
    fsteps : list[int]
        Sorted forecast steps.
    aligned_clim_data : dict | None
        Climatology aligned to forecast steps, or None.
    is_gridded_data : bool
        Whether the stream is gridded.
    group_by_coord : str | None
        Coordinate to group by (None for gridded, "sample" for scatter).
    bbox : RegionBoundingBox
        Region bounding box.
    metrics : dict
        Metric name → parameters dict.
    max_workers : int | None
        Hard cap on parallel workers from config.

    Returns
    -------
    tuple[list, dict]
        ``(fstep_results, all_metric_attrs)`` — sorted list of
        ``(fstep, combined_metrics, fstep_attrs)`` tuples plus the
        merged attribute dict.
    """
    if group_by_coord == "init_hour":
        what = "scores by initialisation hour"
    elif agg_dims == "sample":
        what = "score maps (one value per point)"
    else:
        what = "scores per sample"
    _logger.info(
        f"RUN {run_id} - {stream}: Calculating {what}, aggregated over {agg_dims},"
        f" for region {region} across {len(fsteps)} fsteps and metrics {list(metrics.keys())}..."
    )

    fstep_tasks = []
    for fstep in fsteps:
        tars_fs = da_tars[fstep]
        preds_fs = da_preds[fstep]
        if is_gridded_data:
            preds_next, tars_next = get_next_fstep_data(fstep, da_preds, da_tars, sorted(da_preds))
        else:
            preds_next, tars_next = None, None
        climatology = aligned_clim_data[fstep] if aligned_clim_data else None
        fstep_tasks.append((fstep, tars_fs, preds_fs, preds_next, tars_next, climatology))

    calls = [
        delayed(_score_single_fstep)(
            fstep,
            tars_fs,
            preds_fs,
            preds_next,
            tars_next,
            climatology,
            bbox,
            metrics,
            group_by_coord,
            agg_dims,
        )
        for fstep, tars_fs, preds_fs, preds_next, tars_next, climatology in fstep_tasks
    ]
    n_workers = get_num_workers(max_workers=max_workers)
    all_results = dispatch_parallel(
        calls,
        n_workers=n_workers,
        backend="threading",
        desc=f"{what} {run_id} - {stream} {region}",
    )
    fstep_results = sorted(
        [r for r in all_results if r is not None],
        key=lambda r: r[0],
    )

    all_metric_attrs: dict = {}
    for _, _, fstep_attrs in fstep_results:
        all_metric_attrs.update(fstep_attrs)

    return fstep_results, all_metric_attrs


def store_metrics_for_region(
    run_id: str,
    stream: str,
    region: str,
    fstep_results: list,
    all_metric_attrs: dict,
    metrics: dict,
    samples: list,
    fsteps: list[int],
    channels: list[str],
    ensemble: list[str],
    da_preds: dict,
) -> dict[str, MetricResult]:
    """Build one MetricResult per metric from the computed per-fstep scores.

    Parameters
    ----------
    run_id : str
        Run identifier.
    stream : str
        Stream name.
    region : str
        Region name.
    fstep_results : list
        Sorted list of ``(fstep, combined_metrics, fstep_attrs)`` tuples.
    all_metric_attrs : dict
        Merged attribute dict from all fsteps.
    metrics : dict
        Metric name → parameters dict.
    samples, fsteps, channels, ensemble
        Coordinate arrays for the output DataArray.
    da_preds : dict
        Prediction dict (used only to check for ``lead_time`` coord).

    Returns
    -------
    dict[str, MetricResult]
        ``{metric: MetricResult}`` with the ``score`` field filled.
    """
    metric_stream = xr.DataArray(
        np.full(
            (len(samples), len(fsteps), len(channels), len(metrics), len(ensemble)),
            np.nan,
        ),
        coords={
            "sample": samples,
            "forecast_step": fsteps,
            "channel": channels,
            "metric": list(metrics.keys()),
            "ens": ensemble,
        },
    )

    if "lead_time" in da_preds[fsteps[0]].coords:
        metric_stream = metric_stream.assign_coords(
            lead_time=(
                "forecast_step",
                [int(da_preds[f].lead_time / np.timedelta64(1, "h")) for f in fsteps],
            )
        )

    for fstep, combined_metrics, _fstep_attrs in fstep_results:
        criteria = {
            "forecast_step": int(fstep),
            "channel": combined_metrics.channel.values,
            "metric": combined_metrics.metric.values,
        }
        if "sample" in combined_metrics.dims:
            criteria["sample"] = combined_metrics.sample.values
        if "ens" in combined_metrics.dims:
            criteria["ens"] = combined_metrics.ens.values

        metric_stream.loc[criteria] = combined_metrics

        for coord_name in combined_metrics.coords:
            if coord_name in combined_metrics.dims or coord_name in metric_stream.dims:
                continue
            if coord_name == "lead_time":
                metric_stream.coords["lead_time"].loc[{"forecast_step": int(fstep)}] = (
                    combined_metrics.coords["lead_time"].values.astype("timedelta64[h]").astype(int)
                )
            else:
                coord_dims = combined_metrics.coords[coord_name].dims
                if not all(dim in metric_stream.dims for dim in coord_dims):
                    _logger.debug(
                        f"Skipping coordinate '{coord_name}' with incompatible "
                        f"dimensions {coord_dims} (metric_stream has {metric_stream.dims})"
                    )
                    continue

                if coord_name not in metric_stream.coords:
                    coord_shape = tuple(len(metric_stream.coords[dim]) for dim in coord_dims)
                    metric_stream = metric_stream.assign_coords(
                        {
                            coord_name: xr.DataArray(
                                np.full(coord_shape, "", dtype=object),
                                dims=coord_dims,
                                coords={dim: metric_stream.coords[dim] for dim in coord_dims},
                            )
                        }
                    )

                indexers = {dim: criteria[dim] for dim in coord_dims if dim in criteria}
                metric_stream.coords[coord_name].loc[indexers] = combined_metrics.coords[coord_name]

    _logger.info(f"Scores for run {run_id} - {stream} calculated successfully.")
    _logger.debug(f"all_metric_attrs keys: {list(all_metric_attrs.keys())}")

    region_results: dict[str, MetricResult] = {}
    for metric, parameters in metrics.items():
        # the attrs are the parameters: what the JSON files match a cached score on
        metric_data = metric_stream.sel({"metric": metric}).assign_attrs(parameters)
        # the per-step curves of the metric (psd, qq_analysis), concatenated over the steps
        # (without the data's scalar coords such as lead_time, which the JSON files cannot hold)
        per_step = [
            attrs["curves"].reset_coords(drop=True).expand_dims(forecast_step=[fs])
            for (fs, m), attrs in sorted(all_metric_attrs.items())
            if m == metric and "curves" in attrs
        ]
        curves = xr.concat(per_step, dim="forecast_step") if per_step else None
        region_results[metric] = MetricResult(
            metric, region, stream, run_id, metric_data, curves=curves
        )
    return region_results


# ---------------------------------------------------------------------------
# JSON output
# ---------------------------------------------------------------------------


def metric_list_to_json(
    reader: Reader, stream: str, results: dict[str, dict[str, MetricResult]], regions: list[str]
):
    """Write the ``score`` of every result to stream- and metric-specific JSON files.

    Parameters
    ----------
    reader : Reader
        Reader object containing all info about the run_id.
    stream : str
        Stream name.
    results : dict[str, dict[str, MetricResult]]
        ``results[region][metric] -> MetricResult``.
    regions : list[str]
        Region names to write.
    """
    reader.metrics_dir.mkdir(parents=True, exist_ok=True)
    eval_settings = reader.get_eval_settings(stream)

    for region in regions:
        for metric, result in results.get(region, {}).items():
            run_id, metric_data = result.run_id, result.score
            save_path = (
                reader.metrics_dir
                / f"{run_id}_{stream}_{region}_{metric}_chkpt{reader.mini_epoch:05d}.json"
            )
            metric_data_dict = metric_data.to_dict()
            stored = [
                v for v in (result.curves or {}) if result.curves[v].attrs.get("stored", True)
            ]
            if stored:  # with their dimension coordinates only: selecting the stored variables
                # keeps every coordinate on their dims, such as the lead_time (a timedelta)
                # the spatial curve carries along forecast_step
                curves = result.curves[stored].reset_coords(drop=True)
                metric_data_dict["curves"] = curves.to_dict()

            if save_path.exists():
                _logger.debug(f"{save_path} already present")
                with save_path.open("r") as f:
                    data_dict = json.load(f)
                if "scores" not in data_dict:
                    data_dict = {"scores": [data_dict]}

                # Update eval_settings to current values
                data_dict["eval_settings"] = eval_settings

                scores = data_dict.get("scores")
                for i, existing_score in enumerate(scores):
                    if existing_score["attrs"] == metric_data.attrs:
                        _logger.warning("Metric with same parameters found, replacing")
                        scores[i] = metric_data_dict
                        break
                else:
                    scores.append(metric_data_dict)
                    _logger.debug(f"Appending results to {save_path}")
            else:
                _logger.debug(f"Saving results to new file {save_path}")
                data_dict = {"eval_settings": eval_settings, "scores": [metric_data_dict]}

            # written next to the file and moved into place: a failing dump leaves no
            # truncated file for the next run to choke on
            tmp_path = save_path.with_suffix(".json.tmp")
            with open(tmp_path, "w") as f:
                json.dump(data_dict, f, indent=4)
            tmp_path.replace(save_path)

    _logger.info(
        f"Saved all results of inference run {reader.run_id} - mini_epoch {reader.mini_epoch:d} "
        f"successfully to {reader.metrics_dir}."
    )
