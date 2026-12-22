# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import datetime
import logging
import re
from collections.abc import Iterable, Sequence
from enum import Enum

import matplotlib as mpl
import numpy as np
import xarray as xr
from numpy.typing import NDArray

_logger = logging.getLogger(__name__)


def apply_font_settings(cfg: dict) -> None:
    """Apply font settings from plotter config to matplotlib rcParams.

    Parameters
    ----------
    cfg : dict
        Plotter configuration dictionary.  Recognised keys:

        - ``font_size``: base font size (default: matplotlib default)
        - ``font_type``: font family, e.g. ``'serif'``, ``'sans-serif'``,
          ``'monospace'`` (default: matplotlib default)
    """
    font_size = cfg.get("font_size")
    font_type = cfg.get("font_type")
    if font_size is not None:
        mpl.rcParams["font.size"] = font_size
    if font_type is not None:
        mpl.rcParams["font.family"] = font_type


def build_plotter_cfg(
    global_plotting_opts, stream_cfg=None, *, tokenize_spacetime: bool = False
) -> dict:
    """Assemble the dict consumed by ``Plotter``/``LinePlots``.

    Always returns the stream-independent keys; the stream-dependent ones are
    added only when *stream_cfg* is given. ``fps``/``image_format``/
    ``animation_format`` are always present because
    ``_dispatch_score_map_animations`` indexes them directly.
    """
    cfg = {
        "image_format": global_plotting_opts.get("image_format", "png"),
        "animation_format": global_plotting_opts.get("animation_format", "mp4"),
        "dpi_val": global_plotting_opts.get("dpi_val", 300),
        "fig_size": global_plotting_opts.get("fig_size"),
        "fps": global_plotting_opts.get("fps", 2),
        "font_size": global_plotting_opts.get("font_size"),
        "font_type": global_plotting_opts.get("font_type"),
    }
    if stream_cfg is None:
        return cfg
    plot_settings = stream_cfg.get("plotting", {})
    cfg |= {
        "regions": global_plotting_opts.get("regions", stream_cfg.get("regions", ["global"])),
        "log_x": global_plotting_opts.get("log_x", False),
        "log_y": global_plotting_opts.get("log_y", False),
        "n_bins": global_plotting_opts.get("n_bins", 50),
        "plot_subtimesteps": tokenize_spacetime | plot_settings.get("plot_subtimesteps", False),
    }
    return cfg


class PlotSubdir(str, Enum):
    """Known plot subdirectory names produced by the plotting pipeline.

    Being a ``str`` subclass, members compare and format exactly like plain
    strings (e.g. ``PlotSubdir.line_plots == "line_plots"``), so they can be
    used as drop-in replacements wherever the raw directory name is expected
    (e.g. ``Path(base) / PlotSubdir.line_plots``).
    """

    line_plots = "line_plots"
    ratio_plots = "ratio_plots"
    heat_maps = "heat_maps"
    score_cards = "score_cards"
    bar_plots = "bar_plots"
    # the curve metrics: one directory each, per region
    psd = "psd"
    qq_analysis = "qq_analysis"
    rank_histogram = "rank_histogram"


# Shared helpers
def calculate_average_over_dim(
    x_dim: str, baseline_var: xr.DataArray, data_var: xr.DataArray
) -> tuple[xr.DataArray, xr.DataArray]:
    """
    Calculate average over xarray dimensions that are larger than 1. Those might be the
    forecast-steps or the samples.

    Parameters
    ----------
    x_dim: str
        The dimension for which an average will not be calculated.
    baseline_var: xr.DataArray
        xarray DataArray with the scores of the baseline model for a specific channel/variable
    data_var: xr.DataArray
        xarray DataArray with the scores of the comparison model for a specific channel/variable

    Returns
    -------
    baseline_score: xarray DataArray
        The baseline average scores over the dimensions not specified by x_dim
    model_score: xarray DataArray
        The model average scores over the dimensions not specified by x_dim
    """
    non_zero_dims = [
        dim for dim in baseline_var.dims if dim != x_dim and baseline_var[dim].shape[0] > 1
    ]

    if non_zero_dims:
        _logger.info(f"Found multiple entries for dimensions: {non_zero_dims}. Averaging...")

    baseline_score = baseline_var.mean(
        dim=[dim for dim in baseline_var.dims if dim != x_dim], skipna=True
    )
    model_score = data_var.mean(dim=[dim for dim in data_var.dims if dim != x_dim], skipna=True)

    return baseline_score, model_score


def lower_is_better(metric: str) -> bool:
    """Determine whether lower or higher is better."""
    return metric in {"l1", "l2", "mae", "mse", "rmse", "vrmse", "bias", "crps", "spread"}


def compute_offsets(n, spacing=0.11):
    """Compute symmetric offsets for *n* items centred around zero.

    Parameters
    ----------
    n : int
        Number of items to offset.
    spacing : float
        Distance between consecutive offsets (default ``0.11``).

    Returns
    -------
    np.ndarray
        Array of length *n* with offsets centred at zero.
    """
    idx = np.arange(n)
    return (idx - (n - 1) / 2.0) * spacing


def align_labels(da: xr.DataArray, labels: list[str], x_dim: str) -> xr.DataArray:
    """
    Reindex a DataArray to include all labels in the canonical order.
    Missing variables are filled with NaN.
    """
    labels = np.array(labels, dtype=object)
    return da.reindex({x_dim: labels})


def format_datetime(dt):
    """Format a numpy datetime64 value as a human-readable string.

    Parameters
    ----------
    dt : numpy.datetime64
        Datetime value to format.

    Returns
    -------
    str
        Formatted string in ``'%Y-%m-%d T%H:%M:%S'`` format.
    """
    return dt.astype("datetime64[m]").astype(datetime.datetime).strftime("%Y-%m-%d T%H:%M:%S")


def channel_sort_key(name: str) -> tuple[int, str, int]:
    """
    Sorting key for channel names like 't_850', 'z_500', etc.
    Splits the name into a prefix and a number suffix for sorting.
    """
    m = re.match(r"(.+?)_(\d+)$", name)
    if m:
        prefix, number = m.groups()
        return (0, prefix, int(number))
    else:
        return (1, name, float("inf"))


def clean_label(s: str) -> str:
    """Replace underscores and hyphens with spaces, then strip whitespace.

    Parameters
    ----------
    s : str
        Raw label string (e.g. ``'lead_time'``).

    Returns
    -------
    str
        Cleaned label (e.g. ``'lead time'``).
    """
    return re.sub(r"[_\-]+", " ", s).strip()


def filter_set(items: list, allowed: set | None) -> list:
    """Return *items* filtered to *allowed*, or all items if *allowed* is ``None``."""
    if allowed is None:
        return items
    return [x for x in items if x in allowed]


class DefaultMarkerSize:
    """
    Utility class for managing default configuration values, such as marker sizes
    for various data streams.
    """

    _marker_size_stream = {
        "era5": 2.5,
        "imerg": 0.25,
        "cerra": 0.1,
    }

    _default_marker_size = 0.5

    @classmethod
    def get_marker_size(cls, stream_name: str) -> float:
        """
        Get the default marker size for a given stream name.

        Parameters
        ----------
        stream_name : str
            The name of the stream.

        Returns
        -------
        float
            The default marker size for the stream.
        """
        return cls._marker_size_stream.get(stream_name.lower(), cls._default_marker_size)

    @classmethod
    def list_streams(cls):
        """
        List all streams with defined marker sizes.

        Returns
        -------
        list[str]
            List of stream names.
        """
        return list(cls._marker_size_stream.keys())

    @staticmethod
    def compute_marker_size(marker_size_base: float, scale: bool, lat: NDArray) -> float | NDArray:
        """Return marker sizes, optionally scaled by latitude.

        When *scale* is truthy, markers at higher latitudes are enlarged
        to compensate for the convergence of meridians (HEALPix point
        clustering), keeping visual coverage roughly uniform.

        Parameters
        ----------
        marker_size_base : float
            Base marker size in matplotlib scatter units (pt²).
        scale : bool
            If ``True``, scale marker size by ``1 / cos²(lat)``.
        lat : array-like
            Latitude values (degrees) for every point.

        Returns
        -------
        float or np.ndarray
            Scalar when *scale* is ``False``; array matching *lat* otherwise.
        """
        if not scale:
            return marker_size_base
        return np.clip(
            marker_size_base / np.cos(np.radians(lat)) ** 2,
            a_min=marker_size_base,
            a_max=marker_size_base * 10.0,
        )

    @classmethod
    def auto_marker_size(
        cls,
        n_points: int,
        fig_width_in: float,
        fig_height_in: float,
        stream_default: float,
        scale: bool,
        lat: NDArray,
        *,
        density_threshold: int = 200_000,
        fill_factor: float = 1.8,
        max_size: float = 4.0,
        area_fraction: float = 1.0,
    ) -> float | NDArray:
        """Compute marker size adapting to point density and figure area.

        For dense grids (≥ *density_threshold* points, e.g. n320, CERRA)
        the marker size is derived from the figure area so that points
        fill the globe without white gaps.  Sparser grids (e.g. o96)
        use the stream default as-is.

        Parameters
        ----------
        n_points : int
            Total number of data points to render.
        fig_width_in : float
            Figure width in inches.
        fig_height_in : float
            Figure height in inches.
        stream_default : float
            Default marker size for the stream (from ``get_marker_size``).
        scale : bool
            If ``True``, scale marker size by latitude.
        lat : array-like
            Latitude values (degrees) for every point.
        density_threshold : int
            Minimum point count for auto-sizing to kick in.
        fill_factor : float
            Multiplier for the area-per-point ratio.
        max_size : float
            Upper clamp for the auto-computed base size (on a global map).
        area_fraction : float
            Fraction of the globe the map shows (1 for a global map).  On a regional map
            the points are further apart on the figure, so the markers grow with the zoom,
            up to the size that fills the gaps between points.

        Returns
        -------
        float or np.ndarray
            Marker size(s) ready to pass to ``ax.scatter(s=...)``.
        """
        area_fraction = float(np.clip(area_fraction, 1e-4, 1.0))
        fig_area_pt2 = (fig_width_in * 72) * (fig_height_in * 72)
        fill_size = fig_area_pt2 / max(n_points, 1) * fill_factor
        # density as if the points' spacing extended over the whole globe
        if n_points / area_fraction >= density_threshold:
            base = float(np.clip(fill_size, 0.05, max_size / area_fraction))
        else:
            base = float(min(stream_default / area_fraction, max(fill_size, stream_default)))

        return cls.compute_marker_size(base, scale, lat)


def collect_streams(runs: dict):
    """Get all unique streams across runs, sorted.

    Parameters
    ----------
    runs : dict
        The dictionary containing all run configs.

    Returns
    -------
    set
        all available streams
    """
    return sorted({s for run in runs.values() for s in run["streams"].keys()})


def collect_channels(scores_dict: dict, metric: str, region: str, runs) -> list[str]:
    """Get all unique channels available for given metric and region across runs.

    Parameters
    ----------
    scores_dict : dict
        The dictionary containing all computed metrics.
    metric: str
        String specifying the metric to plot
    region: str
        String specifying the region to plot
    runs: dict
        Dictionary containing the config for all runs
    Returns
    -------
    list
        returns a list with all available channels
    """
    channels: dict[str, None] = {}  # in order of appearance (a set's order varies per process)
    if metric not in scores_dict or region not in scores_dict[metric]:
        return []
    for _stream, run_data in scores_dict[metric][region].items():
        for run_id in runs:
            if run_id not in run_data:
                continue
            values = run_data[run_id]["channel"].values
            channels.update(dict.fromkeys(str(x) for x in np.atleast_1d(values)))
    return list(channels)


def _assign_time_coord(selected_data: list[xr.DataArray]) -> tuple[xr.DataArray, str]:
    """Ensure that lead_time coordinate exists in the data array.

    Parameters
    ----------
    selected_data : list[xarray.DataArray]
        The data array to check.

    Returns
    -------
    xarray.DataArray
        The data array with lead_time coordinate ensured.

    time_dim : str
        The name of the time dimension used for x-axis.
    """

    time_dim = "forecast_step"

    for data in selected_data:
        if "forecast_step" not in data.dims and "forecast_step" not in data.coords:
            raise ValueError(
                "forecast_step coordinate not found in data dimensions or coordinates."
            )

        if "lead_time" not in data.coords and "lead_time" not in data.dims:
            _logger.warning(
                "lead_time coordinate not found for all plotted data; "
                "using forecast_step as x-axis."
            )
            return selected_data, time_dim

    # Swap forecast_step with lead_time if all available run_ids have lead_time coord
    time_dim = "lead_time"

    for i, data in enumerate(selected_data):
        lead_time = data.coords["lead_time"]
        forecast_step = data.coords["forecast_step"]

        if (
            lead_time.dims == forecast_step.dims
            and lead_time.shape == forecast_step.shape
            and lead_time.ndim == 1
        ):
            selected_data[i] = data.swap_dims({"forecast_step": "lead_time"})
        else:
            _logger.warning(
                "lead_time coordinate is not compatible with forecast_step for all plotted data; "
                "using forecast_step as x-axis."
            )
            time_dim = "forecast_step"
    return selected_data, time_dim


def create_filename(
    *,
    prefix: Sequence[str] = (),
    middle: Iterable[str] = (),
    suffix: Sequence[str] = (),
    sep: str = "_",
    max_len: int = 255,
):
    """
    Join strings as: prefix + middle + suffix, truncating only `middle`
    to ensure the final string does not exceed max_len.

    Parameters
    ----------
    prefix : Sequence[str]
        Parts that must appear before the truncated section.
    middle : Iterable[str]
        Parts that may be truncated (order preserved).
    suffix : Sequence[str]
        Parts that must appear after the truncated section.
    sep : str
        Separator used for joining.
    max_len : int
        Maximum total length of the joined string.

    Returns
    -------
    str
        The joined string, with only `middle` truncated if necessary.
    """

    pref, mid, suf = map(lambda x: list(map(str, x)), (prefix, middle, suffix))
    fixed = sep.join(pref + suf)
    avail = max_len - len(fixed)

    if mid and pref:
        avail -= len(sep)
    if mid and suf:
        avail -= len(sep)

    truncated_middle, used = [], 0

    for x in mid:
        d = len(x) + (len(sep) if truncated_middle else 0)
        if used + d > avail:
            break
        truncated_middle.append(x)
        used += d

    if len(truncated_middle) < len(mid):
        _logger.warning(
            f"Filename truncated: only {len(truncated_middle)} of {len(mid)} middle parts used "
            f"to keep length <= {max_len}."
        )

    return sep.join(prefix + truncated_middle + suffix)
