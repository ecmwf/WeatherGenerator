# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Colour ranges of the field maps: from the data, from the config, and merged over chunks.

``data_colour_ranges`` reads them off the data, ``merge_colour_ranges`` combines those of
chunks into those of the whole, ``configured_colour_range`` / ``colour_ranges_configured``
read the stream's plotting options, and ``plot_colour_ranges`` gives the plotter what to
draw with: the config first, the data for what it lacks.
"""

import fnmatch

import numpy as np
import omegaconf as oc
import xarray as xr

from weathergen.evaluate.utils.array_utils import calc_bounds


def data_colour_ranges(data_tars: dict, data_preds: dict, plot_chs: list[str]) -> dict[str, dict]:
    """The colour ranges of the data given, per channel.

    Parameters
    ----------
    data_tars : dict
        Forecast step → target DataArray.
    data_preds : dict
        Forecast step → prediction DataArray.
    plot_chs : list[str]
        Channels to include.

    Returns
    -------
    dict[str, dict]
        ``{channel: {"vmin", "vmax", "bias_vmax", "std_vmin", "std_vmax"}}`` over all the
        forecast steps and samples given: min / max of targets and predictions, the
        absolute maximum of prediction − target, and the min / max of the ensemble
        standard deviation (the two ``std_`` keys only when the predictions have an
        ``ens`` dimension).  Pure numbers, so the ranges of chunks of the data combine
        exactly into those of the whole (``merge_colour_ranges``).
    """
    has_ens = any("ens" in da.dims for da in data_preds.values())
    # the plotted channels only: the data may hold many more (all the stream's channels)
    data_tars = {fs: da.sel(channel=plot_chs) for fs, da in data_tars.items()}
    data_preds = {fs: da.sel(channel=plot_chs) for fs, da in data_preds.items()}
    std_preds = {fs: da.std(dim="ens") for fs, da in data_preds.items()} if has_ens else {}
    biases = [p - t for t, p in zip(data_tars.values(), data_preds.values(), strict=False)]
    ranges = {}
    for var in plot_chs:
        bias_vals = np.concatenate([b.sel(channel=var).values.ravel() for b in biases])
        ranges[var] = {
            "vmin": _extreme(data_tars, data_preds, var, "min"),
            "vmax": _extreme(data_tars, data_preds, var, "max"),
            "bias_vmax": float(np.nanmax(np.abs(bias_vals))),
        }
        if has_ens:
            ranges[var]["std_vmin"] = _extreme(std_preds, std_preds, var, "min")
            ranges[var]["std_vmax"] = _extreme(std_preds, std_preds, var, "max")
    return ranges


def _extreme(data_tars: dict, data_preds: dict, var: str, bound: str) -> float:
    """``calc_bounds`` reduced to one number, NaNs ignored."""
    values = np.concatenate([np.ravel(a) for a in calc_bounds(data_tars, data_preds, var, bound)])
    return float(np.nanmax(values) if bound == "max" else np.nanmin(values))


def merge_colour_ranges(chunks: list[dict[str, dict]]) -> dict[str, dict]:
    """The ``data_colour_ranges`` of the union of the chunks: min of the minima, max of the maxima.

    Exact, since every value is a min or a max over samples and points.  Channels and keys
    missing from some chunks are taken from the ones that have them.
    """
    merged: dict[str, dict] = {}
    for ranges in chunks:
        for channel, by_key in ranges.items():
            into = merged.setdefault(channel, {})
            for key, value in by_key.items():
                reduce = np.fmin if key.endswith("vmin") else np.fmax
                into[key] = float(value if key not in into else reduce(into[key], value))
    return merged


def configured_colour_range(
    stream_opts: oc.DictConfig | dict, channel: str, key: str
) -> float | None:
    """*key* (``vmin``, ``bias_vmax``, ...) of *channel* in the stream's plotting options, or None.

    An entry under the channel's own name wins over an entry under a glob pattern that
    matches it (``"tp_*"``).
    """
    entry = stream_opts.get(channel)
    if isinstance(entry, oc.DictConfig | dict) and isinstance(entry.get(key), int | float):
        return entry[key]
    for pattern, entry in stream_opts.items():
        pattern = str(pattern)
        if not any(c in pattern for c in "*?[]") or not fnmatch.fnmatch(channel, pattern):
            continue
        if isinstance(entry, oc.DictConfig | dict) and isinstance(entry.get(key), int | float):
            return entry[key]
    return None


def colour_ranges_configured(
    stream_opts: oc.DictConfig | dict,
    channels: list[str],
    has_ens: bool,
    known: dict[str, dict] | None = None,
) -> bool:
    """Whether the stream's plotting options fix every colour range of *channels*.

    Then the data need not be read for them.  The ensemble-std ranges count only when the
    data has an ``ens`` dimension (*has_ens*).  A range missing from the options also
    counts when *known* (``data_colour_ranges`` already computed) has it.
    """
    known = known or {}
    keys = ("vmin", "vmax", "bias_vmax") + (("std_vmin", "std_vmax") if has_ens else ())
    return all(
        configured_colour_range(stream_opts, ch, k) is not None or k in known.get(ch, {})
        for ch in channels
        for k in keys
    )


def plot_colour_ranges(
    da_tars: dict, da_preds: dict, channels: list[str], stream_opts: oc.DictConfig
) -> tuple[dict, dict, dict]:
    """Colour ranges of the maps, the bias maps and the ensemble-std maps, per channel.

    From *stream_opts* (the stream's entry of the global plotting options: ``vmin``,
    ``vmax``, ``bias_vmax``, ``std_vmin``, ``std_vmax`` per channel, or per glob pattern);
    what it lacks is computed over all forecast steps and samples of the data given.  A
    chunked run puts the ranges of the whole (run, stream) into *stream_opts*, so the
    data is not looked at here.
    """
    has_ens = any("ens" in da.dims for da in da_preds.values())
    if colour_ranges_configured(stream_opts, channels, has_ens):
        data_ranges: dict = {}
    else:
        data_ranges = data_colour_ranges(da_tars, da_preds, channels)
    range_args = (data_ranges, channels, stream_opts)
    maps_config_dict = oc.OmegaConf.to_container(common_ranges(*range_args), resolve=True)
    bias_config_dict = oc.OmegaConf.to_container(bias_ranges(*range_args), resolve=True)
    if not has_ens:
        return maps_config_dict, bias_config_dict, maps_config_dict

    std_config_dict = oc.OmegaConf.to_container(
        common_ranges(*range_args, prefix="std_"), resolve=True
    )
    for cfg in std_config_dict.values():
        if isinstance(cfg, dict):
            cfg["colormap"] = "YlOrRd"
    return maps_config_dict, bias_config_dict, std_config_dict


def common_ranges(
    data_ranges: dict[str, dict],
    plot_chs: list[str],
    global_plotting_opts_stream: oc.DictConfig,
    prefix: str = "",
) -> oc.DictConfig:
    """Colour range config per channel: ``vmin`` / ``vmax`` from the config, else from the data.

    Parameters
    ----------
    data_ranges : dict[str, dict]
        ``data_colour_ranges(...)``; only consulted for the ranges the config lacks.
    plot_chs : list[str]
        Channels to include.
    global_plotting_opts_stream : oc.DictConfig
        Existing per-stream plotting config (used as base; may already contain ranges).
    prefix : str
        ``"std_"`` for the ensemble-std maps: their ranges are the ``std_vmin`` /
        ``std_vmax`` of the config and of *data_ranges*, written as ``vmin`` / ``vmax``.

    Returns
    -------
    oc.DictConfig
        Updated config with ``vmin`` / ``vmax`` for every channel in *plot_chs*.
    """
    maps_config = global_plotting_opts_stream.copy()
    for var in plot_chs:
        if var not in maps_config:
            maps_config[var] = {}
        for bound in ("vmin", "vmax"):
            value = configured_colour_range(global_plotting_opts_stream, var, prefix + bound)
            maps_config[var][bound] = data_ranges[var][prefix + bound] if value is None else value
    return maps_config


def bias_ranges(
    data_ranges: dict[str, dict],
    plot_chs: list[str],
    global_plotting_opts_stream: oc.DictConfig,
) -> oc.DictConfig:
    """Symmetric bias colour ranges (preds − tars) per channel.

    Parameters
    ----------
    data_ranges : dict[str, dict]
        ``data_colour_ranges(...)``; its ``bias_vmax`` is used unless the config has one.
    plot_chs : list[str]
        Channels to include.
    global_plotting_opts_stream : oc.DictConfig
        Existing per-stream plotting config used as base.

    Returns
    -------
    oc.DictConfig
        Per-channel symmetric ranges (``vmin = -abs_max``, ``vmax = abs_max``).
    """
    bias_config = global_plotting_opts_stream.copy()
    for var in plot_chs:
        abs_max = configured_colour_range(global_plotting_opts_stream, var, "bias_vmax")
        if abs_max is None:
            abs_max = data_ranges[var]["bias_vmax"]
        bias_config.update({var: {"vmax": abs_max, "vmin": -abs_max}})
    return bias_config


def source_ranges(
    sources: list[xr.DataArray], global_plotting_opts_stream: oc.DictConfig
) -> oc.DictConfig:
    """Colour ranges of the source maps per channel: min / max over all the *sources*.

    The source is stored normalised, so the options of the stream that are in the units of
    the target (``vmin``, ``vmax``, ``levels`` with their ``colors``, ``colorbar_scale``)
    are left out; the others (markers, colormap, ...) are kept.

    Parameters
    ----------
    sources : list[xr.DataArray]
        ``WeatherGenZarrReader.get_source(...)``.
    global_plotting_opts_stream : oc.DictConfig
        The stream's entry of the global plotting options.

    Returns
    -------
    oc.DictConfig
        The plotting options of the source maps, with ``vmin`` / ``vmax`` for every channel.
    """
    in_target_units = ("vmin", "vmax", "levels", "colors", "colorbar_scale")
    options = {}
    for key, value in global_plotting_opts_stream.items():
        if isinstance(value, oc.DictConfig):
            options[key] = {k: v for k, v in value.items() if k not in in_target_units}
        elif key not in in_target_units:
            options[key] = value
    for source in sources:
        for ch in source.channel.values.tolist():
            values = source.sel(channel=ch).values
            if np.isfinite(values).any():
                entry = options.setdefault(ch, {})
                entry["vmin"] = min(entry.get("vmin", np.inf), float(np.nanmin(values)))
                entry["vmax"] = max(entry.get("vmax", -np.inf), float(np.nanmax(values)))
    return oc.OmegaConf.create(options)
