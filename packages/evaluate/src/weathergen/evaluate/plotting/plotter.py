# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import datetime
import fnmatch
import logging
import os
import warnings
from pathlib import Path

import cartopy
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import omegaconf as oc
import xarray as xr
from astropy_healpix import HEALPix as HEALPixGrid
from cartopy.io import DownloadWarning
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from numpy.typing import NDArray
from scipy.stats import wasserstein_distance as wd

try:
    import datashader as ds
    import pandas as pd

    HAS_DATASHADER = True
except ImportError:
    HAS_DATASHADER = False

from weathergen.common.config import _load_private_conf
from weathergen.evaluate.plotting.histograms import (
    DistStats,
    draw_histogram,
    histogram_bins,
    histogram_name,
)
from weathergen.evaluate.plotting.plot_utils import (
    DefaultMarkerSize,
    apply_font_settings,
    format_datetime,
)
from weathergen.evaluate.utils.regions import RegionBoundingBox

_logger = logging.getLogger(__name__)
_logger.setLevel(logging.INFO)

work_dir = Path(_load_private_conf(None)["path_shared_working_dir"]) / "assets/cartopy"

cartopy.config["data_dir"] = str(work_dir)
cartopy.config["pre_existing_data_dir"] = str(work_dir)
os.environ["CARTOPY_DATA_DIR"] = str(work_dir)

# Route Cartopy DownloadWarnings through the logging system so they are visible in logs.
logging.captureWarnings(True)
warnings.filterwarnings("always", category=DownloadWarning)


def _download_cartopy_off(enabled: bool) -> None:
    """Enable/disable blocking Cartopy downloads by elevating DownloadWarning to error."""
    if enabled:
        warnings.filterwarnings("error", category=DownloadWarning)
        _logger.debug(
            "Auto-downloads are blocked for cartopy; only local cartopy data will be used."
        )
    else:
        warnings.filterwarnings("default", category=DownloadWarning)


np.seterr(divide="ignore", invalid="ignore")

logging.getLogger("matplotlib.category").setLevel(logging.ERROR)

_logger.debug(f"Taking cartopy paths from {work_dir}")


def _lon_layout(lon: NDArray) -> tuple[float, float, float]:
    """``(west, east, span)`` of the longitudes in the convention where they are contiguous.

    Longitudes are tried in ``[-180, 180)`` and ``[0, 360)``; the one with the smaller span
    is used, so that a domain across the antimeridian or the Greenwich meridian is not
    taken for a global one.
    """
    lon = np.asarray(lon, dtype=float)
    lon = lon[np.isfinite(lon)]
    if lon.size == 0:
        return -180.0, 180.0, 360.0
    best = None
    for vals in (np.mod(lon + 180.0, 360.0) - 180.0, np.mod(lon, 360.0)):
        west, east = float(vals.min()), float(vals.max())
        if best is None or east - west < best[2]:
            best = (west, east, east - west)
    return best


def _covers_globe(lon: xr.DataArray, lat: xr.DataArray) -> bool:
    """Whether the points span (nearly) the whole globe, whatever the longitude convention."""
    lat_vals = np.asarray(lat, dtype=float)
    lat_vals = lat_vals[np.isfinite(lat_vals)]
    if lat_vals.size == 0:
        return True
    return bool(_lon_layout(lon)[2] > 300.0 and np.ptp(lat_vals) > 100.0)


def _regional_projection(proj: ccrs.Projection, lon: NDArray, lat: NDArray) -> ccrs.Projection:
    """A conformal projection centred on a regional domain, in place of plain lat / lon.

    Lambert conformal at mid and high latitudes (the projection of limited-area models such
    as CERRA), Mercator near or across the equator.  Regions with a projection of their own
    (e.g. polar), and wide latitude bands (``tropics``, ``nhem``), keep *proj*.
    """
    if not isinstance(proj, ccrs.PlateCarree):
        return proj
    lat = np.asarray(lat, dtype=float)
    lat = lat[np.isfinite(lat)]
    west, east, span = _lon_layout(lon)
    if lat.size == 0 or span > 180.0:
        return proj
    south, north = float(lat.min()), float(lat.max())
    centre_lon = (west + east) / 2.0
    centre_lon = ((centre_lon + 180.0) % 360.0) - 180.0
    if south < 0.0 < north or min(abs(south), abs(north)) < 15.0:
        return ccrs.Mercator(central_longitude=centre_lon)
    step = (north - south) / 6.0
    parallels = (south + step, north - step) if north - south > 1.0 else (south, north)
    cutoff = south - 10.0 if north > 0 else north + 10.0
    return ccrs.LambertConformal(
        central_longitude=centre_lon,
        central_latitude=(south + north) / 2.0,
        standard_parallels=parallels,
        cutoff=float(np.clip(cutoff, -89.0, 89.0)),
    )


def _map_extent(
    proj: ccrs.Projection, lon: NDArray, lat: NDArray, is_global: bool
) -> tuple[list[float] | None, float]:
    """Extent (in *proj* coordinates, None for the whole globe) and width / height of a map.

    A regional map is framed on its points in the map's own projection, with a small
    margin, so that it has no empty bands.
    """
    (gx0, gx1), (gy0, gy1) = proj.x_limits, proj.y_limits
    if is_global:
        return None, (gx1 - gx0) / (gy1 - gy0)
    xyz = proj.transform_points(ccrs.PlateCarree(), np.ravel(lon), np.ravel(lat))
    x, y = xyz[:, 0], xyz[:, 1]
    ok = np.isfinite(x) & np.isfinite(y)
    if not ok.any():
        return None, (gx1 - gx0) / (gy1 - gy0)
    x0, x1, y0, y1 = x[ok].min(), x[ok].max(), y[ok].min(), y[ok].max()
    margin_x, margin_y = 0.015 * (x1 - x0), 0.015 * (y1 - y0)
    x0, x1 = max(x0 - margin_x, gx0), min(x1 + margin_x, gx1)
    y0, y1 = max(y0 - margin_y, gy0), min(y1 + margin_y, gy1)
    aspect = (x1 - x0) / (y1 - y0) if y1 > y0 else 2.0
    # up to the 6:1 of a tropical band
    return [float(x0), float(x1), float(y0), float(y1)], float(np.clip(aspect, 0.4, 6.5))


def _area_fraction(lon: NDArray, lat: NDArray, is_global: bool) -> float:
    """Fraction of the sphere's area inside the points' lat / lon box (1 for a global map)."""
    if is_global:
        return 1.0
    lat = np.asarray(lat, dtype=float)
    lat = lat[np.isfinite(lat)]
    if lat.size == 0:
        return 1.0
    span = np.deg2rad(_lon_layout(lon)[2])
    band = np.sin(np.deg2rad(lat.max())) - np.sin(np.deg2rad(lat.min()))
    return float(np.clip(span * band / (4.0 * np.pi), 1e-4, 1.0))


# Nature-style figure theme of the maps: a Helvetica-like sans-serif at 7-8 pt, hairlines.
_MAP_FONTS = [
    f
    for f in ("Arial", "Helvetica", "Nimbus Sans", "Liberation Sans", "DejaVu Sans")
    if f in {font.name for font in font_manager.fontManager.ttflist}
] or ["sans-serif"]


def _map_rc(plotter_cfg: dict) -> dict:
    """rcParams of the maps; the configured ``font_type`` / ``font_size`` take precedence."""
    size = plotter_cfg.get("font_size") or 7
    family = plotter_cfg.get("font_type")
    rc = {
        "font.size": size,
        "axes.titlesize": size + 1,
        "axes.linewidth": 0.5,
        "xtick.labelsize": size - 0.5,
        "ytick.labelsize": size - 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "savefig.facecolor": "white",
    }
    if family:
        rc["font.family"] = family
    else:
        rc["font.family"] = "sans-serif"
        rc["font.sans-serif"] = _MAP_FONTS + list(mpl.rcParams["font.sans-serif"])
    return rc


def _add_map_features(ax, is_global: bool) -> None:
    """Hairline coastlines (resolution by extent), country borders on regional maps, frame."""
    try:
        ax.coastlines(resolution="110m" if is_global else "50m", linewidth=0.4, color="0.15")
    except Exception:
        _logger.warning("Could not add coastlines to plot; continuing without them.")
    if not is_global:
        try:
            borders = cfeature.NaturalEarthFeature(
                "cultural", "admin_0_boundary_lines_land", "10m", facecolor="none"
            )
            ax.add_feature(borders, edgecolor="0.45", linewidth=0.25)
        except Exception:
            _logger.debug("Country borders unavailable; continuing without them.")
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)
        spine.set_edgecolor("0.2")


def _add_gridlines(ax, is_global: bool) -> None:
    """A faint graticule; labelled (left and bottom) on regional maps only."""
    style = {"linestyle": "-", "color": "0.6", "linewidth": 0.25, "alpha": 0.6}
    if is_global:
        ax.gridlines(
            draw_labels=False,
            xlocs=np.arange(-180, 181, 60),
            ylocs=np.arange(-90, 91, 30),
            **style,
        )
        return
    try:
        gl = ax.gridlines(draw_labels=True, x_inline=False, y_inline=False, **style)
        gl.top_labels = gl.right_labels = False
        gl.rotate_labels = False
        gl.xlabel_style = gl.ylabel_style = {
            "size": mpl.rcParams["xtick.labelsize"],
            "color": "0.3",
        }
        gl.xpadding = gl.ypadding = 3
    except Exception:
        ax.gridlines(draw_labels=False, **style)


def _colorbar_extend(values: NDArray, norm: mpl.colors.Normalize) -> str:
    """Colorbar arrows for the values beyond its range: ``neither``, ``min``, ``max``, ``both``."""
    finite = values[np.isfinite(values)]
    if finite.size == 0 or norm.vmin is None or norm.vmax is None:
        return "neither"
    below, above = bool(finite.min() < norm.vmin), bool(finite.max() > norm.vmax)
    if below and above:
        return "both"
    return "min" if below else "max" if above else "neither"


class Plotter:
    """
    Contains all basic plotting functions.
    """

    def __init__(self, plotter_cfg: dict, output_basedir: str | Path, stream: str | None = None):
        """
        Initialize the Plotter class.

        Parameters
        ----------
        plotter_cfg:
            Configuration dictionary containing basic information for plotting.
            Expected keys are:
                - image_format: Format of the saved images (e.g., 'png', 'pdf', etc.)
                - dpi_val: DPI value for the saved images
                - fig_size: Size of the figure (width, height) in inches
                - tokenize_spacetime: If True, all valid times will be plotted in one plot
        output_basedir:
            Base directory under which the plots will be saved.
            Expected scheme `<results_base_dir>/<run_id>`.
        stream:
            Stream identifier for which the plots will be created.
            It can also be set later via update_data_selection.
        """
        # Plotters are constructed inside loky worker processes, which do not
        # inherit rcParams set in the parent — apply font settings here.
        apply_font_settings(plotter_cfg)

        _logger.debug(f"Taking cartopy paths from {work_dir}")

        self.image_format = plotter_cfg.get("image_format")
        self.animation_format = plotter_cfg.get("animation_format")
        self.dpi_val = plotter_cfg.get("dpi_val")
        self.fig_size = plotter_cfg.get("fig_size")
        # font settings of the map theme (``_map_rc``)
        self.font_cfg = {k: plotter_cfg.get(k) for k in ("font_size", "font_type")}
        self.fps = plotter_cfg.get("fps")
        self.regions = plotter_cfg.get("regions")
        self.log_x = plotter_cfg.get("log_x", False)
        self.log_y = plotter_cfg.get("log_y", False)
        self.n_bins = plotter_cfg.get("n_bins", 50)
        _download_cartopy_off(enabled=True)
        self.plot_subtimesteps = plotter_cfg.get(
            "plot_subtimesteps", False
        )  # True if plots are created for each valid time separately
        self.run_id = output_basedir.name

        self.out_plot_basedir = Path(output_basedir) / "plots"

        if not os.path.exists(self.out_plot_basedir):
            _logger.info(f"Creating dir {self.out_plot_basedir}")
            os.makedirs(self.out_plot_basedir, exist_ok=True)

        self.sample = None
        self.stream = stream
        self.fstep = None
        self.select = {}

    def update_data_selection(self, select: dict):
        """
        Set the selection for the plots. This will be used to filter the data for plotting.

        Parameters
        ----------
        select:
            Dictionary containing the selection criteria. Expected keys are:
                - "sample": Sample identifier
                - "stream": Stream identifier
                - "forecast_step": Forecast step identifier
        """
        self.select = select

        if "sample" not in select:
            _logger.warning("No sample in the selection. Might lead to unexpected results.")
        else:
            self.sample = select["sample"]
            # "all_samples" is a proxy for across-samples aggregation;
            # remove it from self.select so it won't be used in .sel()
            if select["sample"] == "all_samples":
                self.select.pop("sample")

        if "stream" not in select:
            _logger.warning("No stream in the selection. Might lead to unexpected results.")
        else:
            self.stream = select["stream"]

        if "forecast_step" not in select:
            _logger.warning("No forecast_step in the selection. Might lead to unexpected results.")
        else:
            self.fstep = select["forecast_step"]

        return self

    def clean_data_selection(self):
        """
        Clean the data selection by resetting all selected values.
        """
        self.sample = None
        self.stream = None
        self.fstep = None

        self.select = {}
        return self

    def select_from_da(self, da: xr.DataArray, selection: dict) -> xr.DataArray:
        """
        Select data from an xarray DataArray based on given selectors.

        Parameters
        ----------
        da:
            xarray DataArray to select data from.
        selection:
            Dictionary of selectors where keys are coordinate names and values are the values to
            select.

        Returns
        -------
            xarray DataArray with selected data.
        """
        for key, value in selection.items():
            if key not in da.coords and key not in da.dims:
                # Key is not a coordinate or dimension of this DataArray
                # (e.g. "stream" is used for file-naming only). Skip it.
                continue
            elif key in da.coords and key not in da.dims:
                # Coordinate like 'sample' aligned to another dim
                da = da.where(da[key] == value, drop=True)
            else:
                # Scalar coord or dim coord (e.g., 'forecast_step', 'channel')
                da = da.sel({key: value})
        return da

    def create_histograms(
        self,
        target: xr.DataArray,
        preds: xr.DataArray,
        variables: list,
        select: dict,
        tag: str = "",
        ranges: dict | None = None,
    ) -> list[str]:
        """
        Plot histogram of target vs predictions for each variable and valid time in the DataArray.

        Parameters
        ----------
        target: xr.DataArray
            Target sample for a specific (stream, sample, fstep)
        preds: xr.DataArray
            Predictions sample for a specific (stream, sample, fstep)
        variables: list
            List of variables to be plotted
        select: dict
            Selection to be applied to the DataArray
        tag: str
            Any tag you want to add to the plot

        Returns
        -------
            List of plot names for the saved histograms.
        """
        plot_names = []

        self.update_data_selection(select)

        # Basic histogram output directory for this stream
        hist_output_dir = self.get_hist_output_dir()

        if not os.path.exists(hist_output_dir):
            _logger.info(f"Creating dir {hist_output_dir}")
            os.makedirs(hist_output_dir, exist_ok=True)

        for region in self.regions:
            if region != "global":
                bbox = RegionBoundingBox.from_region_name(region)
                reg_target = bbox.apply_mask(target)
                reg_preds = bbox.apply_mask(preds)
            else:
                reg_target = target
                reg_preds = preds

            for var in variables:
                select_var = self.select | {"channel": var}

                targ, prd = (
                    self.select_from_da(reg_target, select_var),
                    self.select_from_da(reg_preds, select_var),
                )

                # Remove NaNs
                targ = targ.dropna(dim="ipoint")
                prd = prd.dropna(dim="ipoint")
                assert targ.size > 0, "Data array must not be empty or contain only NAs"
                assert prd.size > 0, "Data array must not be empty or contain only NAs"

                if self.plot_subtimesteps and str(self.sample) != "all_samples":
                    ntimes_unique = len(np.unique(targ.valid_time))
                    _logger.debug(
                        f"Creating histograms for {ntimes_unique} valid times of variable {var}."
                    )

                    groups = zip(
                        targ.groupby("valid_time"), prd.groupby("valid_time"), strict=False
                    )
                else:
                    _logger.debug(f"Plotting histogram for all valid times of {var}")

                    groups = [((None, targ), (None, prd))]  # wrap once with dummy valid_time

                for (valid_time, targ_t), (_, prd_t) in groups:
                    if valid_time is not None:
                        _logger.debug(f"Plotting histogram for {var} at valid_time {valid_time}")
                    var_range = ranges.get(var, {}) if ranges else {}
                    name = self.plot_histogram(
                        targ_t,
                        prd_t,
                        hist_output_dir,
                        var,
                        tag=tag,
                        region=region,
                        xlim=(var_range.get("vmin"), var_range.get("vmax")),
                    )
                    plot_names.append(name)

        self.clean_data_selection()

        return plot_names

    def plot_histogram(
        self,
        target_data: xr.DataArray,
        pred_data: xr.DataArray,
        hist_output_dir: Path,
        varname: str,
        tag: str = "",
        region: str = "",
        xlim: tuple | None = None,
    ) -> str:
        """
        Plot a histogram comparing target and prediction data for a specific variable.

        Parameters
        ----------
        target_data: xr.DataArray
            DataArray containing the target data for the variable.
        pred_data: xr.DataArray
            DataArray containing the prediction data for the variable.
        hist_output_dir: Path
            Directory where the histogram will be saved.
        varname: str
            Name of the variable to be plotted.
        tag: str
            Any tag you want to add to the plot.

        Returns
        -------
            Name of the saved plot file.
        """
        tar_vals = np.asarray(target_data).ravel()
        prd_vals = np.asarray(pred_data).ravel()
        bins = histogram_bins(xlim, self.n_bins, np.concatenate([tar_vals, prd_vals]))

        # For "all_samples" (across-samples) histograms, omit the valid_time from the name
        if str(self.sample) == "all_samples":
            valid_time = None
        else:
            valid_time = (
                target_data["valid_time"][0]
                .values.astype("datetime64[m]")
                .astype(datetime.datetime)
                .strftime("%Y-%m-%dT%H%M")
            )
        name = histogram_name(
            self.run_id, tag, self.sample, valid_time, self.stream, region, varname, self.fstep
        )
        draw_histogram(
            bins,
            np.histogram(tar_vals, bins=bins)[0],
            np.histogram(prd_vals, bins=bins)[0],
            DistStats.from_array(tar_vals),
            DistStats.from_array(prd_vals),
            wd(tar_vals, prd_vals),
            hist_output_dir / f"{name}.{self.image_format}",
            f"{self.stream}, {varname} : fstep = {self.fstep:03}",
            varname,
            self.fig_size,
            self.log_x,
            self.log_y,
        )
        return name

    def create_maps_per_sample(
        self,
        data: xr.DataArray,
        variables: list,
        select: dict,
        tag: str = "",
        map_kwargs: dict | None = None,
    ) -> list[str]:
        """
        Plot 2D map for each variable and valid time in the DataArray.

        Parameters
        ----------
        data: xr.DataArray
            DataArray for a specific (stream, sample, fstep)
        variables: list
            List of variables to be plotted
        label: str
            Any tag you want to add to the plot
        select: dict
            Selection to be applied to the DataArray
        tag: str
            Any tag you want to add to the plot. Note: This is added to the plot directory.
        map_kwargs: dict
            Additional keyword arguments for the map.
            Known keys are:
                - marker_size: base size of the marker (default is 1)
                - scale_marker_size: if True, the marker size will be scaled based on latitude
                  (default is False)
                - marker: marker style (default is 'o')
            Unknown keys will be passed to the scatter plot function.

        Returns
        -------
            List of plot names for the saved maps.
        """
        self.update_data_selection(select)

        # copy stream plotting options, not specific to any variable
        map_kwargs_stream = {
            key: value
            for key, value in (map_kwargs or {}).items()
            if not isinstance(value, oc.DictConfig)
        }

        # Basic map output directory for this stream
        map_output_dir = self.get_map_output_dir(tag)

        if not os.path.exists(map_output_dir):
            _logger.info(f"Creating dir {map_output_dir}")
            os.makedirs(map_output_dir, exist_ok=True)

        for region in self.regions:
            if region != "global":
                bbox = RegionBoundingBox.from_region_name(region)
                reg_data = bbox.apply_mask(data)
            else:
                reg_data = data

            plot_names = []
            for var in variables:
                select_var = self.select | {"channel": var}
                da = self.select_from_da(reg_data, select_var).compute()

                if self.plot_subtimesteps:
                    ntimes_unique = len(np.unique(da.valid_time))
                    _logger.debug(f"Creating maps for variable {var} - {tag}")
                    if ntimes_unique == 0:
                        _logger.warning(
                            f"No valid times found for variable {var} - {tag}. Skipping."
                        )
                        continue
                    groups = da.groupby("valid_time")
                else:
                    _logger.debug(f"Creating maps for variable {var} - {tag}")
                    groups = [(None, da)]  # single dummy group

                for valid_time, da_t in groups:
                    if valid_time is not None:
                        _logger.debug(f"Plotting map for {var} at valid_time {valid_time}")

                    da_t = da_t.dropna(dim="ipoint")
                    if da_t.size == 0:
                        _logger.warning(
                            f"Data array for {var} at valid_time {valid_time} is empty after "
                            f"dropping NAs. Skipping this plot."
                        )
                        continue

                    name = self.scatter_plot(
                        da_t,
                        map_output_dir,
                        var,
                        region,
                        tag=tag,
                        map_kwargs=self._match_glob_kwargs(map_kwargs, var) | map_kwargs_stream,
                        title=self.get_map_title(var, valid_time, da_t, tag=tag),
                    )
                    plot_names.append(name)

        self.clean_data_selection()

        return plot_names

    # glob pattern resolution
    @staticmethod
    def _match_glob_kwargs(map_kwargs: dict | None, var: str) -> dict:
        """Resolve variable-specific plotting options, supporting exact and glob keys.

        Keys under a stream section may be either:
          - an exact channel name, e.g. "tp_imerg_0"
          - a glob pattern containing one of ``* ? [ ]``, e.g. "tp_*"

        All matching glob patterns are merged first (in config order), then the
        exact channel key is merged on top, so an exact key overrides glob
        values on key conflicts while non-conflicting keys from both are kept.
        """
        if map_kwargs is None:
            return {}

        resolved: dict = {}

        # merge glob/pattern keys
        for key, value in map_kwargs.items():
            if not isinstance(value, oc.DictConfig | dict):
                continue
            k = str(key)
            if any(ch in k for ch in "*?[]") and fnmatch.fnmatch(var, k):
                resolved |= dict(value)

        # override with exact key if present
        exact = map_kwargs.get(var)
        if isinstance(exact, oc.DictConfig | dict):
            resolved |= dict(exact)

        return resolved

    # map_kwargs parsing
    @staticmethod
    def _parse_map_kwargs(map_kwargs: dict | None, stream: str | None) -> dict:
        """Extract known plotting keys from *map_kwargs*, returning a structured dict.

        Unknown keys are kept under ``"extra"`` and forwarded to ``ax.scatter``.

        Parameters
        ----------
        map_kwargs : dict or None
            Raw keyword arguments from the caller. Known keys (``marker_size``,
            ``scale_marker_size``, ``marker``, ``vmin``, ``vmax``, ``colormap``,``colors``,
            ``use_datashader``, ``levels``, ``colorbar_scale``, ``colorbar_label``,
            ``map_projection`` and
            HEALPix-related keys) are
            extracted; remaining keys are collected under ``"extra"``.
        stream : str or None
            Stream name used to look up the default marker size when
            ``marker_size`` is not provided in *map_kwargs*.

        Returns
        -------
        dict
            Structured dictionary with the following keys:
                - marker_size_base (float)
                - scale_marker_size (bool)
                - marker (str)
                - vmin, vmax (float or None)
                - cmap (matplotlib.colors.Colormap)
                - colors (list or None)
                - use_datashader (bool)
                - norm (matplotlib.colors.Normalize or BoundaryNorm)
                - add_healpix_grid (bool) and related healpix_* keys
                - extra (dict) – leftover kwargs for ``ax.scatter``
        """
        kw = map_kwargs.copy() if map_kwargs is not None else {}
        # range keys of the other map kinds (array_utils.bias_ranges / common_ranges "std_"):
        # already resolved into vmin / vmax for this map, not matplotlib keywords
        for key in ("bias_vmax", "std_vmin", "std_vmax"):
            kw.pop(key, None)

        parsed = {
            "marker_size_base": kw.pop(
                "marker_size", DefaultMarkerSize.get_marker_size(stream) if stream else 0.5
            ),
            "scale_marker_size": kw.pop("scale_marker_size", False),
            "marker": kw.pop("marker", "o"),
            "vmin": kw.pop("vmin", None),
            "vmax": kw.pop("vmax", None),
            "cmap": kw.pop("colormap", "coolwarm"),
            "colors": kw.pop("colors", None),
            "use_datashader": kw.pop("use_datashader", False),
            "levels": kw.pop("levels", None),
            "colorbar_scale": kw.pop("colorbar_scale", "linear"),
            "colorbar_label": kw.pop("colorbar_label", None),
            "map_projection": kw.pop("map_projection", "auto"),
            # HEALPix grid
            "add_healpix_grid": kw.pop("add_healpix_grid", False),
            "healpix_nside": kw.pop("healpix_nside", 4),
            "healpix_color": kw.pop("healpix_color", "black"),
            "healpix_linewidth": kw.pop("healpix_linewidth", 0.2),
            "healpix_step": kw.pop("healpix_step", 64),
            "healpix_linestyle": kw.pop("healpix_linestyle", "-"),
        }

        parsed["extra"] = kw  # remaining kwargs forwarded to scatter
        return parsed

    @staticmethod
    def _resolve_cmap(opts: dict, tag: str) -> mpl.colors.Colormap:
        """Resolve the colormap for the plot.

        Parameters
        ----------
        opts : dict
            Parsed map kwargs from ``_parse_map_kwargs``.
        tag : str
            Plot tag (e.g. ``'targets'``, ``'preds'``, ``'bias'``, ``'score_maps_<metric>'``).

        Returns
        -------
        matplotlib.colors.Colormap
            The resolved colormap.
        """

        # Score maps get their colormap with their options (score_maps.score_map_kwargs).
        # Bias maps always use coolwarm for visual consistency (overrides config)
        if str(tag).startswith("bias"):
            return plt.get_cmap("coolwarm")
        # Explicit colors take precedence over colormap
        elif isinstance(opts["colors"], oc.listconfig.ListConfig):
            return mpl.colors.ListedColormap(list(opts["colors"]))
        # Otherwise use the specified colormap (default "coolwarm")
        else:
            return plt.get_cmap(opts["cmap"])

    @staticmethod
    def _resolve_norm(opts: dict, tag: str) -> mpl.colors.Normalize:
        """Resolve the colorbar scale and build color normalisation.

        Parameters
        ----------
        opts : dict
            Parsed map kwargs from ``_parse_map_kwargs``.
        tag : str
            Plot tag (e.g. ``'targets'``, ``'preds'``, ``'bias'``).

        Returns
        -------
        matplotlib.colors.Normalize
            LogNorm, SymLogNorm, BoundaryNorm or linear Normalize.
        """

        is_bias = str(tag).startswith("bias")
        vmin, vmax = opts["vmin"], opts["vmax"]

        scale = opts["colorbar_scale"]
        if scale not in {"linear", "log", "symlog"}:
            _logger.warning("Unknown colorbar_scale=%r. Falling back to linear.", scale)
            scale = "linear"

        # Bias maps are always signed, use symlog instead of plain log
        if scale != "linear" and is_bias:
            scale = "symlog"

        # Explicit levels override continuous norm (preds/targets only)
        if isinstance(opts["levels"], oc.listconfig.ListConfig) and not is_bias:
            return mpl.colors.BoundaryNorm(opts["levels"], opts["cmap"].N, extend="both")

        if scale == "log" and vmin is not None and vmin > 0:
            return mpl.colors.LogNorm(vmin=vmin, vmax=vmax)
        elif scale == "log" and vmin is not None and vmin <= 0:
            _logger.warning(
                "colorbar_scale='log' but vmin=%.3g <= 0; falling back to linear norm.",
                vmin,
            )

        # Symlog (default for bias maps with non-linear scale)
        if scale == "symlog" and vmin is not None and vmax is not None:
            vmax_abs = max(abs(float(vmin)), abs(float(vmax)))
            linthresh = max(vmax_abs * 1e-3, 1e-8)
            return mpl.colors.SymLogNorm(linthresh=linthresh, vmin=vmin, vmax=vmax)

        return mpl.colors.Normalize(vmin=vmin, vmax=vmax, clip=False)

    # rendering backends
    @staticmethod
    def _render_datashader(ax, proj, data, norm, cmap, marker_size_base):
        """Rasterise points with datashader and display via imshow.

        Bypasses ``dsshow`` because it calls ``get_xlim()``/``get_ylim()``
        which return infinity on cartopy GeoAxes with non-PlateCarree
        projections. Instead rasterises manually with ``ds.Canvas``.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            GeoAxes on which to render the rasterised image.
        proj : cartopy.crs.Projection
            The map projection used by *ax*.
        data : xr.DataArray
            DataArray with ``lon``, ``lat`` coordinates and scalar values.
        norm : matplotlib.colors.Normalize
            Colour normalisation instance.
        cmap : matplotlib.colors.Colormap
            Colourmap for the rendered image.
        marker_size_base : float
            Base marker size (reserved for future tuning).

        Returns
        -------
        matplotlib.image.AxesImage
            The artist returned by ``ax.imshow``, suitable for ``plt.colorbar``.
        """
        projected = proj.transform_points(
            ccrs.PlateCarree(),
            np.asarray(data["lon"], dtype=np.float64),
            np.asarray(data["lat"], dtype=np.float64),
        )
        df = pd.DataFrame(
            {
                "x": projected[:, 0],
                "y": projected[:, 1],
                "val": np.asarray(data.values, dtype=np.float64),
            }
        )
        df = df.dropna(subset=["x", "y"])

        x_range = (float(df["x"].min()), float(df["x"].max()))
        y_range = (float(df["y"].min()), float(df["y"].max()))

        # Determine raster resolution from the figure size + dpi
        fig = ax.get_figure()
        bbox = ax.get_position()
        plot_width = int(fig.get_figwidth() * fig.dpi * bbox.width)
        plot_height = int(fig.get_figheight() * fig.dpi * bbox.height)

        # Adapt resolution to point density so every pixel is filled.
        n_pts = len(df)
        effective_side = max(int(0.8 * np.sqrt(n_pts)), 100)

        # The canvas should not exceed the effective grid resolution —
        # going higher creates empty pixels that show as white bands.
        plot_width = min(plot_width, effective_side * 2)
        plot_height = min(plot_height, effective_side)

        cvs = ds.Canvas(
            plot_width=plot_width,
            plot_height=plot_height,
            x_range=x_range,
            y_range=y_range,
        )
        agg = cvs.points(df, "x", "y", agg=ds.mean("val"))

        # Fill small NaN gaps (isolated empty pixels between data rows)
        # with nearest-neighbour interpolation so no white bands remain.

        raw = agg.values.astype(np.float64)
        mask = np.isnan(raw)
        if mask.any() and not mask.all():
            from scipy.interpolate import NearestNDInterpolator

            yy, xx = np.where(~mask)
            interp = NearestNDInterpolator(list(zip(xx, yy, strict=False)), raw[~mask])
            yy_m, xx_m = np.where(mask)
            # Only fill pixels whose nearest valid neighbour is within 2 pixels
            filled = raw.copy()
            filled[mask] = interp(xx_m, yy_m)
            # Limit fill distance: re-mask pixels far from any data
            from scipy.ndimage import binary_dilation

            data_mask = ~mask
            dilated = binary_dilation(data_mask, iterations=2)
            filled[~dilated] = np.nan
            raw = filled

        vals = np.flipud(raw)
        masked = np.ma.masked_invalid(vals)

        artist = ax.imshow(
            masked,
            extent=[x_range[0], x_range[1], y_range[0], y_range[1]],
            origin="upper",
            aspect="auto",
            transform=proj,
            interpolation="bilinear",
            norm=norm,
            cmap=cmap,
        )
        return artist

    @staticmethod
    def _render_scatter(ax, data, norm, cmap, marker_size, marker, extra_kwargs):
        """Render points with matplotlib scatter and return the artist.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            GeoAxes on which to render the scatter points.
        data : xr.DataArray
            DataArray with ``lon``, ``lat`` coordinates and scalar values.
        norm : matplotlib.colors.Normalize
            Colour normalisation instance.
        cmap : matplotlib.colors.Colormap
            Colourmap for the scatter points.
        marker_size : float or np.typing.NDArray
            Marker size(s) in matplotlib scatter units (pt²).
        marker : str
            Marker style (e.g. ``'o'``, ``'s'``).
        extra_kwargs : dict
            Additional keyword arguments forwarded to ``ax.scatter``.

        Returns
        -------
        matplotlib.collections.PathCollection
            The scatter artist, suitable for ``plt.colorbar``.
        """
        # plain arrays: given a DataArray whose first values are NaN, matplotlib's search
        # for the first finite colour value iterates it one element at a time (minutes)
        return ax.scatter(
            data["lon"].values,
            data["lat"].values,
            c=data.values,
            norm=norm,
            cmap=cmap,
            s=marker_size,
            marker=marker,
            transform=ccrs.PlateCarree(),
            linewidths=0.0,
            rasterized=True,
            **extra_kwargs,
        )

    # filename builder
    def _build_map_filename(self, varname: str, regionname: str, tag: str, data: xr.DataArray):
        """Build the canonical filename parts list for a map plot.

        Parameters
        ----------
        varname : str
            Name of the variable being plotted.
        regionname : str
            Name of the geographical region.
        tag : str
            Additional tag inserted into the filename.
        data : xr.DataArray
            DataArray used to extract ``valid_time`` for the filename.

        Returns
        -------
        str
            Joined filename string (without extension).
        """
        parts = ["map", self.run_id, tag]

        if self.sample is not None:
            parts.append(str(self.sample))

        if "valid_time" in data.coords:
            valid_time = data["valid_time"][0].values
            if ~np.isnat(valid_time):
                parts.append(
                    valid_time.astype("datetime64[m]")
                    .astype(datetime.datetime)
                    .strftime("%Y-%m-%dT%H%M")
                )

        if self.stream:
            parts.append(self.stream)

        parts.append(regionname)
        parts.append(varname)

        if self.fstep is not None:
            parts.append(f"{self.fstep:03d}")

        return "_".join(filter(None, parts))

    def scatter_plot(
        self,
        data: xr.DataArray,
        map_output_dir: Path,
        varname: str,
        regionname: str | None,
        tag: str = "",
        map_kwargs: dict | None = None,
        title: str | None = None,
    ):
        """Plot a 2D map for a data array using scatter (or datashader).

        Parameters
        ----------
        data : xr.DataArray
            DataArray to be plotted.
        map_output_dir : Path
            Directory where the map will be saved.
        varname : str
            Name of the variable to be plotted.
        regionname : str
            Name of the region to be plotted.
        tag : str
            Any tag you want to add to the plot.
        map_kwargs : dict | None
            Additional keyword arguments for the map.
        title : str | None
            Title for the plot.

        Returns
        -------
        str
            Name of the saved plot file (without directory or extension).
        """
        with mpl.rc_context(_map_rc(self.font_cfg)):
            return self._draw_map(data, map_output_dir, varname, regionname, tag, map_kwargs, title)

    def _draw_map(
        self,
        data: xr.DataArray,
        map_output_dir: Path,
        varname: str,
        regionname: str | None,
        tag: str,
        map_kwargs: dict | None,
        title: str | None,
    ) -> str:
        """Draw and save one map (``scatter_plot``, within the map theme)."""
        # parse kwargs
        opts = self._parse_map_kwargs(map_kwargs, self.stream)

        data = data.squeeze()
        assert data["lon"].shape == data["lat"].shape == data.shape, (
            f"Scatter plot:: Data shape do not match. Shapes: "
            f"lon {data['lon'].shape}, lat {data['lat'].shape}, data {data.shape}."
        )

        proj = ccrs.PlateCarree()
        has_region_box = False
        if regionname:
            try:
                # This uses the method already available in RegionBoundingBox
                bbox = RegionBoundingBox.from_region_name(regionname)
                proj = bbox.projection
                has_region_box = regionname != "global"
            except ValueError:
                # If regionname isn't in the library, fall back to PlateCarree
                _logger.warning(f"Region '{regionname}' not found in library, using PlateCarree.")
                proj = ccrs.PlateCarree()

        # A global map only for global data: a limited-area stream (e.g. CERRA) plotted for
        # the "global" region is framed on its own domain instead of a world map.
        lon, lat = data["lon"].values, data["lat"].values
        is_global = regionname == "global" and _covers_globe(lon, lat)
        if regionname == "global" and not is_global:
            proj = ccrs.PlateCarree()
        # Limited-area data without a regional box of its own (e.g. CERRA for "global") is
        # drawn in a conformal projection centred on it, a compact map instead of a wide
        # lat / lon strip; regions with a box keep their projection.  ``map_projection``
        # ("latlon" / "conformal") forces either.
        mode = opts["map_projection"]
        if mode not in ("auto", "latlon", "conformal"):
            _logger.warning(f"Unknown map_projection={mode!r}; using 'auto'.")
            mode = "auto"
        if not is_global and (mode == "conformal" or (mode == "auto" and not has_region_box)):
            proj = _regional_projection(proj, lon, lat)
        extent, aspect = _map_extent(proj, lon, lat, is_global)

        # The figure takes the map's own shape, so wide and tall regions fill it; its size
        # depends only on the region, so all frames of a video match.
        fig = plt.figure(
            figsize=self._map_figsize(aspect, labelled=not is_global),
            dpi=self.dpi_val,
            constrained_layout=True,
            facecolor="white",
        )
        ax = fig.add_subplot(1, 1, 1, projection=proj)
        _add_map_features(ax, is_global)

        if opts["vmin"] is None or opts["vmax"] is None:
            valid_vals = data.values[np.isfinite(data.values)]
            if valid_vals.size > 0:
                p_lo, p_hi = np.percentile(valid_vals, [5, 95])
                if opts["vmin"] is None:
                    opts["vmin"] = float(p_lo)
                if opts["vmax"] is None:
                    opts["vmax"] = float(p_hi)

        # resolve cmap and norm based on options and tag
        opts["cmap"] = self._resolve_cmap(opts, tag)
        opts["norm"] = self._resolve_norm(opts, tag)

        if extent is None:
            ax.set_global()
        else:
            ax.set_extent(extent, crs=proj)

        # render points
        if opts["use_datashader"] and HAS_DATASHADER:
            self._render_datashader(
                ax, proj, data, opts["norm"], opts["cmap"], opts["marker_size_base"]
            )
        else:
            if opts["use_datashader"] and not HAS_DATASHADER:
                _logger.warning(
                    "use_datashader=True but datashader is not installed. "
                    "Falling back to scatter. Install with: pip install datashader"
                )
            marker_size = DefaultMarkerSize.auto_marker_size(
                n_points=data.size,
                fig_width_in=fig.get_figwidth(),
                fig_height_in=fig.get_figheight(),
                stream_default=opts["marker_size_base"],
                scale=opts["scale_marker_size"],
                lat=data["lat"],
                area_fraction=_area_fraction(lon, lat, is_global),
            )

            self._render_scatter(
                ax, data, opts["norm"], opts["cmap"], marker_size, opts["marker"], opts["extra"]
            )

        # overlays
        if opts["add_healpix_grid"]:
            lc = self.healpixlines(
                opts["healpix_nside"],
                opts["healpix_color"],
                opts["healpix_linewidth"],
                opts["healpix_step"],
                opts["healpix_linestyle"],
            )
            ax.add_collection(lc)
        else:
            _add_gridlines(ax, is_global)

        cbar = fig.colorbar(
            mpl.cm.ScalarMappable(norm=opts["norm"], cmap=opts["cmap"]),
            ax=ax,
            orientation="horizontal",
            shrink=0.55,
            aspect=35,
            pad=0.02 if is_global else 0.04,
            extend=_colorbar_extend(data.values, opts["norm"]),
            extendfrac=0.03,
        )
        units = data.attrs.get("units")
        label = opts["colorbar_label"] or str(varname)
        cbar.set_label(f"{label} ({units})" if units else label, labelpad=2)
        cbar.ax.tick_params(width=0.4, length=2.5, pad=1.5)
        cbar.outline.set_linewidth(0.4)
        if title:
            ax.set_title(title, loc="left", pad=4)

        # save
        name = self._build_map_filename(varname, regionname, tag, data)
        fname = f"{map_output_dir.joinpath(name)}.{self.image_format}"
        _logger.debug(f"Saving map to {fname}")
        plt.savefig(fname, pad_inches=0)
        plt.close()

        return name

    def _map_figsize(self, aspect: float, labelled: bool = False) -> tuple[float, float]:
        """Figure size (inches) of a map whose plot area has width / height *aspect*.

        The width is ``fig_size[0]`` when configured, else a journal double column
        (183 mm); fine structure of dense grids comes from ``dpi_val``.  The height follows
        the map's shape plus room for the title, the colorbar and, on *labelled* (regional)
        maps, the latitude / longitude labels; tall maps are narrowed rather than made
        taller than the width.
        """
        width = float(self.fig_size[0]) if self.fig_size is not None else 183 / 25.4
        if labelled:
            width -= 0.45  # the latitude labels take this much beside the map
        map_height = width / aspect
        if map_height > width:
            map_height = width
            width = map_height * aspect
        if labelled:
            return width + 0.45, map_height + 1.05
        return width, map_height + 0.75

    def healpixlines(
        self, healpix_nside, healpix_color, healpix_linewidth, healpix_step, healpix_linestyle
    ):
        """Create a LineCollection of HEALPix pixel boundaries for overlay on a map.

        Parameters
        ----------
        healpix_nside : int
            HEALPix ``nside`` parameter controlling grid resolution.
        healpix_color : str
            Colour of the grid lines.
        healpix_linewidth : float
            Width of the grid lines in points.
        healpix_step : int
            Number of interpolation points per boundary edge.
        healpix_linestyle : str
            Line style (e.g. ``'-'``, ``'--'``).

        Returns
        -------
        matplotlib.collections.LineCollection
            Collection of HEALPix boundary polygons, ready to be added to a
            cartopy GeoAxes via ``ax.add_collection``.
        """
        hp_grid = HEALPixGrid(nside=healpix_nside, order="ring")
        lon_all, lat_all = hp_grid.boundaries_lonlat(np.arange(hp_grid.npix), step=healpix_step)
        # Ensure closure of polygons
        lon_closed = np.concatenate([lon_all.deg, lon_all.deg[:, 0:1]], axis=1)
        lat_closed = np.concatenate([lat_all.deg, lat_all.deg[:, 0:1]], axis=1)
        # Stack as (N_polys, N_points, 2)
        segments = np.stack([lon_closed, lat_closed], axis=-1)
        # (cartopy handles transform for LineCollection via set_transform)
        lc = LineCollection(
            segments,
            colors=healpix_color,
            linewidths=healpix_linewidth,
            linestyles=healpix_linestyle,
            alpha=0.5,
            zorder=10,
        )
        lc.set_transform(ccrs.PlateCarree())
        return lc

    def get_map_output_dir(self, tag):
        """Return the output directory path for map plots.

        Parameters
        ----------
        tag : str
            Sub-directory tag (e.g. ``'target'``, ``'prediction'``).

        Returns
        -------
        Path
            Resolved directory path: ``<out_plot_basedir>/<stream>/maps/<tag>``.
        """
        return self.out_plot_basedir / self.stream / "maps" / tag

    def get_hist_output_dir(self):
        """Return the output directory path for histogram plots.

        Returns
        -------
        Path
            Resolved directory path: ``<out_plot_basedir>/<stream>/histograms``.
        """
        return self.out_plot_basedir / self.stream / "histograms"

    def get_map_title(self, var, valid_time, data, tag=""):
        """Build the title string for a map plot.

        Parameters
        ----------
        var : str
            Variable name to include in the title.
        valid_time : numpy.datetime64 or None
            Single valid time for the plot. If ``None``, the range is
            extracted from *data*.
        data : xr.DataArray
            DataArray from which to extract ``valid_time`` range when
            *valid_time* is ``None``.
        tag : str
            Plot tag. When ``"targets"``, ``" (target)"`` is appended
            to the title.

        Returns
        -------
        str
            Formatted title string.
        """
        title = f"{self.stream}, {var} : fstep = {self.fstep:03}"
        if tag == "targets":
            title += " (target)"
        if valid_time is not None:
            title += f" ({format_datetime(valid_time)})"
        elif "valid_time" in data.coords:
            valid_time_start = data["valid_time"].values.min()
            valid_time_end = data["valid_time"].values.max()
            if valid_time_start != valid_time_end:
                title += (
                    f" ({format_datetime(valid_time_start)} - {format_datetime(valid_time_end)})"
                )
            else:
                title += f" ({format_datetime(valid_time_start)})"

        return title
