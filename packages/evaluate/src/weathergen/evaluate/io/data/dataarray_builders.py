# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""DataArray construction helpers for WeatherGenZarrReader.get_data.

These functions were formerly @staticmethod methods on WeatherGenZarrReader.
Extracted here so that the reader module stays focused on I/O orchestration.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import earthkit.regrid.db as ekr_db
import numpy as np
import xarray as xr
from earthkit.data import from_source
from earthkit.regrid.gridspec import GridSpec as EkGridSpec
from numpy.typing import NDArray

_logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class EnsembleSelect:
    """Pre-resolved ensemble selection.

    Use :meth:`mean` for the ensemble-mean sentinel,
    :meth:`std` for the ensemble-standard-deviation sentinel,
    or :meth:`from_names` to resolve requested member
    names against the full list stored in zarr.
    """

    labels: list[str]
    indices: list[int]
    is_mean: bool = False
    is_std: bool = False

    # ------ factories ------

    @classmethod
    def mean(cls) -> EnsembleSelect:
        """Sentinel: average over the ensemble axis and drop it."""
        return cls(labels=[], indices=[], is_mean=True)

    @classmethod
    def std(cls) -> EnsembleSelect:
        """Sentinel: standard deviation over the ensemble axis and drop it."""
        return cls(labels=[], indices=[], is_std=True)

    @classmethod
    def from_names(
        cls,
        requested: list[str],
        all_ens: list[str] | None,
    ) -> EnsembleSelect:
        """Resolve *requested* member names into concrete indices.

        Parameters
        ----------
        requested : list[str]
            Requested ensemble members (e.g. ``["ens0", "ens2"]``).
            Pass ``["mean"]`` to get the mean sentinel.
            Pass ``["std"]`` to get the std sentinel.
        all_ens : list[str] | None
            All ensemble member names from the zarr store.

        Returns
        -------
        EnsembleSelect
        """
        if requested == ["mean"]:
            return cls.mean()
        if requested == ["std"]:
            return cls.std()
        if all_ens is not None:
            indices = [all_ens.index(e) for e in requested]
        else:
            indices = list(range(len(requested)))
        return cls(labels=requested, indices=indices)


def build_gridded_dataarrays(
    arrays: dict[str, list[NDArray]],
    samples: list[int],
    read_channels: list[str],
    lat: NDArray,
    lon: NDArray,
    per_sample_valid_times: list[np.datetime64],
    init_times: NDArray,
    forecast_step_val: int,
    ens_select: EnsembleSelect,
    regridder: Regridder | None = None,
    run_id: str = "",
) -> dict[str, xr.DataArray]:
    """Build DataArrays for gridded data by stacking samples along a new axis.

    All samples share the same grid, so np.stack works directly.

    Parameters
    ----------
    arrays : dict[str, list[np.ndarray]]
        Per zarr group, the per-sample arrays, shape (n_ipoints, n_channels[, n_ens]).
    samples : list[int]
        Sample indices.
    read_channels : list[str]
        Channel names.
    lat : np.ndarray
        Latitude array (full grid; sliced to n_ipoints internally).
    lon : np.ndarray
        Longitude array (full grid; sliced to n_ipoints internally).
    per_sample_valid_times : list[np.datetime64]
        One valid_time per sample.  Each sample represents a different
        forecast initialisation, so valid_time differs across samples
        even for the same forecast step.
    init_times : np.ndarray
        Per-sample source interval start times, shape (n_samples,).
    forecast_step_val : int
        Forecast step value to assign as coordinate.
    ens_select : EnsembleSelect
        Pre-resolved ensemble selection (from :meth:`EnsembleSelect.from_names`).
        ``EnsembleSelect.mean()`` → mean; otherwise selects members.
    regridder : Regridder | None
        If provided, regrid each sample before stacking.  The Regridder
        holds the grid options (original_grid, target_grid) internally.

    Returns
    -------
    dict[str, xr.DataArray]
        Per zarr group, the DataArray.
    """
    # Regrid each sample individually (correct n_ipoints per sub-step)
    if regridder is not None:
        arrays, lat, lon = regridder.regrid_dataarrays(arrays, run_id=run_id)

    n_samples = len(samples)
    n_ipoints = next(iter(arrays.values()))[0].shape[0]
    sub_lat = lat[:n_ipoints]
    sub_lon = lon[:n_ipoints]

    # valid_time must be 2D (sample, ipoint) to match the shape produced by
    # get_data() → _force_consistent_grids → xr.concat(dim="sample").
    vt_col = np.array(per_sample_valid_times, dtype="datetime64[ns]")  # (n_samples,)
    valid_time_2d = np.broadcast_to(
        vt_col[:, np.newaxis],  # (n_samples, 1)
        (n_samples, n_ipoints),
    ).copy()  # copy: broadcast arrays are read-only

    base_coords = {
        "sample": samples,
        "ipoint": np.arange(n_ipoints),
        "channel": read_channels,
        "lat": ("ipoint", sub_lat),
        "lon": ("ipoint", sub_lon),
        "valid_time": (("sample", "ipoint"), valid_time_2d),
        "init_times": ("sample", init_times.copy()),
        "forecast_step": forecast_step_val,
    }

    # stacked: (n_samples, n_ipoints, n_channels[, n_ens])
    return {
        group: _build_dataarray(np.stack(per_sample, axis=0), base_coords, ens_select)
        for group, per_sample in arrays.items()
    }


def build_scatter_dataarrays(
    arrays: dict[str, list[NDArray]],
    samples: list[int],
    read_channels: list[str],
    per_sample_valid_times: list[np.datetime64],
    init_times: NDArray,
    forecast_step_val: int,
    ens_select: EnsembleSelect,
    per_sample_coords: list[NDArray | None],
    coords_fallback: NDArray,
    per_sample_obs_times: list[NDArray] | None = None,
) -> dict[str, xr.DataArray]:
    """Build DataArrays for non-gridded (scatter) data.

    Samples may have different ipoint counts, so we concatenate along
    the ipoint dimension — matching the get_data() behavior for scatter data.

    Parameters
    ----------
    arrays : dict[str, list[np.ndarray]]
        Per zarr group, the per-sample arrays.
    samples : list[int]
        Sample indices.
    read_channels : list[str]
        Channel names.
    per_sample_valid_times : list[np.datetime64]
        One representative valid_time per sample (used as fallback when
        per-observation times are not available).
    init_times : np.ndarray
        Per-sample source interval start times.
    forecast_step_val : int
        Forecast step value to assign as coordinate.
    ens_select : EnsembleSelect
        Pre-resolved ensemble selection (from :meth:`EnsembleSelect.from_names`).
        ``EnsembleSelect.mean()`` → mean; otherwise selects members.
    per_sample_coords : list[np.ndarray | None]
        Per-sample coordinate arrays read from zarr (shape (n_ip, 2) each).
        Falls back to coords_fallback when None.
    coords_fallback : np.ndarray
        Reference coords from sample 0, used as fallback.
    per_sample_obs_times : list[np.ndarray] | None
        Per-sample arrays of observation times, shape (n_ip,) each.
        When provided, each observation gets its actual timestamp;
        otherwise the single per_sample_valid_times value is broadcast.

    Returns
    -------
    dict[str, xr.DataArray]
        Per zarr group, the DataArray.
    """
    per_sample_das: dict[str, list[xr.DataArray]] = {group: [] for group in arrays}

    for si, sample in enumerate(samples):
        n_ip = next(iter(arrays.values()))[si].shape[0]

        # Use per-sample coords if available, otherwise fall back to reference
        sc = per_sample_coords[si] if si < len(per_sample_coords) else None
        if sc is not None and len(sc) >= n_ip:
            sample_lat = sc[:n_ip, 0]
            sample_lon = sc[:n_ip, 1]
        elif coords_fallback is not None and n_ip <= len(coords_fallback):
            sample_lat = coords_fallback[:n_ip, 0]
            sample_lon = coords_fallback[:n_ip, 1]
        else:
            sample_lat = np.full(n_ip, np.nan)
            sample_lon = np.full(n_ip, np.nan)

        vt_arr = (
            per_sample_obs_times[si][:n_ip].astype("datetime64[ns]")
            if per_sample_obs_times is not None and si < len(per_sample_obs_times)
            else np.full(n_ip, per_sample_valid_times[si], dtype="datetime64[ns]")
        )

        sample_coords = {
            "ipoint": np.arange(n_ip),
            "channel": read_channels,
            "lat": ("ipoint", sample_lat),
            "lon": ("ipoint", sample_lon),
            "valid_time": ("ipoint", vt_arr),
            "init_times": init_times[si],
            "forecast_step": forecast_step_val,
            "sample": sample,
        }

        scatter_dims = ["ipoint", "channel"]

        for group, per_sample in arrays.items():
            per_sample_das[group].append(
                _build_dataarray(per_sample[si], sample_coords, ens_select, base_dims=scatter_dims)
            )

    # Promote scalar 'sample' to a per-ipoint coordinate before concatenation
    # so that groupby("sample") works downstream.
    for das in per_sample_das.values():
        for i, da in enumerate(das):
            if "sample" in da.coords and da.coords["sample"].ndim == 0:
                sample_arr = ("ipoint", np.full(da.sizes["ipoint"], da.coords["sample"].item()))
                das[i] = da.drop_vars("sample").assign_coords(sample=sample_arr)

    # Concatenate along ipoint (like get_data() does for non-gridded)
    # Keep behavior stable across xarray default changes.
    return {
        group: xr.concat(das, dim="ipoint", coords="different", compat="equals")
        for group, das in per_sample_das.items()
    }


def _build_dataarray(
    data: NDArray,
    base_coords: dict,
    ens_select: EnsembleSelect | None = None,
    base_dims: list[str] | None = None,
) -> xr.DataArray:
    """Build a DataArray, resolving an optional ensemble dimension.

    Works for both targets (no ensemble) and predictions (with or without
    ensemble).  When the trailing axis is not an ensemble dimension the
    *ens_select* argument is harmlessly ignored, so callers can omit it
    for targets.

    Parameters
    ----------
    data : np.ndarray
        Array whose last axis is optionally an ensemble dimension.
        Typical shapes: ``(n_samples, n_ipoints, n_channels[, n_ens])``
        for gridded data or ``(n_ipoints, n_channels[, n_ens])`` for a
        single scatter sample.
    base_coords : dict
        Coordinate dict (without ``ens``).
    ens_select : EnsembleSelect | None
        ``None`` or ``EnsembleSelect.mean()`` → average over the ensemble
        axis.  ``EnsembleSelect.from_names(...)`` → select members.
    base_dims : list[str] | None
        Dimension names for the non-ensemble axes.  Defaults to
        ``["sample", "ipoint", "channel"]`` (gridded / stacked case).
    """
    if base_dims is None:
        base_dims = ["sample", "ipoint", "channel"]

    dims = list(base_dims)
    coords = dict(base_coords)
    n_base = len(base_dims)

    if data.ndim == n_base + 1:
        if ens_select is None or ens_select.is_mean:
            # Average over ensemble axis, drop ens coordinate
            data = data.mean(axis=-1)
        elif ens_select.is_std:
            # Std over ensemble axis, drop ens coordinate
            data = data.std(axis=-1)
        else:
            idx = tuple([slice(None)] * n_base + [ens_select.indices])
            data = data[idx]
            dims.append("ens")
            coords["ens"] = ens_select.labels

    return xr.DataArray(data, dims=dims, coords=coords)


# ---------------------------------------------------------------------------
# Numpy-level regridding
# ---------------------------------------------------------------------------


# Grid point counts for known ECMWF grids
def get_grid_name(n_ipoints: int) -> str:
    """Get the grid name corresponding to a given number of grid points.

    Parameters
    ----------
    n_ipoints : int
        The number of grid points in the input data.

    Returns
    -------
    str
        The name of the grid corresponding to the given number of grid points.
    """
    known_grids = {
        542080: "N320",
        40320: "O96",
    }
    return known_grids.get(n_ipoints)


def _detect_grid(n_ipoints: int, regrid_opts: dict) -> str:
    """Resolve the original grid name from n_ipoints or explicit config."""
    original_grid = regrid_opts.get("original_grid") if isinstance(regrid_opts, dict) else None
    if original_grid is not None:
        return original_grid
    grid = get_grid_name(n_ipoints)
    if grid is None:
        raise ValueError(
            f"Cannot auto-detect grid type: {n_ipoints} grid points does not match "
            f"any known grid. Supported: N320 (542080 pts), O96 (40320 pts). "
            f"Pass 'original_grid' explicitly in the regrid config."
        )
    return grid


class Regridder:
    """
    Caches sparse interpolation matrices and applies them to numpy arrays.
    Different streams may have different grids — the cache handles them all.
    """

    def __init__(self, regrid_opts: dict) -> None:
        self._regrid_opts = regrid_opts
        self._target_grid = regrid_opts.get("target_grid", [1.5, 1.5])
        if not isinstance(self._target_grid, str):
            self._target_grid = list(self._target_grid)
        self._matrices: dict[tuple[str, str], tuple] = {}
        self._coords: dict[str, tuple[NDArray, NDArray]] = {}
        self._logged: set[str] = set()

    def _get_matrix(self, original_grid: str, target_grid: list | str):
        """Load or retrieve the cached interpolation matrix."""

        cache_key = (str(original_grid), str(target_grid))
        if cache_key not in self._matrices:
            in_grid = {"grid": original_grid}
            out_grid = {"grid": target_grid}
            matrix, out_shape = ekr_db.find(in_grid, out_grid, "linear")
            if matrix is None:
                raise ValueError(
                    f"No interpolation matrix found for {in_grid} -> {out_grid}. "
                    f"Check that the grid combination is supported by earthkit-regrid."
                )
            self._matrices[cache_key] = (matrix, out_shape)
        return self._matrices[cache_key]

    def regrid_array(self, data: NDArray) -> NDArray:
        """Regrid a numpy array using a cached sparse matrix.

        Parameters
        ----------
        data : NDArray
            Input array of shape ``(n_ipoints, n_channels)`` or
            ``(n_ipoints, n_channels, n_ens)``.

        Returns
        -------
        NDArray
            Regridded array of shape ``(n_lat * n_lon, n_channels[, n_ens])``.
        """
        n_ipoints = data.shape[0]
        original_grid = _detect_grid(n_ipoints, self._regrid_opts)

        matrix, _ = self._get_matrix(original_grid, self._target_grid)

        if data.ndim == 2:
            return matrix.dot(data)
        if data.ndim == 3:
            n_channels, n_ens = data.shape[1], data.shape[2]
            flat = data.reshape(n_ipoints, n_channels * n_ens)
            regridded = matrix.dot(flat)
            return regridded.reshape(-1, n_channels, n_ens)
        raise ValueError(f"Unexpected data shape for regridding: {data.shape}")

    def _get_output_coords(self, target_grid, out_shape) -> tuple[NDArray, NDArray]:
        """Compute (or retrieve cached) output lat/lon for the target grid.

        Supports regular lat-lon grids (target_grid as list, e.g. [1.5, 1.5])
        and named grids (target_grid as string, e.g. "O96", "N320").
        """
        key = str(target_grid)
        if key not in self._coords:
            if isinstance(target_grid, str):
                # Named grid — use earthkit-data to enumerate grid points
                ds = from_source("empty", {"grid": target_grid})
                lat = np.asarray(ds[0].metadata("latitudes"))
                lon = np.asarray(ds[0].metadata("longitudes"))
            else:
                # Regular lat-lon grid [dy, dx]
                out_spec = {"grid": list(target_grid)}
                gs = EkGridSpec.from_dict(out_spec)
                ymax, xmin, ymin, xmax = gs["area"]
                n_lat, n_lon = out_shape
                lat_1d = np.linspace(ymin, ymax, n_lat)
                lon_1d = np.linspace(xmin, xmax, n_lon)
                lat_grid, lon_grid = np.meshgrid(lat_1d, lon_1d, indexing="ij")
                lat = lat_grid.ravel()
                lon = lon_grid.ravel()
            self._coords[key] = (lat, lon)
        return self._coords[key]

    def regrid_dataarrays(self, arrays: dict[str, list], run_id: str = ""):
        """Regrid the lists of arrays of every zarr group and compute output lat/lon.

        Logs the regridding info once per *run_id*.

        Returns
        -------
        arrays, lat, lon
        """

        shape_before = next(iter(arrays.values()))[0].shape

        arrays = {g: [self.regrid_array(a) for a in per_sample] for g, per_sample in arrays.items()}

        shape_after = next(iter(arrays.values()))[0].shape

        if run_id and run_id not in self._logged:
            target_grid_str = (
                list(self._target_grid)
                if not isinstance(self._target_grid, str)
                else self._target_grid
            )
            _logger.info(
                f"[{run_id}] Regridding: {shape_before} -> {shape_after} "
                f"(target_grid={target_grid_str})"
            )
            self._logged.add(run_id)

        # Resolve output coordinates (cached per target_grid)
        original_grid = _detect_grid(shape_before[0], self._regrid_opts)
        _, out_shape = self._get_matrix(original_grid, self._target_grid)
        lat, lon = self._get_output_coords(self._target_grid, out_shape)

        return arrays, lat, lon
