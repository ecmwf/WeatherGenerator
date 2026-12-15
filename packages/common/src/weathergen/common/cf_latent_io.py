# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""
CF compliant, xarray readable zarr stores for latent outputs.

A store holds one or more named HEALPix latent spaces (e.g. `main`), each with its own cells
and channels. Auxiliary tokens of a space (e.g. class tokens) are stored as
additional variables of that space. Layout::

    Dimensions:  (time, leadtime, realization, cell_<space>, channel_<space>,
                  <aux>_<space>, bnds, space)
    Coordinates:
      * time              (time)              datetime64  start of the source window
      * leadtime          (leadtime)          timedelta64 forecast step * time step
      * realization       (realization)       int32
      * cell_<space>      (cell_<space>)      int64       HEALPix (nested) cell index
        latitude_<space>  (cell_<space>)      float64
        longitude_<space> (cell_<space>)      float64
      * channel_<space>   (channel_<space>)   int64
      * <aux>_<space>     (<aux>_<space>)     int64       auxiliary token index
      * space             (space)             str         names of the latent spaces
    Data variables:
        tokens_<space>        (time, leadtime, realization, cell_<space>, channel_<space>)
        <aux>_tokens_<space>  (time, leadtime, realization, <aux>_<space>, channel_<space>)
        leadtime_bnds         (leadtime, bnds)    timedelta64 valid window relative to time

The store is written incrementally: samples (= `time` entries) are appended when first seen and
lead times are written into their region, so that chunked inference can write the lead times
of a sample in several calls. Not yet written entries are NaN.

By default, the token arrays have one shard per time and realization, which contains all lead
times and cells / tokens. Within a shard, data is chunked along lead time (one per chunk) and
cells. Chunks and shards can be configured along the dimensions time, leadtime, realization
and cell (see CFLatentWriter); channels and auxiliary tokens are always whole.
"""

import dataclasses
import datetime
import logging
import pathlib
import typing

import numpy as np
import xarray as xr
import zarr
from numpy.typing import NDArray

from weathergen.common.io import StoreType

_logger = logging.getLogger(__name__)

CONVENTIONS = "CF-1.11 WG-latent-0.1"
TIME_ENCODING = {
    "units": "seconds since 1970-01-01T00:00:00",
    "calendar": "proleptic_gregorian",
    "dtype": "int64",
}
LEADTIME_ENCODING = {"units": "seconds", "dtype": "int64"}
# maximum number of values per (inner) chunk of the token arrays, used for the default cell chunk
CHUNK_N_VALUES = 1024 * 1024
# configurable dimensions of the token arrays (in order) with default chunk and shard sizes;
# -1 is the full dimension, the cell chunk defaults to CHUNK_N_VALUES // channels
CHUNK_DIMS = ("time", "leadtime", "realization", "cell")
DEFAULT_CHUNKS = {"time": 1, "leadtime": 1, "realization": 1}
DEFAULT_SHARDS = {"time": 1, "leadtime": -1, "realization": 1, "cell": -1}
# chunk size of the (growing) time coordinate
TIME_CHUNK = 1024


@dataclasses.dataclass
class LatentSpace:
    """
    Tokens of one HEALPix latent space for the samples and lead times written in one call.

    Attrs:
        tokens: (sample, leadtime, cell, channel)
        cells: HEALPix (nested) cell index of each token
        lats: latitudes of the cell centres
        lons: longitudes of the cell centres
        healpix_level: HEALPix level of the cells
        aux_tokens: auxiliary tokens by name (e.g. class), each (sample, leadtime, n, channel)
    """

    tokens: NDArray[np.float32]
    cells: NDArray[np.int64]
    lats: NDArray[np.float64]
    lons: NDArray[np.float64]
    healpix_level: int
    aux_tokens: dict[str, NDArray[np.float32]] = dataclasses.field(default_factory=dict)

    def __post_init__(self):
        assert self.tokens.ndim == 4, "Expected tokens with shape (sample, leadtime, cell, chs)."
        assert self.tokens.shape[2] == len(self.cells) == len(self.lats) == len(self.lons)
        for aux in self.aux_tokens.values():
            assert aux.ndim == 4 and aux.shape[:2] == self.tokens.shape[:2]
            assert aux.shape[3] == self.tokens.shape[3], "Aux tokens need the space's channels."

    def variables(self, name: str) -> dict[str, tuple[str, NDArray[np.float32]]]:
        """Token arrays of the space `name` with the name of their token dimension."""
        variables = {f"tokens_{name}": (f"cell_{name}", self.tokens)}
        for aux, tokens in self.aux_tokens.items():
            variables[f"{aux}_tokens_{name}"] = (f"{aux}_{name}", tokens)
        return variables


def _array_dims(array: zarr.Array) -> tuple[str, ...]:
    """Dimension names of a zarr array written by xarray (zarr v2 or v3)."""
    dims = getattr(array.metadata, "dimension_names", None)
    if dims is None:
        dims = array.attrs.get("_ARRAY_DIMENSIONS", ())
    return tuple(dims)


def _check_sizes(sizes: dict[str, int], name: str) -> dict[str, int]:
    """Validate chunk / shard sizes by dimension."""
    unknown = set(sizes) - set(CHUNK_DIMS)
    if unknown:
        raise ValueError(f"Unknown dimensions {unknown} in {name}, supported: {CHUNK_DIMS}")
    for dim, size in sizes.items():
        if not isinstance(size, int) or not (size >= 1 or (size == -1 and dim != "time")):
            msg = f"Invalid size {size} for {dim} in {name}: expected >= 1 or -1 (not for time)."
            raise ValueError(msg)
    return dict(sizes)


def _to_raw_time(times: NDArray[np.datetime64]) -> NDArray[np.int64]:
    """Encode times consistent with TIME_ENCODING."""
    return np.asarray(times, dtype="datetime64[s]").astype(np.int64)


class CFLatentWriter:
    """
    Incrementally write latent tokens into a CF compliant zarr store.

    The store is extended incrementally (new times, lead times written in several calls), which
    requires a store that supports in-place updates, i.e. a directory store (see store_type).

    Args:
        store_path: Path of the zarr store (directory store).
        leadtimes: All lead times of the store, i.e. forecast step * time step.
        window_len: Length of the time window represented by one forecast step.
        attrs: Global attributes, added to the default ones.
        chunks: Chunk sizes of the token arrays by dimension (see CHUNK_DIMS), -1 is the full
            dimension. Overrides the defaults in DEFAULT_CHUNKS.
        shards: Shard sizes of the token arrays by dimension, -1 is the full dimension. Shards
            are rounded up to multiples of the chunks. Overrides the defaults in DEFAULT_SHARDS.
    """

    store_type = StoreType.LOCAL

    def __init__(
        self,
        store_path: pathlib.Path,
        leadtimes: NDArray[np.timedelta64],
        window_len: np.timedelta64,
        attrs: dict[str, typing.Any] | None = None,
        chunks: dict[str, int] | None = None,
        shards: dict[str, int] | None = None,
    ):
        if store_path.suffix != f".{self.store_type.value}":
            msg = f"CF latent output requires a {self.store_type.value} store, got: {store_path}"
            raise ValueError(msg)
        self.store_path = store_path
        self.leadtimes = np.asarray(leadtimes, dtype="timedelta64[s]")
        self.window_len = np.timedelta64(window_len, "s")
        self.attrs = attrs or {}
        self.chunks = {**DEFAULT_CHUNKS, **_check_sizes(chunks or {}, "chunks")}
        self.shards = {**DEFAULT_SHARDS, **_check_sizes(shards or {}, "shards")}
        if self.shards["time"] > 1 or self.shards["realization"] > 1:
            _logger.warning(
                "CF latent shards with several times or realizations are rewritten by each batch."
            )

    def write(
        self,
        init_times: NDArray[np.datetime64],
        leadtime_idxs: list[int],
        spaces: dict[str, LatentSpace],
    ) -> None:
        """
        Write latent tokens for samples with the given initial times.

        Args:
            init_times: (sample,) initial time of each sample, used as `time` coordinate.
            leadtime_idxs: Indices into the lead times for the second dim of the tokens.
            spaces: Latent tokens by name of the latent space, see LatentSpace.
        """
        assert len(spaces) > 0, "Expected at least one latent space."
        init_times = np.asarray(init_times, dtype="datetime64[s]")
        for space in spaces.values():
            assert space.tokens.shape[:2] == (len(init_times), len(leadtime_idxs))

        if not self.store_path.exists():
            self._create(spaces)

        root = zarr.open_group(self.store_path, mode="r+", use_consolidated=False)
        self._check_cells(root, spaces)
        time_idxs = self._get_time_idxs(root, init_times)
        for name, space in spaces.items():
            for var, (_, tokens) in space.variables(name).items():
                array = root[var]
                # write all lead times of a sample at once since they share one shard
                for i_sample, t_idx in enumerate(time_idxs):
                    selection = (t_idx, np.asarray(leadtime_idxs), 0)
                    array.set_orthogonal_selection(selection, tokens[i_sample])

        zarr.consolidate_metadata(self.store_path)

    def _create(self, spaces: dict[str, LatentSpace]) -> None:
        """Create the store with all static coordinates and an empty time dimension."""
        n_lead = len(self.leadtimes)
        data_vars = {}
        coords = {
            "time": ("time", np.array([], dtype="datetime64[ns]")),
            "leadtime": ("leadtime", self.leadtimes.astype("timedelta64[ns]")),
            "realization": ("realization", np.array([0], dtype=np.int32)),
            "space": ("space", np.array(list(spaces.keys()), dtype=str)),
        }
        encoding = {
            "time": {**TIME_ENCODING, "chunks": (TIME_CHUNK,)},
            "leadtime": LEADTIME_ENCODING,
        }

        for name, space in spaces.items():
            cell_dim, channel_dim = f"cell_{name}", f"channel_{name}"
            n_channels = space.tokens.shape[3]
            coords[cell_dim] = (cell_dim, np.asarray(space.cells, dtype=np.int64))
            coords[channel_dim] = (channel_dim, np.arange(n_channels, dtype=np.int64))
            coords[f"latitude_{name}"] = (cell_dim, np.asarray(space.lats, np.float64))
            coords[f"longitude_{name}"] = (cell_dim, np.asarray(space.lons, np.float64))
            for aux, tokens in space.aux_tokens.items():
                coords[f"{aux}_{name}"] = (f"{aux}_{name}", np.arange(tokens.shape[2]))

            for var, (token_dim, tokens) in space.variables(name).items():
                n_tokens = tokens.shape[2]
                dims = ("time", "leadtime", "realization", token_dim, channel_dim)
                data_vars[var] = (dims, np.zeros((0, n_lead, 1, n_tokens, n_channels), np.float32))
                chunks, shards = self._chunks_and_shards(
                    n_lead, n_tokens, n_channels, is_cells=token_dim == cell_dim
                )
                encoding[var] = {"chunks": chunks, "shards": shards, "_FillValue": np.nan}

        bnds = np.stack([self.leadtimes, self.leadtimes + self.window_len], axis=1)
        data_vars["leadtime_bnds"] = (("leadtime", "bnds"), bnds.astype("timedelta64[ns]"))
        encoding["leadtime_bnds"] = LEADTIME_ENCODING

        ds = xr.Dataset(data_vars=data_vars, coords=coords, attrs=self._global_attrs())
        self._add_variable_attrs(ds, spaces)
        _logger.info(f"Creating CF latent store: {self.store_path}")
        ds.to_zarr(self.store_path, mode="w-", encoding=encoding, consolidated=True)

    def _chunks_and_shards(
        self, n_lead: int, n_tokens: int, n_channels: int, is_cells: bool
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Chunk and shard shape of a token array, auxiliary tokens are always whole."""
        lengths = {"time": None, "leadtime": n_lead, "realization": 1, "cell": n_tokens}
        cell_chunk = max(CHUNK_N_VALUES // max(n_channels, 1), 1)
        chunks = {"cell": cell_chunk, **self.chunks}
        shards = dict(self.shards)
        if not is_cells:
            chunks["cell"] = shards["cell"] = -1

        def resolve(size: int, dim: str) -> int:
            length = lengths[dim]
            if length is None:  # growing time dimension
                return size
            return length if size == -1 else min(size, length)

        chunk_shape = {dim: resolve(chunks[dim], dim) for dim in CHUNK_DIMS}
        shard_shape = {
            dim: -(-resolve(shards[dim], dim) // chunk_shape[dim]) * chunk_shape[dim]
            for dim in CHUNK_DIMS
        }
        return (
            (*chunk_shape.values(), n_channels),
            (*shard_shape.values(), n_channels),
        )

    def _global_attrs(self) -> dict[str, typing.Any]:
        now = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        attrs = {
            "Conventions": CONVENTIONS,
            "title": "WeatherGenerator latent output",
            "source": "WeatherGenerator",
            "history": f"{now}: created by WeatherGenerator cf_latent writer",
            "date_created": now,
        }
        attrs.update(self.attrs)
        return attrs

    @staticmethod
    def _add_variable_attrs(ds: xr.Dataset, spaces: dict[str, LatentSpace]) -> None:
        ds["time"].attrs.update(
            standard_name="forecast_reference_time",
            long_name="start of the source time window",
        )
        ds["leadtime"].attrs.update(
            standard_name="forecast_period", long_name="lead time", bounds="leadtime_bnds"
        )
        ds["leadtime_bnds"].attrs.update(
            long_name="time window of the latent state relative to time"
        )
        ds["realization"].attrs.update(standard_name="realization", long_name="ensemble member")
        ds["space"].attrs.update(long_name="names of the latent spaces")
        for name, space in spaces.items():
            ds[f"channel_{name}"].attrs.update(long_name=f"latent channel index of space {name}")
            ds[f"tokens_{name}"].attrs.update(long_name=f"latent tokens of space {name}", units="1")
            ds[f"cell_{name}"].attrs.update(
                long_name="HEALPix cell index (nested ordering, WeatherGenerator token order)",
                healpix_level=space.healpix_level,
            )
            ds[f"latitude_{name}"].attrs.update(
                standard_name="latitude", long_name="latitude of cell centre", units="degrees_north"
            )
            ds[f"longitude_{name}"].attrs.update(
                standard_name="longitude",
                long_name="longitude of cell centre",
                units="degrees_east",
            )
            for aux in space.aux_tokens:
                ds[f"{aux}_{name}"].attrs.update(long_name=f"{aux} token index of space {name}")
                ds[f"{aux}_tokens_{name}"].attrs.update(
                    long_name=f"latent {aux} tokens of space {name}", units="1"
                )

    @staticmethod
    def _check_cells(root: zarr.Group, spaces: dict[str, LatentSpace]) -> None:
        for name, space in spaces.items():
            stored = root.get(f"cell_{name}")
            if stored is None or not np.array_equal(stored[:], space.cells):
                msg = f"Cells of latent space '{name}' do not match the existing store."
                raise ValueError(msg)

    @staticmethod
    def _get_time_idxs(root: zarr.Group, init_times: NDArray[np.datetime64]) -> list[int]:
        """Find the time index for each sample and append the ones not yet in the store."""
        stored = {t: idx for idx, t in enumerate(root["time"][:].tolist())}
        raw_times = _to_raw_time(init_times).tolist()

        new_times = [t for t in dict.fromkeys(raw_times) if t not in stored]
        if new_times:
            n_old, n_new = len(stored), len(stored) + len(new_times)
            for _, array in root.arrays():
                dims = _array_dims(array)
                if "time" in dims:
                    shape = list(array.shape)
                    shape[dims.index("time")] = n_new
                    array.resize(tuple(shape))
            root["time"][n_old:n_new] = np.array(new_times, dtype=np.int64)
            stored.update({t: n_old + i for i, t in enumerate(new_times)})

        return [stored[t] for t in raw_times]
