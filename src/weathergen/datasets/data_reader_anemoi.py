# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import logging
from pathlib import Path
from typing import Any, override

import anemoi.datasets as anemoi_datasets
import numpy as np
from anemoi.datasets import MissingDateError
from anemoi.datasets.usage.dataset import Dataset
from anemoi.utils.dates import frequency_to_timedelta
from numpy.typing import NDArray
from omegaconf import OmegaConf

from weathergen.common.config import timedelta_to_str
from weathergen.datasets.data_reader_base import (
    DataReaderTimestep,
    ReaderData,
    TimeWindowHandler,
    TIndex,
    check_reader_data,
)
from weathergen.train.utils import Stage
from weathergen.utils.distributed import is_root

_logger = logging.getLogger(__name__)


def _take_var_axis(arr: NDArray[np.float32], var_idx: list[int] | NDArray) -> NDArray[np.float32]:
    """Select variables from a (time, var, grid) cube.

    Matches ``arr.transpose(0, 2, 1).reshape(time * grid, n_var)[:, var_idx]`` without
    materialising the unused variables. The n320 ERA5 chunk stores all 113 variables
    together, so the zarr read cannot be smaller; this only cuts the CPU transpose.
    """
    n_time, _, n_grid = arr.shape
    n_sel = len(var_idx)
    if n_sel == 0:
        return np.empty((n_time * n_grid, 0), dtype=arr.dtype)
    selected = arr[:, np.asanyarray(var_idx, dtype=np.intp), :]
    return np.ascontiguousarray(selected.transpose(0, 2, 1)).reshape(n_time * n_grid, n_sel)


<<<<<<< HEAD
def _repeat_latlon(
    latitudes: NDArray[np.float32], longitudes: NDArray[np.float32], n_times: int
) -> NDArray[np.float32]:
    """Repeat (lat, lon) once per timestep. Same values as concatenate + vstack."""
    latlon = np.column_stack((latitudes, longitudes))
    if n_times == 1:
        return latlon
    return np.tile(latlon, (n_times, 1))
=======
def _strip_zarr_suffix(value: Any) -> Any:
    """Recursively strip a trailing .zarr/.zip suffix from dataset name strings.

    anemoi.datasets only resolves a bare dataset name against the registered
    search path (i.e. our `data_paths`); a name that already ends in .zarr/.zip
    is instead treated as a literal (relative-to-cwd) path and fails to open
    unless it happens to exist there. Stripping the suffix restores the
    search-path lookup for names that are not themselves existing paths.
    """
    if isinstance(value, dict):
        return {k: _strip_zarr_suffix(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_strip_zarr_suffix(v) for v in value]
    if isinstance(value, str) and value.endswith((".zarr", ".zip")) and not Path(value).exists():
        return value.rsplit(".", 1)[0]
    return value
>>>>>>> origin/develop


class DataReaderAnemoi(DataReaderTimestep):
    "Wrapper for Anemoi datasets"

    def __init__(
        self,
        tw_handler: TimeWindowHandler,
        filename: Path | dict[str, Any],
        stream_info: dict,
        stage: Stage,
    ) -> None:
        """
        Construct data reader for anemoi dataset

        Parameters
        ----------
        filename :
            filename (and path) of dataset, or, if `stream_info["anemoi_config"]`
            is set, a plain dict describing the anemoi dataset to open (filename
            is ignored in that case)
        stream_info :
            information about stream

        Returns
        -------
        None
        """

        # use anemoi_config if it's defined; ignore filename in this case
        data_paths = stream_info.get("data_paths", [])
        anemoi_config = stream_info.get("anemoi_config")
        if anemoi_config:
            # convert OmegaConf DictConfig to a plain dict for anemoi.open_dataset.
            filename = _strip_zarr_suffix(OmegaConf.to_container(anemoi_config, resolve=True))
            # add additional data paths
            for path in data_paths:
                anemoi_datasets.add_dataset_path(path)
            # provide some visibility since we ignore filename
            if is_root():
                _logger.info("Ignoring filename and using anemoi_config option.")

        # open  dataset to peak that it is compatible with requested parameters
        ds0: Dataset = anemoi_datasets.open_dataset(filename)
        # If there is no overlap with the time range, the dataset will be empty
        if tw_handler.t_start >= ds0.dates[-1] or tw_handler.t_end <= ds0.dates[0]:
            name = stream_info["name"]
            _logger.warning(f"{name} is not supported over data loader window. Stream is skipped.")
            super().__init__(tw_handler, stream_info)
            self.init_empty()
            return

        kwargs = {}
        if "frequency" in stream_info:
            frequency = timedelta_to_str(stream_info["frequency"])
            kwargs["frequency"] = frequency
        if "subsampling_rate" in stream_info:
            name = stream_info["name"]
            _logger.warning(
                f"subsampling_rate specified for anemoi dataset for stream {name}. "
                + "Use frequency instead."
            )
        ds: Dataset = anemoi_datasets.open_dataset(
            ds0, **kwargs, start=tw_handler.t_start, end=tw_handler.t_end
        )

        if stream_info.get("force_frequency") is None:
            period = np.timedelta64(ds.frequency)
        else:
            datetime_timedelta = frequency_to_timedelta(stream_info.get("force_frequency"))
            period = np.timedelta64(datetime_timedelta)

        data_start_time = ds.dates[0]
        data_end_time = ds.dates[-1]
        assert data_start_time is not None and data_end_time is not None, (
            data_start_time,
            data_end_time,
        )
        super().__init__(
            tw_handler,
            stream_info,
            data_start_time,
            data_end_time,
            period,
        )
        # If there is no overlap with the time range, no need to keep the dataset.
        if tw_handler.t_start >= data_end_time or tw_handler.t_end <= data_start_time:
            self.init_empty()
            return
        else:
            self.ds = ds
            self.len = len(ds)

        # caches lats and lons
<<<<<<< HEAD
        self.latitudes = _clip_lat(ds.latitudes)
        self.longitudes = _clip_lon(ds.longitudes)
        self._latlon = np.column_stack((self.latitudes, self.longitudes))
=======
        latitudes = _clip_lat(ds.latitudes)
        longitudes = _clip_lon(ds.longitudes)
        self.latlon = np.column_stack((latitudes, longitudes))
>>>>>>> origin/develop

        # select/filter requested source channels
        if stream_info.get(str(stage) + "_source_channels") is None:
            self.source_idx = self.select_channels(ds, "source")
            self.source_channels = [ds.variables[i] for i in self.source_idx]
        else:
            self.source_channels = stream_info.get(str(stage) + "_source_channels")
            self.source_idx = [ds.variables.index(ch) for ch in self.source_channels]

        # select/filter requested target channels
        if stream_info.get(str(stage) + "_target_channels") is None:
            self.target_idx = self.select_channels(ds, "target")
            self.target_channels = [ds.variables[i] for i in self.target_idx]
        else:
            self.target_channels = stream_info.get(str(stage) + "_target_channels")
            self.target_idx = [ds.variables.index(ch) for ch in self.target_channels]

        # get target channel weights from stream config
        if stream_info.get("target_channel_weights") is None:
            self.target_channel_weights = self.parse_target_channel_weights()
        else:
            self.target_channel_weights = stream_info.get("target_channel_weights")

        # select/filter requested geoinfo channels (can be any variable, not just constant-in-time)
        if stream_info.get("geoinfo_channels") is None:
            self.geoinfo_idx = self.select_geoinfo_channels(ds)
            self.geoinfo_channels = [ds.variables[i] for i in self.geoinfo_idx]
        else:
            self.geoinfo_channels = stream_info.get("geoinfo_channels")
            self.geoinfo_idx = [ds.variables.index(ch) for ch in self.geoinfo_channels]

        # set geoinfo normalization statistics
        if len(self.geoinfo_idx) > 0:
            self.mean_geoinfo = ds.statistics["mean"][self.geoinfo_idx]
            self.stdev_geoinfo = ds.statistics["stdev"][self.geoinfo_idx]
        else:
            self.mean_geoinfo = np.zeros(0)
            self.stdev_geoinfo = np.ones(0)

        self.ens_member = 0
        if stream_info.get("ensemble_member") is not None:
            self.ens_member = stream_info.get("ensemble_member")
            _logger.info(f"{stream_info['name']}: using ensemble member {self.ens_member}")

        ds_name = stream_info["name"]
        _logger.info(f"{ds_name}: source channels: {self.source_channels}")
        _logger.info(f"{ds_name}: target channels: {self.target_channels}")
        _logger.info(f"{ds_name}: geoinfo channels: {self.geoinfo_channels}")

        self.mean = np.asarray(ds.statistics["mean"], dtype=np.float64)
        self.stdev = np.asarray(ds.statistics["stdev"], dtype=np.float64)

    @override
    def init_empty(self) -> None:
        super().init_empty()
        self.ds = None
        self.len = 0

    @override
    def length(self) -> int:
        return self.len

    @override
    def _get(self, idx: TIndex, channels_idx: list[int]) -> ReaderData:
        """
        Get data for window (for either source or target, through public interface)

        Parameters
        ----------
        idx : int
            Index of temporal window
        channels_idx : np.array
            Selection of channels

        Returns
        -------
        ReaderData providing coords, geoinfos, data, datetimes
        """

        (t_idxs, dtr) = self._get_dataset_idxs(idx)

        if self.ds is None or self.len == 0 or len(t_idxs) == 0:
            return ReaderData.empty(
                num_data_fields=len(channels_idx), num_geo_fields=len(self.geoinfo_idx)
            )

        assert t_idxs[0] >= 0, "index must be non-negative"
        didx_start = t_idxs[0]
        # End is inclusive
        didx_end = t_idxs[-1] + 1

        # extract number of time steps and collapse ensemble dimension
        # ds is a wrapper around zarr with get_coordinate_selection not being exposed since
        # subsetting is pushed to the ctor via frequency argument; this also ensures that no sub-
        # sampling is required here
        try:
<<<<<<< HEAD
            # (time, var, ensemble, grid) → (time, var, grid). Already float32 on disk.
            cube = np.asarray(self.ds[didx_start:didx_end][:, :, 0], dtype=np.float32)
=======
            data = np.asarray(self.ds[didx_start:didx_end][:, :, self.ens_member], dtype=np.float32)
>>>>>>> origin/develop
        except MissingDateError as e:
            _logger.debug(f"Date not present in anemoi dataset: {str(e)}. Skipping.")
            return ReaderData.empty(
                num_data_fields=len(channels_idx), num_geo_fields=len(self.geoinfo_idx)
            )

<<<<<<< HEAD
        geoinfos = _take_var_axis(cube, self.geoinfo_idx)
        data = _take_var_axis(cube, channels_idx)
        coords = np.tile(self._latlon, (len(t_idxs), 1))
=======
        geoinfos = _take_var_axis(data, self.geoinfo_idx)
        data = _take_var_axis(data, channels_idx)
        coords = np.tile(self.latlon, (len(t_idxs), 1))
>>>>>>> origin/develop

        # date time matching #data points of data
        # Assuming a fixed frequency for the dataset
        datetimes = np.repeat(self.ds.dates[didx_start:didx_end], len(data) // len(t_idxs))

        rd = ReaderData(
            coords=coords,
            geoinfos=geoinfos,
            data=data,
            datetimes=datetimes,
        )
        check_reader_data(rd, dtr)

        return rd

    def select_channels(self, ds0: anemoi_datasets, ch_type: str) -> NDArray[np.int64]:
        """
        Select source or target channels

        Parameters
        ----------
        ds0 :
            raw anemoi dataset with available channels
        ch_type :
            "source" or "target", i.e channel type to select

        Returns
        -------
        ReaderData providing coords, geoinfos, data, datetimes

        """

        channels = self.stream_info.get(ch_type)
        channels_exclude = self.stream_info.get(ch_type + "_exclude", [])
        # sanity check
        is_empty = len(channels) == 0 if channels is not None else False
        if is_empty:
            stream_name = self.stream_info["name"]
            _logger.warning(f"No channel for {stream_name} for {ch_type}.")

        chs_idx = np.sort(
            [
                ds0.name_to_index[k]
                for (k, v) in ds0.typed_variables.items()
                if (
                    not v.is_computed_forcing
                    and not v.is_constant_in_time
                    and (
                        np.array([f == k for f in channels]).any() if channels is not None else True
                    )
                    and not np.array([f == k for f in channels_exclude]).any()
                )
            ]
        )

        return np.array(chs_idx, dtype=np.int64)

    def select_geoinfo_channels(self, ds0: anemoi_datasets) -> NDArray[np.int64]:
        """
        Select geoinfo channels (can be any variable, not just constant-in-time)

        Parameters
        ----------
        ds0 :
            raw anemoi dataset with available channels

        Returns
        -------
        NDArray of channel indices for geoinfo variables

        """

        geoinfo_channels = self.stream_info.get("geoinfo_channels", [])

        if len(geoinfo_channels) == 0:
            return np.array([], dtype=np.int64)

        # Select channels that match the geoinfo list (exact match required)
        chs_idx = np.sort(
            [ds0.name_to_index[k] for k in ds0.typed_variables.keys() if k in geoinfo_channels]
        )

        if len(chs_idx) == 0 and len(geoinfo_channels) > 0:
            stream_name = self.stream_info["name"]
            _logger.warning(
                f"No matching geoinfo channels found for {stream_name}. "
                f"Requested: {geoinfo_channels}"
            )

        return np.array(chs_idx, dtype=np.int64)


def _clip_lat(lats: NDArray) -> NDArray[np.float32]:
    """
    Clip latitudes to the range [-90, 90] and ensure periodicity.
    """
    return (2 * np.clip(lats, -90.0, 90.0) - lats).astype(np.float32)


def _clip_lon(lons: NDArray) -> NDArray[np.float32]:
    """
    Clip longitudes to the range [-180, 180] and ensure periodicity.
    """
    return ((lons + 180.0) % 360.0 - 180.0).astype(np.float32)
