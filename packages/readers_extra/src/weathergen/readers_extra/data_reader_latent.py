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
from typing import override

import numpy as np
import xarray
from anemoi.utils.dates import frequency_to_timedelta

from weathergen.datasets.data_reader_base import (
    DataReaderTimestep,
    ReaderData,
    TimeWindowHandler,
    TIndex,
)
from weathergen.train.utils import Stage

_logger = logging.getLogger(__name__)


class DataReaderLatent(DataReaderTimestep):
    """
    Data reader for latent state
    """

    def __init__(
        self,
        tw_handler: TimeWindowHandler,
        filename: Path,
        stream_info: dict,
        stage: Stage,
    ) -> None:
        """
        Construct data reader for anemoi dataset

        Parameters
        ----------
        filename :
            filename (and path) of dataset
        stream_info :
            information about stream

        Returns
        -------
        None
        """

        # open dataset
        self.ds = xarray.open_dataset(filename)

        # determine frequency
        if self.ds.coords["leadtime"].shape[0] > 1:
            self.frequency = np.asarray(
                self.ds.coords["leadtime"][1] - self.ds.coords["leadtime"][0]
            )
        elif self.ds.coords["time"].shape[0] > 1:
            self.frequency = np.asarray(self.ds.coords["time"][1] - self.ds.coords["time"][0])
        else:
            assert stream_info.get("frequency") is not None, (
                "Frequency must be specified in stream_info since it cannot be"
                + " determined from leadtimes or time (both size 1)"
            )
            self.frequency = frequency_to_timedelta(stream_info.get("frequency"))

        super().__init__(
            tw_handler,
            stream_info,
            tw_handler.t_start,
            tw_handler.t_end,
            self.frequency,
        )

        # select latent space
        latent_space = stream_info.get("latent_space", "main")

        # caches lats and lons
        self.latitudes = self.ds.coords[f"latitude_{latent_space}"]
        self.longitudes = self.ds.coords[f"longitude_{latent_space}"]
        self.latlon = np.column_stack((self.latitudes, self.longitudes))

        # ensemble member to be read
        self.ens_member = int(stream_info.get("ensemble_member", 0))
        # lead time to be read
        self.lead_time_idx = int(stream_info.get("lead_time_idx", 0))

        # no source/target channels or normalization: latent state is ingested as-is
        self.data = self.ds.data_vars[f"tokens_{latent_space}"]
        self.source_idx = np.arange(self.data.shape[-1])
        self.source_channels = [f"channel_{i}" for i in self.source_idx]
        assert len(self.source_idx) > 0, "Number of latent source channels must be nonzero."
        # target
        self.target_idx = np.arange(self.data.shape[-1])
        self.target_channels = [f"channel_{i}" for i in self.target_idx]
        # geoinfo
        self.geoinfo_idx = np.zeros((0), dtype=np.int32)
        self.geoinfo_channels = []

    @override
    def length(self) -> int:
        """
        Number of temporal windows in the dataset
        """
        return self.data.shape[0]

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
        ReaderData providing coords, geoinfos, -, datetimes
        """

        (t_idxs, _) = self._get_dataset_idxs(idx)

        if self.ds is None or len(t_idxs) == 0:
            return ReaderData.empty(
                num_data_fields=len(channels_idx), num_geo_fields=len(self.geoinfo_idx)
            )
        assert t_idxs[0] >= 0, "index must be non-negative"

        # repeat latlon len(t_idxs) times
        coords = np.tile(self.latlon, (len(t_idxs), 1))

        # read data and remove time steps
        data = np.asarray(
            self.data[t_idxs][self.lead_time, self.ens_member], dtype=np.float32
        ).reshape((len(t_idxs) * self.data.shape[-2], self.data.shape[-1]))

        # read time
        datetimes = np.asarray(
            self.ds.coords["time"][t_idxs] + self.ds.coords["leadtime"][self.lead_time_idx]
        )
        # repeat to match data
        datetimes = np.repeat(datetimes, len(data) // len(t_idxs))

        # no geoinfos by convention
        geoinfos = np.zeros((data.shape[0], 0), dtype=np.float32)

        rd = ReaderData(
            coords=coords,
            geoinfos=geoinfos,
            data=data,
            datetimes=datetimes,
        )

        return rd

    @override
    def get_target_num_channels(self) -> int:
        # Override this since self.target_idx isn't properly defined
        return len(self.target_channels)

    @override
    def normalize_source_channels(self, source: np.typing.NDArray) -> np.typing.NDArray:
        # Override to ensure it is a no-op
        return source

    @override
    def denormalize_target_channels(self, data):
        # Override to ensure it is a no-op
        return data

    @override
    def normalize_target_channels(self, target: np.typing.NDArray) -> np.typing.NDArray:
        # Override to ensure it is a no-op
        return target
