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
from pathlib import Path
from typing import override

import numpy as np
import zarr

from weathergen.datasets.data_reader_base import (
    NPDT64,
    DataReaderBase,
    DTRange,
    ReaderData,
    TimeWindowHandler,
    check_reader_data,
)
from weathergen.train.utils import Stage

_logger = logging.getLogger(__name__)


class DataReaderObs(DataReaderBase):
    def __init__(
        self, tw_handler: TimeWindowHandler, filename: Path, stream_info: dict, stage: Stage
    ) -> None:
        super().__init__(tw_handler, stream_info)

        self.filename = filename
        self.z = zarr.open(filename, mode="r")
        self.data = self.z["data"]
        self.dt = self.z["dates"]  # datetime only
        base_dt_raw = stream_info.get("base_datetime", "1970-01-01T00:00:00")
        format_str = "%Y-%m-%dT%H:%M:%S"

        # Use python datetime for strict parsing/validation and string formatting
        dt_obj = datetime.datetime.strptime(str(base_dt_raw), format_str)

        # Store as numpy datetime64 for stable arithmetic
        self.base_datetime = np.datetime64(dt_obj)

        # To read idx convert to a string, format e.g.: 197001010000
        base_date_str = dt_obj.strftime("%Y%m%d%H%M")
        # Hourly index: hrly_index[h] is the number of rows with date <= base_datetime + h hours.
        # Loaded into memory (8 bytes per hour) since _get looks it up for every window.
        self.hrly_index = self.z[f"idx_{base_date_str}_1"][:]
        self.colnames = list(self.data.attrs["colnames"])

        data_colnames = [col for col in self.colnames if "obsvalue" in col]

        # determine source / target channels and corresponding idx using include and exclude lists

        if stream_info.get(str(stage) + "_source_channels") is None:
            s_chs = stream_info.get("source")
            s_chs_exclude = stream_info.get("source_exclude", [])
            self.source_channels = self.select_channels(data_colnames, s_chs, s_chs_exclude)
        else:
            self.source_channels = stream_info.get(str(stage) + "_source_channels")
        self.source_idx = [self.colnames.index(c) for c in self.source_channels]
        self.source_idx = np.array(self.source_idx, dtype=np.int64)

        if stream_info.get(str(stage) + "_target_channels") is None:
            t_chs = stream_info.get("target")
            t_chs_exclude = stream_info.get("target_exclude", [])
            self.target_channels = self.select_channels(data_colnames, t_chs, t_chs_exclude)
        else:
            self.target_channels = stream_info.get(str(stage) + "_target_channels")
        self.target_idx = [self.colnames.index(c) for c in self.target_channels]
        self.target_idx = np.array(self.target_idx, dtype=np.int64)

        # determine idx for coords and geoinfos
        coords_channels = stream_info.get("coords_channels", ["lat", "lon"])
        assert len(coords_channels) == 2, (
            f"{stream_info['name']}: 'coords_channels' must be a list of exactly two "
            f"names [lat, lon], got {coords_channels!r}."
        )
        lat_name, lon_name = coords_channels
        for name in (lat_name, lon_name):
            n = self.colnames.count(name)
            assert n == 1, (
                f"{stream_info['name']}: coordinate column not found in {self.filename}. "
                f"Looked for '{lat_name}'/'{lon_name}'; available colnames: {self.colnames}. "
                f"Set 'coords_channels' in the stream config to match data."
            )
        self.coords_idx = [self.colnames.index(lat_name), self.colnames.index(lon_name)]

        # geoinfo channels
        sname = stream_info["name"]
        geoinfo_channels = stream_info.get("geoinfo_channels")
        assert geoinfo_channels is not None, (
            f"{sname}: 'geoinfo_channels' must be specified in the stream config."
        )
        self.geoinfo_idx, self.geoinfo_channels = [], []
        for c in geoinfo_channels:
            if c not in self.colnames:
                _logger.warning(f"{sname} : geoinfo {c} specified in config but not present.")
            else:
                self.geoinfo_idx.append(self.colnames.index(c))
                self.geoinfo_channels.append(c)
        _logger.info(f"{sname} geoinfos : {self.geoinfo_channels}")

        # load additional properties (mean, var)
        self._load_properties()
        self.mean = np.asarray(self.properties["means"], np.float64)
        self.stdev = np.sqrt(np.asarray(self.properties["vars"], np.float64))
        self.mean_geoinfo = np.asarray(self.properties["means"], np.float64)[self.geoinfo_idx]
        self.stdev_geoinfo = np.sqrt(
            np.asarray(self.properties["vars"], np.float64)[self.geoinfo_idx]
        )

        # Create index for samples
        self._setup_sample_index()

        self.len = min(len(self.indices_start), len(self.indices_end))

    @override
    def length(self) -> int:
        return self.len

    def select_channels(
        self, colnames: list[str], cols_select: list[str] | None, cols_exclude: list[str] | None
    ) -> list[str]:
        """
        Allow user to specify which columns they want to access.
        Get functions only returned for these specified columns.
        """
        selected_colnames = [
            c
            for c in colnames
            if (
                np.array([c_sel in c for c_sel in cols_select]).any()
                if cols_select is not None
                else True and not np.array([c_nsel in c for c_nsel in cols_exclude]).any()
            )
        ]

        return selected_colnames

    def _setup_sample_index(self) -> None:
        """
        Dataset is divided into samples;
           - each n_hours long
           - sample 0 starts at start (yyyymmddhhmm)
           - index array has one entry for each sample; contains the index of the first row
           containing data for that sample
        """

        # TODO: generalize this
        t_len = self.time_window_handler.t_window_len
        len_seconds = t_len / np.timedelta64(1, "s")
        assert len_seconds % 3600 == 0, (
            f"t_window_len has to be full hour (now {self.time_window_handler.t_window_len})"
        )
        len_hrs = int(len_seconds) // 3600

        t_step = self.time_window_handler.t_window_step
        step_seconds = t_step / np.timedelta64(1, "s")
        assert step_seconds % 3600 == 0, (
            f"t_window_step has to be full hour (now {self.time_window_handler.t_window_step})"
        )
        step_hrs = int(step_seconds) // 3600

        self.start_dt = self.time_window_handler.t_start
        self.end_dt = self.time_window_handler.t_end

        # Calculate the number of hours between start of hourly base index
        diff_in_hours_start = int((self.start_dt - self.base_datetime) / np.timedelta64(1, "h"))
        diff_in_hours_end = int((self.end_dt - self.base_datetime) / np.timedelta64(1, "h"))

        end_range_1 = min(diff_in_hours_end, self.hrly_index.shape[0] - 1)
        self.indices_start = self.hrly_index[diff_in_hours_start:end_range_1:step_hrs]

        # The slice stop is exclusive, so clamp to shape[0] (not shape[0] - 1): otherwise the
        # last window's end is cut off when the hourly index ends exactly at t_end.
        end_range_2 = min(diff_in_hours_end + len_hrs, self.hrly_index.shape[0])
        self.indices_end = (
            self.hrly_index[diff_in_hours_start + len_hrs : end_range_2 : step_hrs] - 1
        )
        ## Handle situations where the requested dataset span
        #  goes beyond the hourly index stored in the zarr
        if diff_in_hours_end > (self.hrly_index.shape[0] - 1):
            if diff_in_hours_start > (self.hrly_index.shape[0] - 1):
                n = (diff_in_hours_end - diff_in_hours_start) // step_hrs
                self.indices_start = np.zeros(n, dtype=int)
                self.indices_end = np.zeros(n, dtype=int)
            else:
                self.indices_start = np.append(
                    self.indices_start,
                    np.ones(
                        (diff_in_hours_end - (self.hrly_index.shape[0] - 1)) // step_hrs, dtype=int
                    )
                    * self.indices_start[-1],
                )

                self.indices_end = np.append(
                    self.indices_end,
                    np.ones(
                        # add (len_hrs + 1) since above we also have diff_in_hours_start + len_hrs
                        (diff_in_hours_end - (self.hrly_index.shape[0] - 1) + (len_hrs + 1))
                        // step_hrs,
                        dtype=int,
                    )
                    * self.indices_end[-1],
                )

        # Prevent -1 in samples before we have data
        self.indices_end = np.maximum(self.indices_end, 0)

        # If end (yyyymmddhhmm) is not a multiple of len_hrs
        # truncate the last sample so that it doesn't go beyond the requested dataset end date
        self.indices_end = np.minimum(self.indices_end, self.hrly_index[end_range_1])

    def _load_properties(self) -> None:
        self.properties = {}

        self.properties["means"] = self.data.attrs["means"]
        self.properties["vars"] = self.data.attrs["vars"]

    @override
    def _get(self, idx: int, channels_idx: list[int]) -> ReaderData:
        """
        Get data for window

        Parameters
        ----------
        idx : int
            Index of temporal window
        channels_idx : np.array
            Selection of channels

        Returns
        -------
        ReaderDatas (coords, geoinfos, data, datetimes)
        """

        if len(channels_idx) == 0:
            return ReaderData.empty(
                num_data_fields=len(channels_idx), num_geo_fields=len(self.geoinfo_idx)
            )

        if idx >= len(self.indices_start) or idx >= len(self.indices_end):
            return ReaderData.empty(
                num_data_fields=len(channels_idx), num_geo_fields=len(self.geoinfo_idx)
            )

        t_win = self.time_window_handler.window(idx)
        start_row, end_row = self._row_range(t_win)
        if start_row >= end_row:
            return ReaderData.empty(
                num_data_fields=len(channels_idx), num_geo_fields=len(self.geoinfo_idx)
            )

        coords = self.data.oindex[start_row:end_row, self.coords_idx]
        geoinfos = (
            self.data.oindex[start_row:end_row, self.geoinfo_idx]
            if len(self.geoinfo_idx) > 0
            else np.zeros((coords.shape[0], 0), np.float32)
        )

        data = self.data.oindex[start_row:end_row, channels_idx]
        datetimes = self.dt[start_row:end_row][:, 0]

        # The row range is exactly [t_start, t_end), so nothing needs masking;
        # check_reader_data fails if dates are not sorted and rows fall outside the window.
        rdata = ReaderData(coords=coords, geoinfos=geoinfos, data=data, datetimes=datetimes)
        check_reader_data(rdata, t_win)

        return rdata

    def _row_range(self, t_win: DTRange) -> tuple[int, int]:
        """
        Rows [start_row, end_row) holding exactly the data with t_win.start <= date < t_win.end.

        For back-to-back windows, end_row of one window is start_row of the next, so every
        row belongs to exactly one window.
        """
        return self._first_row_at_or_after(t_win.start), self._first_row_at_or_after(t_win.end)

    def _first_row_at_or_after(self, t: NPDT64) -> int:
        """
        Index of the first row with date >= t, i.e. the number of rows with date < t.
        """
        lo, hi = self._bracket(t)
        return lo + int(np.searchsorted(self.dt[lo:hi, 0], t, side="left"))

    def _bracket(self, t: NPDT64) -> tuple[int, int]:
        """
        Rows [lo, hi) that contain the position of the first row with date >= t.

        hrly_index[h] is the number of rows with date <= base_datetime + h hours, so with
        h = ceil(hours from base_datetime to t), every row before lo has date <= h - 1 hours < t
        and every row from hi on has date > h hours >= t. Only the dates of the hour bin
        (h - 1, h] are left to search.
        """
        n_hours = self.hrly_index.shape[0]
        h = int(np.ceil((t - self.base_datetime) / np.timedelta64(1, "h")))
        lo = 0 if h <= 0 else int(self.hrly_index[min(h - 1, n_hours - 1)])
        # rows after the last indexed hour exist, so search to the end of the data;
        # clamp h at 0 so t before base_datetime does not wrap to the end of the index
        hi = self.data.shape[0] if h >= n_hours else int(self.hrly_index[max(h, 0)])
        return lo, hi
