# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

# Standard library
import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import omegaconf as oc

# Third-party
import xarray as xr
from numpy.typing import NDArray

from weathergen.evaluate.utils.derived_channels import is_derivable_channel

_logger = logging.getLogger(__name__)
_logger.setLevel(logging.INFO)


@dataclass
class ReaderOutput:
    """
    Dataclass to hold the output of the Reader.get_data method.
    Attributes
    ----------
    target : dict[str, xr.Dataset]
        Dictionary of xarray Datasets for targets, indexed by forecast step.
    prediction : dict[str, xr.Dataset]
        Dictionary of xarray Datasets for predictions, indexed by forecast step.
    """

    target: dict[str, xr.Dataset]
    prediction: dict[str, xr.Dataset]

    def subset(self, samples: list[int], fsteps: list[int] | None = None) -> "ReaderOutput":
        """
        The data of some of the samples, over some of the forecast steps.

        Parameters
        ----------
        samples : list[int]
            The samples to keep (``sample`` coordinate, a dimension or along the points).
        fsteps : list[int] | None
            The forecast steps (sub-step labels) to keep; all of them if None.

        Returns
        -------
        ReaderOutput
            Views of the arrays when the samples kept are contiguous, copies otherwise.
        """
        subset = {}
        for name, by_fstep in (("target", self.target), ("prediction", self.prediction)):
            subset[name] = {}
            for fstep, da in by_fstep.items():
                if fsteps is not None and fstep not in fsteps:
                    continue
                dim = da.sample.dims[0]  # "sample" of gridded data, the points of scatter data
                positions = np.flatnonzero(np.isin(da.sample.values, samples))
                contiguous = len(positions) > 0 and (
                    positions[-1] - positions[0] + 1 == len(positions)
                )
                selection = slice(positions[0], positions[-1] + 1) if contiguous else positions
                subset[name][fstep] = da.isel({dim: selection})
        return ReaderOutput(**subset)


@dataclass
class DataAvailability:
    """
    Dataclass to hold information about data availability in the input files.
    Attributes
    ----------
    score_availability: bool
        True if the metric file contains the requested combination.
    channels:
        List of channels requested
    fsteps:
        List of forecast steps requested
    samples:
        List of samples requested
    ensemle:
        List of ensemble member identifiers
    """

    score_availability: bool
    channels: list[str] | None
    fsteps: list[int] | None
    samples: list[int] | None
    ensemble: list[str] | None = None


class Reader(ABC):
    def __init__(self, eval_cfg: dict, run_id: str, private_paths: dict[str, str] | None = None):
        """
        Generic data reader class.

        Parameters
        ----------
        eval_cfg : dict
            Config with plotting and evaluation options for that run id.
        run_id : str
            Run identifier of the model
        private_paths:
            Dictionary of private paths for the supported HPC
        """
        self.eval_cfg = eval_cfg
        self.run_id = run_id
        self.private_paths = private_paths
        self.streams = list(eval_cfg.streams.keys())
        # TODO: propagate it to the other functions using global plotting opts
        self.global_plotting_options = eval_cfg.get("global_plotting_options", {})

        # Default paths if not provided
        self.model_base_dir = eval_cfg.get("model_base_dir")
        self.results_base_dir = eval_cfg.get("results_base_dir")

    def get_eval_settings(self, stream: str) -> dict:
        """Extract evaluation settings that affect score computation for a stream.

        These settings are saved into JSON score files so that cached scores can
        be invalidated when settings change (e.g. regridding, ensemble selection,
        rank files, aggregation dimensions).

        Parameters
        ----------
        stream : str
            The stream name.

        Returns
        -------
        dict
            A dictionary of plain Python types (JSON-serializable).  Only
            non-default / non-empty values are included to keep the JSON compact
            and avoid spurious mismatches.
        """
        stream_cfg = self.get_stream(stream)

        # Collect raw config values; skip falsy / default entries
        entries = {
            "regrid": stream_cfg.get("regrid"),
            "ensemble": stream_cfg.get("evaluation", {}).get("ensemble"),
            "utc_hours": {
                name: hours
                for name in ("sample", "forecast_step")
                if (hours := self.get_utc_hours(stream, "evaluation", name))
            },
            "rank": self.eval_cfg.get("rank"),
            "agg_dims": self.eval_cfg.get("agg_dims"),
            "derived_channels": stream_cfg.get("derived_channels"),
        }
        # Defaults that should not trigger cache invalidation
        defaults = {"ensemble": "all", "rank": "all", "agg_dims": "ipoint"}

        settings: dict = {}
        for key, val in entries.items():
            if not val or val == defaults.get(key):
                continue
            settings[key] = (
                oc.OmegaConf.to_container(val, resolve=True) if oc.OmegaConf.is_config(val) else val
            )

        # Store the source (zarr) forecast steps so the cache is invalidated
        # when the underlying data changes (e.g. new rollout length).
        settings["forecast_steps"] = sorted(int(f) for f in self.get_forecast_steps())

        return settings

    def get_stream(self, stream: str):
        """
        returns the dictionary associated to a particular stream

        Parameters
        ----------
        stream: str
            the stream name

        Returns
        -------
        dict
            the config dictionary associated to that stream
        """
        return self.eval_cfg.streams.get(stream, {})

    @abstractmethod
    def get_samples(self, up_to: int | None = None) -> set[int]:
        """The samples of the run.  Override in subclass.

        Parameters
        ----------
        up_to : int or None
            The caller needs the samples up to this index only; a reader whose sample index
            is expensive to build may stop there and leave out the samples beyond it.

        Returns
        -------
        set[int]
            The sample indices.
        """
        pass

    @abstractmethod
    def get_forecast_steps(self) -> set[int]:
        """Placeholder implementation forecast step getter. Override in subclass."""
        pass

    # TODO: get this from config
    @abstractmethod
    def get_channels(self, stream: str | None = None) -> list[str]:
        """Placeholder implementation channel names getter. Override in subclass."""
        pass

    @abstractmethod
    def get_ensemble(self, stream: str | None = None) -> list[str]:
        """Placeholder implementation ensemble member names getter. Override in subclass."""
        pass

    def is_gridded_data(self, stream: str) -> bool:
        """
        Placeholder implementation to check if lat/lon are regularly spaced.
        Override in subclass.
        """
        return True

    def get_utc_hours(self, stream: str, mode: str, name: str) -> list[int] | None:
        """The hours of a ``sample`` / ``forecast_step`` given as ``["00UTC", "12UTC"]`` in the
        config's *mode* block, None if it is given as indices."""
        value = (self.get_stream(stream).get(mode) or {}).get(name)
        values = [value] if isinstance(value, str | int | None) else list(value)
        if not any("UTC" in str(v) for v in values):
            return None
        for v in values:
            if not re.match(r"^([01]?\d|2[0-4])UTC$", str(v)):
                raise ValueError(
                    f"{stream}: {mode}.{name} must be a list of UTC hours only, "
                    f"e.g. ['00UTC', '12UTC'], got {values}."
                )
        return sorted({int(str(v)[:-3]) % 24 for v in values})

    def get_init_times(self, stream: str, samples: list[int]) -> dict[int, np.datetime64]:
        """The initialisation time per sample (readers of zarr data only)."""
        raise NotImplementedError

    @staticmethod
    def at_utc_hours(times: NDArray, hours: list[int]) -> NDArray:
        """Whether each of the datetimes *times* is at one of the full UTC *hours*."""
        day = np.timedelta64(24, "h")
        time_of_day = (times - np.datetime64(0, "ns")) % day
        return np.isin(time_of_day, np.array(hours) * np.timedelta64(1, "h"))

    def substep_labels(self, stream: str, fsteps: list[int], mode: str | None = None) -> list[int]:
        """The forecast-step labels of the data and scores of the forecast steps *fsteps*.

        A reader that splits a forecast step into sub-steps overrides this; here the data
        keeps the forecast steps of the config.  With *mode*, only the labels valid at the UTC
        hours of that config block for one of its samples (readers of zarr data only).
        """
        return [int(f) for f in fsteps]

    def select_valid_hours(self, data: ReaderOutput, stream: str, mode: str) -> ReaderOutput:
        """*data* with, at each forecast step, only the samples valid at the UTC hours of the
        ``forecast_step`` of the config's *mode* block (readers of zarr data only)."""
        return data

    @abstractmethod
    def load_scores(
        self, stream: str, regions: list[str], metrics: dict[str, object]
    ) -> tuple[dict, dict | None]:
        """Load the pre-computed scores of this run for one stream.

        Returns ``({region: {metric: score}}, missing)``, where ``missing`` maps a region
        to the metrics (and their parameters) that must be recomputed, or is ``None``
        when the reader cannot recompute anything.
        """
        pass

    def check_availability(
        self,
        stream: str,
        available_data: dict | None = None,
        mode: str = "evaluation",
        window: dict | None = None,
    ) -> DataAvailability:
        """
        Check if requested channels, forecast steps and samples are
        i) available in the previously saved metric file if specified (return False otherwise)
        ii) available in the source file (e.g. the Zarr file, return error otherwise)
        Additionally, if channels, forecast steps or samples is None/'all', it will
        i) set the variable to all available vars in source file
        ii) return True only if the respective variable contains the same indices in
            metric file and source file (return False otherwise)

        Parameters
        ----------
        stream : str
            The stream considered.
        available_data : dict or None
            Available data loaded from metric file.
        mode : str
            Mode string. Can be 'evaluation' or 'plotting'.
        window : dict or None
            ``{"sample": [...], "forecast_step": [...]}`` of one chunk of the stream
            (``distributed.chunking``): replaces the ``sample`` / ``forecast_step`` of the
            config's *mode* block, whose other entries still apply; a window with one of
            the two keys replaces that one only.

        Returns
        -------
        DataAvailability
            A dataclass containing:
            - channels: list of channels or None if 'all'
            - fsteps: list of forecast steps or None if 'all'
            - samples: list of samples or None if 'all'
            - ensemble: list of ensembleor None if 'all'
        """

        # Fill requested info for channels, fsteps, samples, ensemble
        requested_data = self._get_channels_fsteps_samples(stream, mode, window)

        if not requested_data.score_availability:
            return requested_data

        channels = requested_data.channels
        fsteps = requested_data.fsteps
        samples = requested_data.samples
        ensemble = requested_data.ensemble
        requested = {
            "channel": set(channels) if channels is not None else None,
            "fstep": set(fsteps) if fsteps is not None else None,
            "sample": set(samples) if samples is not None else None,
            "ensemble": set(ensemble) if ensemble is not None else None,
        }

        # Extract available info from metric file (if provided)
        available = {
            "channel": (
                set(available_data["channel"].values.ravel())
                if available_data is not None
                else set()
            ),
            "fstep": (
                set(available_data["forecast_step"].values.ravel())
                if available_data is not None
                else set()
            ),
            "sample": (
                set(available_data.coords["sample"].values.ravel())
                if available_data is not None
                else set()
            ),
            "ensemble": (
                set(available_data["ens"].values.ravel())
                if (available_data is not None and "ens" in available_data.coords)
                else set()
            ),
        }

        # Extract actual reader data (from source)
        reader_data = {
            "fstep": set(int(f) for f in self.get_forecast_steps()),
            "sample": set(
                int(s)
                for s in self.get_samples(max(requested["sample"]) if requested["sample"] else None)
            ),
            "channel": set(self.get_channels(stream)),
            "ensemble": set(self.get_ensemble(stream)),
        }

        check_score = True
        corrected = False

        for name in ["channel", "fstep", "sample", "ensemble"]:
            if requested[name] is None:
                # Default to all in Zarr (or to cached score coords if available)
                if available_data is not None and available[name] and name != "fstep":
                    # Trust the cached score's coordinates.  Validity is guaranteed
                    # by the eval_settings check in load_single_score.
                    requested[name] = available[name]
                else:
                    requested[name] = reader_data[name]

            # Must be subset of source data (skip when validating a cached score,
            # since scores may contain expanded sub-steps beyond zarr base fsteps)
            if available_data is not None:
                pass
            elif not requested[name] <= reader_data[name]:
                missing = requested[name] - reader_data[name]

                # Special handling for ensemble mean and std
                if name == "ensemble" and "mean" in missing:
                    missing.remove("mean")
                if name == "ensemble" and "std" in missing:
                    missing.remove("std")

                # Derivable channels (e.g. 10ff) will be computed later by
                # DeriveChannels — keep them in the requested set.
                if name == "channel":
                    derivable = {ch for ch in missing if is_derivable_channel(ch)}
                    if derivable:
                        _logger.debug(
                            f"Channels {derivable} not in source but recognised "
                            f"as derivable – keeping them."
                        )
                    missing -= derivable

                if missing:
                    _logger.info(
                        f"Requested {name}(s) {missing} is unavailable. "
                        f"Removing missing {name}(s) for {mode}."
                    )
                    requested[name] = requested[name] - missing
                    corrected = True

            # Must be a subset of available_data (if provided); its forecast steps are
            # sub-step labels, which load_scores checks
            if (
                available_data is not None
                and name != "fstep"
                and not requested[name] <= available[name]
            ):
                missing = requested[name] - available[name]
                _logger.info(
                    f"{name.capitalize()}(s) {missing} missing in previous "
                    "evaluation. Recomputation required."
                )
                check_score = False

        if check_score and not corrected:
            scope = "metric file" if available_data is not None else "Zarr file"
            _logger.info(
                f"All checks passed – All channels, samples, fsteps requested for {mode} are "
                f"present in {scope}..."
            )

        return DataAvailability(
            score_availability=check_score,
            channels=sorted(list(requested["channel"])),
            fsteps=sorted(list(requested["fstep"])),
            samples=sorted(list(requested["sample"])),
            ensemble=sorted(list(requested["ensemble"])),
        )

    def _get_channels_fsteps_samples(
        self, stream: str, mode: str, window: dict | None = None
    ) -> DataAvailability:
        """
        Get channels, fsteps and samples for a given run and stream from the config.
        Replace 'all' with None.

        Parameters
        ----------
        stream: str
            The stream considered.
        mode: str
            if plotting or evaluation mode
        window: dict or None
            A chunk's ``sample`` / ``forecast_step`` lists, in place of the config's; the
            keys it has.

        Returns
        -------
        DataAvailability
            A dataclass containing:
            - channels: list of channels or None if 'all'
            - fsteps: list of forecast steps or None if 'all'
            - samples: list of samples or None if 'all'
        """

        # Helper function to process range strings like '1-3' into lists [1,2,3]
        def _parse_range_list(value, name):
            if isinstance(value, str) and value != "all":
                assert re.match(r"^\d+-\d+$", value), (
                    f"String format for {name} in config must be "
                    f"'digit-digit' or 'all'. "
                    f"Got '{value}'."
                )
                start, end = map(int, value.split("-"))
                return list(range(start, end + 1))
            return value

        # Normalize None vs "all"
        def normalize(val):
            return (
                None
                if (val == "all" or val is None)
                else list(val)
                if isinstance(val, list)
                else val
            )

        assert mode in ("plotting", "evaluation"), (
            f"Mode must be either 'plotting' or 'evaluation'. Got '{mode}' instead."
        )

        stream_cfg = self.get_stream(stream)
        if not stream_cfg.get(mode, False):
            _logger.warning(
                f"Mode '{mode}' does not exist in stream config for '{stream}'. Skipping."
            )
            return DataAvailability(
                score_availability=False,
                channels=None,
                fsteps=None,
                samples=None,
                ensemble=None,
            )

        samples = stream_cfg[mode].get("sample", None)
        fsteps = stream_cfg[mode].get("forecast_step", None)
        if window is not None:
            samples = list(window["sample"]) if "sample" in window else samples
            fsteps = list(window["forecast_step"]) if "forecast_step" in window else fsteps
        channels = stream_cfg.get("channels", None)
        ensemble = stream_cfg[mode].get("ensemble", None)

        if ensemble == "mean":
            ensemble = ["mean"]
        elif ensemble == "std":
            ensemble = ["std"]

        # UTC hours select from all the steps / samples, below; a window is cut from that
        valid_hours = "forecast_step" not in (window or {}) and self.get_utc_hours(
            stream, mode, "forecast_step"
        )
        init_hours = "sample" not in (window or {}) and self.get_utc_hours(stream, mode, "sample")
        fsteps = None if valid_hours else fsteps
        samples = None if init_hours else samples

        fsteps = _parse_range_list(fsteps, "forecast_step")
        samples = _parse_range_list(samples, "sample")
        fsteps, samples = normalize(fsteps), normalize(samples)

        if (valid_hours or init_hours) and self.eval_cfg.get("type") in (
            "csv",
            "json",
            "jsonmerge",
        ):
            _logger.warning(
                f"RUN {self.run_id} - {stream}: the UTC hours of {mode} are not applied to "
                f"type {self.eval_cfg.get('type')}."
            )
            valid_hours = init_hours = None
        if init_hours:
            init_times = self.get_init_times(stream, sorted(self.get_samples()))
            samples = [s for s, t in init_times.items() if self.at_utc_hours(t, init_hours)]
            if not samples:
                starts = sorted({str(t)[11:16] for t in init_times.values()})
                raise ValueError(
                    f"RUN {self.run_id} - {stream}: no sample of {mode} starts at {init_hours} "
                    f"UTC; the samples start at {starts} UTC."
                )
        if valid_hours:
            fsteps = sorted(int(f) for f in self.get_forecast_steps())
            fsteps = [f for f in fsteps if self.substep_labels(stream, [f], mode)]
            if not fsteps:
                raise ValueError(
                    f"RUN {self.run_id} - {stream}: no forecast step of {mode} is valid at "
                    f"{valid_hours} UTC."
                )

        return DataAvailability(
            score_availability=True,
            channels=normalize(channels),
            fsteps=fsteps,
            samples=samples,
            ensemble=normalize(ensemble),
        )
