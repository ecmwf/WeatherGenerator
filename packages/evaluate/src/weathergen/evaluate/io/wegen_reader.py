# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

# Standard library
import json
import logging
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Third-party
import numpy as np
import omegaconf as oc
import xarray as xr
from joblib import delayed
from numpy.typing import NDArray

# Local application / package
from weathergen.common.config import (
    get_path_results,
    load_merge_configs,
    load_run_config,
    parse_timedelta,
)
from weathergen.common.io import zarrio_reader
from weathergen.evaluate.io.data.dataarray_builders import EnsembleSelect
from weathergen.evaluate.io.data.io_orchestration import (
    build_io_state,
    dispatch_parallel,
    get_data_dirstore,
    get_data_zipstore,
    get_num_workers,
    read_sample_calls,
)
from weathergen.evaluate.io.data.io_workers import _read_coords_and_meta
from weathergen.evaluate.io.data.target_sources import AnemoiTargetSource
from weathergen.evaluate.io.io_reader import Reader, ReaderOutput
from weathergen.evaluate.scores.score_utils import to_list

_logger = logging.getLogger(__name__)
_logger.setLevel(logging.INFO)


class WeatherGenReader(Reader):
    def __init__(self, eval_cfg: dict, run_id: str, private_paths: dict | None = None):
        super().__init__(eval_cfg, run_id, private_paths)

        # TODO: remove backwards compatibility to "epoch" in Feb. 2026
        self.mini_epoch = eval_cfg.get("mini_epoch", 0)
        self.rank = eval_cfg.get("rank", "all")

        # Load model configuration and set (run-id specific) directories
        self.inference_cfg = self.get_inference_config()

        if not self.results_base_dir:
            self.results_base_dir = get_path_results(self.inference_cfg)
            _logger.info(f"Results directory obtained from private config: {self.results_base_dir}")
        else:
            _logger.info(f"Results directory parsed: {self.results_base_dir}")

        self.runplot_base_dir = Path(
            self.eval_cfg.get("runplot_base_dir", self.results_base_dir)
        )  # base directory where map plots and histograms will be stored

        self.metrics_base_dir = Path(
            self.eval_cfg.get("metrics_base_dir", self.results_base_dir)
        )  # base directory where score files will be stored

        self.step_hrs = self.inference_cfg.get("step_hrs", 1)

        # for backward compatibility allow metric_dir to be specified in the run config
        self.results_dir = Path(self.results_base_dir)
        self.runplot_dir = Path(self.runplot_base_dir)
        self.metrics_dir = Path(
            self.eval_cfg.get("metrics_dir", self.metrics_base_dir / "evaluation")
        )

    def get_inference_config(self):
        """
        Load the config associated to the inference run (different from the
        eval_cfg which contains plot and evaluation options.)

        Returns
        -------
        config: dict
            Configuration file from the inference run
        """
        config = {}

        if self.private_paths:
            _logger.info(
                f"Loading config for run {self.run_id} from private paths: {self.private_paths}"
            )
            config = load_merge_configs(self.private_paths, self.run_id, self.mini_epoch)
        else:
            _logger.info(
                f"Loading config for run {self.run_id} from model directory: {self.model_base_dir}"
            )
            config = load_run_config(self.run_id, self.mini_epoch, self.model_base_dir)

        if not isinstance(config, dict | oc.DictConfig):
            _logger.warning("Model config not found. inference config will be empty.")
            config = {}

        return config

    def get_climatology_filename(self, stream: str) -> str | None:
        """
        Get the climatology filename for a given stream from the inference
        configuration.

        Parameters
        ----------
        stream : str
            Name of the data stream.

        Returns
        -------
        path: str | None
            Full climatology path if available, otherwise None.
        """
        stream_dict = self.get_stream(stream)
        explicit_path = stream_dict.get("climatology_path", None)
        if explicit_path:
            return str(explicit_path)

        clim_base_dir = self.inference_cfg.get("data_path_aux", None)
        if not clim_base_dir:
            _logger.warning(
                "No 'data_path_aux' defined in inference config."
                " Cannot infer climatology path for stream %s.",
                stream,
            )
            return None

        streams = self.inference_cfg.get("streams", {})
        if isinstance(streams, list | oc.ListConfig):
            streams = {s["name"]: s for s in streams}
        streams = oc.OmegaConf.create(streams)

        try:
            clim_fn = streams[stream].get("filenames")
        except KeyError:
            clim_fn = None

        if isinstance(clim_fn, oc.ListConfig) and len(clim_fn) == 1:
            climatology_partial_filename = clim_fn[0]
        else:
            _logger.warning(
                f"Many source filenames found for stream {stream} in model config."
                " In that case the climatology filename should be specified"
                " explicitly via 'climatology_path' in the evaluation config."
            )
            return None

        clim_data_path = (
            Path(clim_base_dir)
            / "climatology"
            / climatology_partial_filename.replace(".zarr", "_climatology.zarr")
        )

        if not clim_data_path.exists():
            _logger.warning(
                f"Climatology file {clim_data_path} does not exist or configuration is invalid."
                " Setting climatology to NaN."
                " Please check that the path is correct and that the file exists."
            )
            return None
        else:
            _logger.info(f"Using climatology file: {clim_data_path}")

        return str(clim_data_path)

    def get_channels(self, stream: str) -> list[str]:
        """
        Get the list of channels for a given stream from the config.

        Parameters
        ----------
        stream : str
            The name of the stream to get channels for.

        Returns
        -------
        all_channels: list[str]
            A list of channel names.
        """
        _logger.debug(f"Getting channels for stream {stream}...")
        all_channels = self.get_inference_stream_attr(stream, "val_target_channels")
        _logger.debug(f"Channels found in config: {all_channels}")
        return all_channels

    def load_scores(
        self, stream: str, regions: list[str], metrics: dict[str, object]
    ) -> tuple[dict, dict]:
        """
        Load multiple pre-computed scores for a given run, stream and metric
        and epoch.

        Parameters
        ----------
        stream : str
            Stream name.
        regions : list[str]
            Region names.
        metrics : list[str]
            Metric names.

        Returns
        -------
        tuple[dict, dict]
            - local_scores: ``{region: {metric: score}}`` of the available scores.
            - recomputable_missing_metrics: dictionary of regions and metrics
              that must be recomputed (empty for JSON reader).
        """
        local_scores = {}
        missing_metrics = {}
        for region in regions:
            for metric, parameters in metrics.items():
                score = self.load_single_score(stream, region, metric, parameters)
                if score is None:
                    # all other cases: recompute scores
                    missing_metrics.setdefault(region, {}).update({metric: parameters})
                else:
                    available_data = self.check_availability(stream, score, mode="evaluation")
                    # the scores are kept per sub-step label, the config asks for zarr steps
                    labels = self.substep_labels(stream, available_data.fsteps or [], "evaluation")
                    in_file = set(int(f) for f in score.forecast_step.values)
                    if available_data.score_availability and set(labels) <= in_file:
                        score = score.sel(
                            sample=available_data.samples,
                            channel=available_data.channels,
                            forecast_step=labels,
                        )
                        local_scores.setdefault(region, {})[metric] = score
                    else:
                        # JSON exists but doesn't cover the requested data — recompute.
                        missing_metrics.setdefault(region, {}).update({metric: parameters})

        recomputable_missing_metrics = self.get_recomputable_metrics(missing_metrics)
        return local_scores, recomputable_missing_metrics

    def load_single_score(
        self, stream: str, region: str, metric: str, parameters: dict | None = None
    ) -> xr.DataArray | None:
        """
        Load a single pre-computed score for a given run, stream and metric.

        Also checks that the stored ``eval_settings`` (regrid, rank, ensemble, etc.)
        match the current configuration.  Returns None (forcing recomputation) if
        settings have changed.

        Returns
        -------
        score: xr.DataArray or None
            DataArray of the score if found and settings match, else None.
        """
        if parameters is None:
            parameters = {}
        score_path = (
            Path(self.metrics_dir)
            / f"{self.run_id}_{stream}_{region}_{metric}_chkpt{self.mini_epoch:05d}.json"
        )
        _logger.debug(f"Looking for: {score_path}")

        score = None
        if score_path.exists():
            try:
                with open(score_path) as f:
                    data_dict = json.load(f)
            except (json.JSONDecodeError, OSError) as exc:
                _logger.warning(
                    f"Corrupted or unreadable score file {score_path.name} "
                    f"({type(exc).__name__}). Forcing recomputation."
                )
                return None

            if "scores" not in data_dict:
                data_dict = {"scores": [data_dict]}

            # Check eval_settings match current config
            stored_settings = data_dict.get("eval_settings", {})
            current_settings = self.get_eval_settings(stream)
            if stored_settings != current_settings:
                _logger.info(
                    f"Eval settings changed for {score_path.name}: "
                    f"stored={stored_settings}, current={current_settings}. "
                    f"Forcing recomputation."
                )
                return None

            for score_version in data_dict["scores"]:
                if score_version["attrs"] == parameters:
                    curves = score_version.pop("curves", None)
                    score = xr.DataArray.from_dict(score_version)
                    if curves is not None:
                        score.attrs["curves"] = xr.Dataset.from_dict(curves)
                    break
        return score

    def get_recomputable_metrics(self, metrics: dict) -> dict:
        """
        Determine which metrics can be recomputed.

        Parameters
        ----------
        metrics : dict
            Dictionary mapping regions to missing metrics.

        Returns
        -------
        metrics: dict
            Same as input
        """
        return metrics

    def get_inference_stream_attr(self, stream_name: str, key: str, default=None):
        """
        Get the value of a key for a specific stream from the a model config.

        Parameters:
        ------------
            stream_name: str
                The name of the stream (e.g. 'ERA5').
            key: str
                The key to look up (e.g. 'tokenize_spacetime').
            default: Optional
                Value to return if not found (default: None).

        Returns:
        ------------
            The parameter value if found, otherwise the default.
        """

        streams = self.inference_cfg.get("streams", {})
        if isinstance(streams, list | oc.ListConfig):
            for stream in streams:
                if stream.get("name") == stream_name:
                    return stream.get(key, default)
        else:
            return streams.get(stream_name, {}).get(key, default)

        return default


class WeatherGenJsonReader(WeatherGenReader):
    def __init__(
        self,
        eval_cfg: dict,
        run_id: str,
        private_paths: dict | None = None,
        regions: list[str] | None = None,
        metrics: dict[str, object] | None = None,
    ):
        super().__init__(eval_cfg, run_id, private_paths)
        self.common_coords: dict = self._compute_common_coords(regions, metrics)

    def _compute_common_coords(self, regions: list[str], metrics: list[str]) -> dict:
        # Find common coordinates across streams, regions, metrics.
        streams = list(self.streams)
        coord_names = ["sample", "forecast_step", "ens"]
        all_coords = {name: [] for name in coord_names}
        provenance = {name: defaultdict(list) for name in coord_names}

        for stream in streams:
            for region in regions:
                for metric, parameters in metrics.items():
                    score = self.load_single_score(stream, region, metric, parameters)
                    if score is not None:
                        for name in coord_names:
                            vals = set(score[name].values)
                            all_coords[name].append(vals)
                            for val in vals:
                                provenance[name][val].append((stream, region, metric))

        common_coords = {name: set.intersection(*all_coords[name]) for name in coord_names}

        # Warn about any skipped coordinates
        for name in coord_names:
            skipped = set.union(*all_coords[name]) - common_coords[name]
            if skipped:
                msg_lines = [
                    f"Some {name}(s) were not common across streams, regions, and metrics:"
                ]
                for val in skipped:
                    msg_lines.append(f"  {val} only present in {provenance[name][val]}")
                _logger.warning("\n".join(msg_lines))

        return common_coords

    def get_samples(self, up_to: int | None = None) -> set[int]:
        return self.common_coords["sample"]

    def get_forecast_steps(self) -> set[int]:
        return self.common_coords["forecast_step"]

    def get_ensemble(self, stream: str | None = None) -> list[str]:
        return self.common_coords["ens"]

    def get_data(self, *args, **kwargs):
        # TODO this should not be needed, the reader should not even be created if this is the case
        # it can still happen when a particular score was available for a different channel
        assert False, f"Missing JSON data for run {self.run_id}."

    def get_recomputable_metrics(self, metrics):
        _logger.info(
            f"The following metrics have not yet been computed:{metrics}. Use type: zarr for that."
        )
        return {}


class WeatherGenZarrReader(WeatherGenReader):
    def __init__(self, eval_cfg: dict, run_id: str, private_paths: dict | None = None):
        """Data reader class for WeatherGenerator model outputs stored in Zarr format.

        Supports multi-rank inference outputs where each rank file contains a disjoint
        subset of forecast initializations with overlapping local sample indices.

        What is read from the rank files is read once and kept: the chunked run builds one
        reader per run and process (``run_evaluation.get_reader``) and gives every chunk
        task of the run the same one, a chunk being a window passed to the task.
        """
        super().__init__(eval_cfg, run_id, private_paths)

        self.zarr_ext = self.inference_cfg.get("zarr_store", "zarr")

        # Discover rank files: support rank="all", rank=[0,1,2], or rank=0 (int)
        self.rank_files: list[Path] = self._discover_rank_files()

        # One rank file stays open for the metadata queries (close() releases it)
        self._meta_zio = self._open_any_rank_for_metadata()

        # Validate metadata consistency across all ranks (fail-fast)
        self._validated_metadata: dict = self._read_rank_metadata()

        # Metadata caches — populated lazily on first access; _rank_sample_map holds the
        # rank files indexed so far, in file order (_get_rank_sample_map)
        self._cached_ensemble: dict[str, list[str]] = {}
        self._cached_is_gridded: dict[str, bool] = {}
        self._cached_substep_times: dict[str, set[str]] = {}
        self._cached_init_times: dict[int, np.datetime64] = {}
        self._cached_start_times: dict[tuple[str, str], NDArray] = {}
        self._cached_lead_times: dict[str, tuple[list, np.timedelta64]] = {}
        self._rank_sample_map: dict[Path, tuple[list[int], int]] = {}
        self._cached_coords_meta: dict[tuple[Path, str], tuple] = {}

        # Per-stream anemoi target sources (``type: anemoi-target``), shared by all rank files.
        self._target_sources: dict[str, AnemoiTargetSource | None] = {}

        # Raw I/O worker config (direct zarr access)
        self._max_workers: int | None = eval_cfg.get("max_workers")
        self._num_io_workers: int = get_num_workers(max_workers=self._max_workers)

    def close(self) -> None:
        """Release the rank file kept open for metadata queries."""
        self._meta_zio.__exit__(None, None, None)

    def _get_target_source(self, stream: str) -> AnemoiTargetSource | None:
        if self.eval_cfg.get("type") != "anemoi-target":
            return None
        if stream not in self._target_sources:
            options = self.get_stream(stream).get("target_source") or {}
            self._target_sources[stream] = AnemoiTargetSource.from_inference_config(
                self.inference_cfg, stream, dict(options)
            )
        return self._target_sources[stream]

    def _discover_rank_files(self) -> list[Path]:
        """Discover zarr rank files based on the ``rank`` config parameter.

        Supports:
        - ``rank: 0`` (int) — single specific rank (backward compatible)
        - ``rank: "all"`` — glob all matching rank files
        - ``rank: [0, 1, 2]`` — specific list of ranks
        """
        rank_cfg = self.eval_cfg.get("rank", self.rank)

        if isinstance(rank_cfg, int):
            # Single rank (backward compatible)
            fname = self.results_dir / (
                f"validation_chkpt{self.mini_epoch:05d}_rank{rank_cfg:04d}.{self.zarr_ext}"
            )
            if not fname.exists():
                raise FileNotFoundError(f"Zarr file {fname} does not exist.")
            return self._validate_rank_files([fname])

        elif rank_cfg == "all":
            pattern = f"validation_chkpt{self.mini_epoch:05d}_rank*.{self.zarr_ext}"
            files = sorted(self.results_dir.glob(pattern))
            if not files:
                raise FileNotFoundError(f"No zarr files matching {pattern} in {self.results_dir}")
            _logger.info(f"Discovered {len(files)} rank file(s) for run {self.run_id}.")
            return self._validate_rank_files(files)

        elif isinstance(rank_cfg, list | tuple | oc.listconfig.ListConfig):
            files = []
            for r in rank_cfg:
                fname = self.results_dir / (
                    f"validation_chkpt{self.mini_epoch:05d}_rank{int(r):04d}.{self.zarr_ext}"
                )
                if not fname.exists():
                    raise FileNotFoundError(f"Zarr file {fname} does not exist.")
                files.append(fname)
            return self._validate_rank_files(sorted(files))

        else:
            raise ValueError(
                f"Invalid rank config: {rank_cfg!r}. Use an int, 'all', or a list of ints."
            )

    def _validate_rank_files(self, files: list[Path]) -> list[Path]:
        """Validate that rank files have the expected format."""
        for f in files:
            is_valid = (self.zarr_ext == "zarr" and f.is_dir()) or (
                self.zarr_ext == "zip" and f.is_file()
            )
            if not is_valid:
                raise FileNotFoundError(
                    f"Zarr file {f} has unexpected format ({self.zarr_ext}). "
                    f"Expected directory for 'zarr' or file for 'zip'."
                )
        return files

    def _read_rank_metadata(self) -> dict:
        """Read the streams and forecast steps, which all ranks of a run share, from one rank."""
        return {
            "streams": set(self._meta_zio.streams),
            "forecast_steps": set(int(f) for f in self._meta_zio.forecast_steps),
        }

    def _open_any_rank_for_metadata(self):
        """Open a rank file for metadata queries. Tries each rank until one succeeds.

        Returns the opened ``ZarrIO``; the reader keeps it open for its lifetime (every
        open of a zip store parses its whole central directory) and ``close`` releases it.
        """
        for rank_file in self.rank_files:
            try:
                return zarrio_reader(rank_file).__enter__()
            except Exception:
                _logger.warning(f"Failed to open {rank_file.name} for metadata, trying next...")
        raise RuntimeError("No rank files could be opened for metadata queries.")

    def _metadata_group(self, stream: str, sample_pos: int, fstep_pos: int):
        """The ``prediction`` zarr group of one item of the open metadata rank file: the
        sample and forecast step at these positions of the file's lists (the last ones when
        it has fewer).  For the queries that need an array's shape or coordinates only:
        loading the item (``ZarrIO.get_data`` and ``as_xarray``) reads every array of it.

        Parameters
        ----------
        stream : str
            Stream name.
        sample_pos, fstep_pos : int
            Positions in the file's sample and forecast-step lists.

        Returns
        -------
        zarr.Group
            The group ``{sample}/{stream}/{fstep}/prediction`` of the open file.
        """
        zio = self._meta_zio
        sample = zio.samples[min(sample_pos, len(zio.samples) - 1)]
        fstep = zio.forecast_steps[min(fstep_pos, len(zio.forecast_steps) - 1)]
        return zio.data_root[f"{sample}/{stream}/{fstep}/prediction"]

    @staticmethod
    def _local_samples(zarr_file: Path) -> list[int]:
        """The local sample indices of one rank file.

        Parameters
        ----------
        zarr_file : Path
            The rank file; opened and closed here.

        Returns
        -------
        list[int]
            Its samples, sorted.
        """
        with zarrio_reader(zarr_file) as zio:
            return sorted(int(s) for s in zio.samples)

    def _get_rank_sample_map(
        self, up_to_sample: int | None = None
    ) -> dict[Path, tuple[list[int], int]]:
        """The mapping rank_file → (local_samples, global_offset) of the rank files indexed
        so far, in file order.

        Since all ranks use local indices (0, 1, ...), we assign global offsets:
        rank0: offset=0, rank1: offset=len(rank0_samples), etc.  Indexing a rank file opens
        it (a zip store parses its whole central directory), so the files are indexed in
        order on parallel threads (as many as the reader's I/O workers), one round of the
        threads at a time, only until the offset passes *up_to_sample* (the largest sample
        a caller needs); all of them at once for ``None``.

        Parameters
        ----------
        up_to_sample : int or None
            The largest global sample index a caller needs; ``None`` indexes every file.

        Returns
        -------
        dict[Path, tuple[list[int], int]]
            ``rank_file -> (local samples, global offset)`` of the files indexed so far.
        """
        indexed = len(self._rank_sample_map)
        offset = sum(len(local) for local, _ in self._rank_sample_map.values())
        while len(self._rank_sample_map) < len(self.rank_files) and (
            up_to_sample is None or offset <= up_to_sample
        ):
            todo = self.rank_files[len(self._rank_sample_map) :]
            if up_to_sample is not None:
                todo = todo[: self._num_io_workers]
            # Opening a rank file is I/O bound, so open them on parallel threads.
            with ThreadPoolExecutor(max_workers=min(self._num_io_workers, len(todo))) as pool:
                all_local = list(pool.map(self._local_samples, todo))
            for zarr_file, local in zip(todo, all_local, strict=True):
                self._rank_sample_map[zarr_file] = (local, offset)
                offset += len(local)
        if len(self._rank_sample_map) > indexed:
            _logger.info(
                f"Indexed {offset} samples across {len(self._rank_sample_map)}/"
                f"{len(self.rank_files)} rank file(s)."
            )
        return self._rank_sample_map

    def _merge_fsteps(self, all_das: dict, global_sample_coords) -> dict:
        """Merge lists of DataArrays for each forecast step across ranks.

        For gridded data (dims include 'sample'), concatenates along 'sample'
        and re-indexes to global sample coordinates.
        For scatter data (no 'sample' dim), concatenates along 'ipoint'
        and promotes the scalar 'sample' coord to a per-ipoint coordinate
        so that downstream groupby("sample") works correctly.
        """
        merged = {}
        for fstep, das in all_das.items():
            concat_dim = "sample" if "sample" in das[0].dims else "ipoint"

            if concat_dim == "ipoint":
                # Scatter: promote scalar 'sample' to per-ipoint so it
                # survives concatenation and enables groupby("sample").
                das = [self._promote_scalar_sample(da) for da in das]

            combined = (
                xr.concat(das, dim=concat_dim, coords="different", compat="equals")
                if len(das) > 1
                else das[0]
            )

            combined = self._reindex_merged_coords(combined, concat_dim, global_sample_coords)
            merged[fstep] = combined
        return merged

    @staticmethod
    def _reindex_merged_coords(
        da: xr.DataArray, concat_dim: str, global_sample_coords: NDArray
    ) -> xr.DataArray:
        """Re-index coordinates after cross-rank concatenation to avoid duplicates.

        Each rank file uses local indices (0, 1, 2, …) for both samples and
        ipoints.  After concatenation these overlap, so we replace them with
        unique global coordinates:
        - For gridded data (concat along 'sample'): assign contiguous global
          sample indices derived from the rank offsets.
        - For scatter data (concat along 'ipoint'): assign a fresh 0-based
          ipoint range covering the combined length.
        """
        if "sample" in da.dims:
            da = da.assign_coords(sample=global_sample_coords[: len(da.sample)])
        if concat_dim == "ipoint" and "ipoint" in da.dims:
            da = da.assign_coords(ipoint=np.arange(da.sizes["ipoint"]))
        return da

    @staticmethod
    def _promote_scalar_sample(da: xr.DataArray) -> xr.DataArray:
        """Promote a scalar 'sample' coordinate to a per-ipoint array."""
        if "sample" in da.coords and da.coords["sample"].ndim == 0:
            sample_val = da.coords["sample"].item()
            n_ip = da.sizes["ipoint"]
            da = da.drop_vars("sample").assign_coords(sample=("ipoint", np.full(n_ip, sample_val)))
        return da

    def get_data(
        self,
        stream: str,
        samples: list[int] | None = None,
        fsteps: list[int] | None = None,
        channels: list[str] | None = None,
        ensemble: list[str] | None = None,
    ) -> ReaderOutput:
        """Load prediction and target data via direct zarr array access.

        When multiple rank files are present, their (sample, forecast step) items are read
        in one pool and the ranks concatenated along the sample dimension with re-indexed
        global samples.

        Parameters
        ----------
        stream : str
            Stream name to retrieve data for.
        samples, fsteps, channels, ensemble
            Optional filters; ``None`` means "all".

        Returns
        -------
        ReaderOutput
            target/prediction dicts of xarray DataArrays keyed by forecast step.
        """
        resolved_ensemble = to_list(ensemble or self.get_ensemble(stream))
        ens_select = EnsembleSelect.from_names(resolved_ensemble, self.get_ensemble(stream))
        resolved_fsteps = sorted(int(f) for f in (fsteps or self.get_forecast_steps()))
        resolved_channels = to_list(
            channels or self.get_stream(stream).get("channels", self.get_channels(stream))
        )

        # Determine which ranks to load based on requested global samples; the rank files
        # after the one holding the largest requested sample are never indexed
        requested_globals = set(int(s) for s in (samples or self.get_samples()))
        rank_sample_map = self._get_rank_sample_map(max(requested_globals))

        all_targets: dict[int, list[xr.DataArray]] = {}
        all_predictions: dict[int, list[xr.DataArray]] = {}
        loads = []  # per rank file to read: (rank file, its local samples, their global labels)
        for rank_file, (local_samples, global_offset) in rank_sample_map.items():
            rank_globals = set(range(global_offset, global_offset + len(local_samples)))
            if not rank_globals & requested_globals:
                continue
            rank_local_to_load = [
                local_samples[g - global_offset] for g in sorted(rank_globals & requested_globals)
            ]
            rank_global_labels = sorted(rank_globals & requested_globals)
            _logger.info(
                f"RUN {self.run_id} [rank {rank_file.stem.split('rank')[-1]}]: "
                f"Loading {len(rank_local_to_load)} samples"
            )
            _logger.debug(
                f"RUN {self.run_id} [rank {rank_file.stem.split('rank')[-1]}]: "
                f"local indices {rank_local_to_load}, "
                f"global samples {sorted(rank_globals & requested_globals)}"
            )
            loads.append((rank_file, rank_local_to_load, rank_global_labels))

        # coordinates and channel names of the rank files not read yet, in parallel (each
        # read parses the zip's central directory), then kept for the next get_data calls
        missing = [rf for rf, _, _ in loads if (rf, stream) not in self._cached_coords_meta]
        coords_calls = [
            delayed(_read_coords_and_meta)(
                str(rf), stream, resolved_fsteps[0], str(rf).endswith(".zip")
            )
            for rf in missing
        ]
        coords_metas = dispatch_parallel(
            coords_calls,
            n_workers=self._num_io_workers,
            backend="loky",
            desc=f"RUN {self.run_id} - {stream}: coordinates of {len(missing)} rank file(s)",
        )
        for rank_file, coords_meta in zip(missing, coords_metas, strict=True):
            self._cached_coords_meta[(rank_file, stream)] = coords_meta

        states = [
            build_io_state(
                self.run_id,
                rank_file,
                stream,
                self.get_stream(stream),
                self.get_channels(stream),
                self.is_gridded_data(stream),
                resolved_fsteps,
                rank_local_to_load,
                resolved_channels,
                resolved_ensemble,
                self._num_io_workers,
                ens_select,
                rank=rank_file.stem.split("rank")[-1],
                sample_labels=rank_global_labels,
                target_source=self._get_target_source(stream),
                coords_meta=self._cached_coords_meta[(rank_file, stream)],
            )
            for rank_file, rank_local_to_load, rank_global_labels in loads
        ]

        # the (sample, forecast step) items of all zip rank files in one pool: a rank file
        # alone has few items for the workers
        zip_calls = [call for state in states if state.is_zip for call in read_sample_calls(state)]
        zip_results = dispatch_parallel(
            zip_calls,
            n_workers=self._num_io_workers,
            backend="loky",
            desc=f"RUN {self.run_id} - {stream}: {len(zip_calls)} items of {len(states)} rank(s)",
            verbose=5,
        )
        next_result = 0
        for state in states:
            if state.is_zip:
                n_items = len(state.samples) * len(state.fsteps)
                result = get_data_zipstore(state, zip_results[next_result : next_result + n_items])
                next_result += n_items
            else:
                result = get_data_dirstore(state)
            for fstep, da in result.target.items():
                all_targets.setdefault(fstep, []).append(da)
            for fstep, da in result.prediction.items():
                all_predictions.setdefault(fstep, []).append(da)
        ranks_loaded = len(states)

        global_sample_coords = np.array(sorted(requested_globals))

        merged_targets = self._merge_fsteps(all_targets, global_sample_coords)
        merged_predictions = self._merge_fsteps(all_predictions, global_sample_coords)

        ranks_skipped = len(self.rank_files) - ranks_loaded
        _logger.info(
            f"RUN {self.run_id}: Multi-rank load complete. "
            f"{len(global_sample_coords)} samples × {len(merged_targets)} fsteps "
            f"(including sub-steps) "
            f"from {ranks_loaded}/{len(self.rank_files)} ranks "
            f"({ranks_skipped} skipped)."
        )
        return ReaderOutput(target=merged_targets, prediction=merged_predictions)

    def get_stream(self, stream: str):
        """Return the config dictionary for a particular stream.

        Returns an empty dictionary if the stream does not exist in the Zarr files.
        """
        if stream in self._validated_metadata["streams"]:
            return self.eval_cfg.streams.get(stream, {})
        return {}

    def get_samples(self, up_to: int | None = None) -> set[int]:
        """Get global sample indices across all rank files.

        Assigns contiguous global indices: rank0 gets 0..N0-1, rank1 gets N0..N0+N1-1, etc.

        Parameters
        ----------
        up_to : int or None
            With *up_to*, the rank files are indexed only as far as that sample
            (``_get_rank_sample_map``): the samples of the files beyond it are left out.

        Returns
        -------
        set[int]
            The global sample indices of the files indexed.
        """
        rank_sample_map = self._get_rank_sample_map(up_to)
        return set(range(sum(len(local) for local, _ in rank_sample_map.values())))

    def get_forecast_steps(self) -> set[int]:
        """Get the set of forecast steps (validated across all ranks at init)."""
        return self._validated_metadata["forecast_steps"]

    def get_forecast_substep_valid_times(self, stream: str) -> set[str]:
        """Get the set of forecast times from a rank file."""
        if not self.is_gridded_data(stream):
            _logger.warning(f"Stream {stream} is not gridded. Forecast times cannot be retrieved.")
            return set()

        if stream not in self._cached_substep_times:
            # the same split as io_workers._read_sample: one sub-step per unique time
            unique_lead = np.unique(np.asarray(self._metadata_group(stream, 0, 0)["times"]))
            self._cached_substep_times[stream] = set(str(lt) for lt in unique_lead)
        return self._cached_substep_times[stream]

    @staticmethod
    def _source_interval(group) -> tuple[np.datetime64, np.datetime64]:
        """Start and end of the source window of a ``prediction`` group; the end is the
        initialisation time."""
        interval = group.attrs.get("source_interval")
        if not interval:
            raise ValueError(
                f"{group.path} has no source_interval, which a selection by UTC hour needs."
            )
        return np.datetime64(interval["start"], "ns"), np.datetime64(interval["end"], "ns")

    def _read_init_times(self, zarr_file: Path, stream: str, samples: dict[int, int]) -> dict:
        """The initialisation times of *samples* (global -> local index) of one rank file."""
        fstep = min(self.get_forecast_steps())
        with zarrio_reader(zarr_file) as zio:
            return {
                s: self._source_interval(zio.data_root[f"{local}/{stream}/{fstep}/prediction"])[1]
                for s, local in samples.items()
            }

    def get_init_times(self, stream: str, samples: list[int]) -> dict[int, np.datetime64]:
        """The initialisation time per (global) sample, read once from the rank files."""
        missing = set(samples) - set(self._cached_init_times)
        if missing:
            by_file = {
                rank_file: {offset + i: s for i, s in enumerate(local) if offset + i in missing}
                for rank_file, (local, offset) in self._get_rank_sample_map(max(missing)).items()
            }
            with ThreadPoolExecutor(max_workers=self._num_io_workers) as pool:
                futures = [
                    pool.submit(self._read_init_times, rank_file, stream, in_file)
                    for rank_file, in_file in by_file.items()
                    if in_file
                ]
                for future in futures:
                    self._cached_init_times.update(future.result())
        return {s: self._cached_init_times[s] for s in samples}

    def _get_lead_times(self, stream: str) -> tuple[list[np.timedelta64], np.timedelta64]:
        """The lead time of each sub-step of forecast step 1, and the time between two steps.

        Read from the valid times of two steps of a gridded stream (the ``time_step`` of the
        config is not that of the data for aggregated outputs).  A stream without sub-steps
        has the start of the step's window, from the config.
        """
        if stream not in self._cached_lead_times:
            first, *others = [int(f) for f in self._meta_zio.forecast_steps[:2]]
            group = self._metadata_group(stream, 0, 0)
            start, end = self._source_interval(group)
            times = np.unique(np.asarray(group["times"]))
            next_times = np.asarray(self._metadata_group(stream, 0, 1)["times"])
            if self.is_gridded_data(stream) and len(times) and len(next_times):
                step = (next_times.min() - times[0]) // (others[0] - first if others else 1)
                leads = list(times - end)
            else:
                stages = ("test_config", "validation_config", "training_config")
                forecasts = [(self.inference_cfg.get(s) or {}).get("forecast") for s in stages]
                time_steps = [f.time_step for f in forecasts if f and f.get("time_step")]
                if not time_steps:
                    raise ValueError(f"RUN {self.run_id}: no forecast.time_step in its config.")
                step = parse_timedelta(time_steps[0])
                leads = [first * step - (end - start)]
            self._cached_lead_times[stream] = ([t - (first - 1) * step for t in leads], step)
        return self._cached_lead_times[stream]

    def substep_labels(self, stream: str, fsteps: list[int], mode: str | None = None) -> list[int]:
        """The forecast-step labels of the data of the zarr forecast steps *fsteps*.

        ``get_data`` splits a step of a gridded stream into its sub-steps (one per valid
        time) and labels sub-step ``i`` of step ``fs`` as ``(fs - 1) * n_sub + i + 1``
        (``io_orchestration._store_substep``); a stream without sub-steps keeps its steps.
        With *mode*, only the labels valid at the UTC hours of the ``forecast_step`` of that
        config block for at least one of its samples.
        """
        n_sub = (
            len(self.get_forecast_substep_valid_times(stream))
            if self.is_gridded_data(stream)
            else 1
        )
        n_sub = max(1, n_sub)
        labels = [(f - 1) * n_sub + i + 1 for f in fsteps for i in range(n_sub)]
        hours = self.get_utc_hours(stream, mode, "forecast_step") if mode else None
        if hours is None:
            return labels
        if (stream, mode) not in self._cached_start_times:
            # the samples of the config; a window without steps, which are selected with these
            block = self._get_channels_fsteps_samples(stream, mode, {"forecast_step": []})
            samples = self.get_samples()
            if block.samples is not None:
                samples = samples & set(block.samples)
            init_times = np.array(list(self.get_init_times(stream, sorted(samples)).values()))
            self._cached_start_times[stream, mode] = np.unique(init_times)
        starts = self._cached_start_times[stream, mode]
        return [
            label
            for label in labels
            if self.at_utc_hours(starts + self._lead_time(stream, label), hours).any()
        ]

    def _lead_time(self, stream: str, label: int) -> np.timedelta64:
        """The lead time of a forecast-step label (``substep_labels``)."""
        leads, step = self._get_lead_times(stream)
        return leads[(label - 1) % len(leads)] + (label - 1) // len(leads) * step

    def select_valid_hours(self, data: ReaderOutput, stream: str, mode: str) -> ReaderOutput:
        """*data* with, at each forecast step, only the samples valid at the UTC hours of the
        ``forecast_step`` of the config's *mode* block; a step may be left without samples."""
        hours = self.get_utc_hours(stream, mode, "forecast_step")
        if hours is None:
            return data
        selected = ReaderOutput({}, {})
        for label, da in data.target.items():
            init_times = self.get_init_times(stream, np.unique(da.sample.values).tolist())
            lead_time = self._lead_time(stream, label)
            samples = [s for s, t in init_times.items() if self.at_utc_hours(t + lead_time, hours)]
            step = data.subset(samples, [label])
            selected.target.update(step.target)
            selected.prediction.update(step.prediction)
        return selected

    def get_ensemble(self, stream: str | None = None) -> list[str]:
        """Get the list of ensemble member names for a given stream.

        Parameters
        ----------
        stream :
            The name of the stream to get ensemble members for.

        Returns
        -------
            A list of ensemble members.
        """
        _logger.debug(f"Getting ensembles for stream {stream}...")

        if stream not in self._cached_ensemble:
            data = self._metadata_group(stream, 0, 0)["data"]
            n_ipoint, n_channel, *ens_axis = data.shape  # (ipoint, channel[, ens]) of ZarrIO
            n_ens = ens_axis[0] if ens_axis else 1  # no ens axis: the pseudo member of as_xarray
            self._cached_ensemble[stream] = list(np.arange(n_ens))
        return self._cached_ensemble[stream]

    def is_gridded_data(self, stream: str) -> bool:
        """Check if lat/lon coordinates are regularly spaced for a given stream.

        Parameters
        ----------
        stream :
            The name of the stream to check.

        Returns
        -------
            True if the stream is regularly spaced. False otherwise.
        """
        if stream not in self._cached_is_gridded:
            self._cached_is_gridded[stream] = self._compute_is_gridded(stream)
        return self._cached_is_gridded[stream]

    def _compute_is_gridded(self, stream: str) -> bool:
        """is_gridded_data logic, called once per stream and cached."""
        _logger.debug(f"Checking regular spacing for stream {stream}...")

        max_num_target = self.get_inference_stream_attr(stream, "max_num_targets", -1)
        if max_num_target != -1:
            _logger.warning(
                f"WARNING: Stream '{stream}' has max_num_targets={max_num_target} (!= -1), "
                "indicating variable-length observations (scatter data)."
            )
            return False

        # The (ipoint, 2) lat/lon arrays of two items: the first sample and forecast step,
        # and the second ones (the first again when the file has one).
        coords = np.asarray(self._metadata_group(stream, 0, 0)["coords"])
        coords1 = np.asarray(self._metadata_group(stream, 1, 1)["coords"])

        lat, lon = coords[..., 0], coords[..., 1]
        lat1, lon1 = coords1[..., 0], coords1[..., 1]
        if (
            lat.shape != lat1.shape
            or lon.shape != lon1.shape
            or not (
                np.allclose(np.sort(lat), np.sort(lat1))
                and np.allclose(np.sort(lon), np.sort(lon1))
            )
        ):
            _logger.debug("Latitude and/or longitude coordinates are not regularly spaced.")
            return False
        else:
            _logger.debug("Latitude and longitude coordinates are regularly spaced.")
            return True
