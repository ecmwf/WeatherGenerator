# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Orchestration logic for the zarr I/O path.

The two implementations (LocalStore fstep-serial, ZipStore all-fsteps-at-once)
and all their shared sub-routines live here so that WeatherGenZarrReader stays
focused on the public API and caching.
"""

import contextlib
import logging
import os
import resource
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from joblib import Parallel, delayed
from joblib.externals.loky import get_reusable_executor
from numpy.typing import NDArray

from weathergen.evaluate.io.data.dataarray_builders import (
    EnsembleSelect,
    Regridder,
    build_gridded_dataarrays,
    build_scatter_dataarrays,
)
from weathergen.evaluate.io.data.dataarray_postprocessing import (
    add_lead_time_coord,
    select_channels,
)
from weathergen.evaluate.io.data.io_workers import (
    _compute_early_channel_selection,
    _read_coords_and_meta,
    _read_sample,
)
from weathergen.evaluate.io.data.target_sources import AnemoiTargetSource, TargetRequest
from weathergen.evaluate.io.io_reader import ReaderOutput
from weathergen.evaluate.utils.derived_channels import scale_z_channels

_logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared state passed from WeatherGenZarrReader into the impl functions.
# Using a dataclass avoids threading `self` through module-level functions
# while keeping the call sites readable.
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class IOState:
    """Resolved I/O parameters for one get_data call."""

    run_id: str
    zarr_path: str
    is_zip: bool
    stream: str
    stream_cfg: dict
    fsteps: list[int]
    samples: list[int]
    channels: list[str]
    ensemble: list[str]
    ens_select: EnsembleSelect
    is_gridded: bool
    channel_idxs: list[int] | None
    read_channels: list[str]
    coords: NDArray
    lat: NDArray
    lon: NDArray
    n_workers: int
    regridder: Regridder | None = None  # shared Regridder instance (caches matrices + opts)
    backend: str = "loky"
    rank: str = "0000"
    offset: np.timedelta64 | None = (
        None  # fallback offset in hours for init_time when source_interval is missing
    )
    sample_labels: list[int] | None = None  # global sample indices for coordinate labeling
    target_source: AnemoiTargetSource | None = None  # if set, targets come from here, not zarr
    group: str = "prediction"  # the zarr group read: "source" for the model input (step 0)

    def get_sample_labels(self) -> list[int]:
        """Return global sample labels (falls back to local samples if not set)."""
        return self.sample_labels if self.sample_labels is not None else self.samples


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def get_num_workers(*, check_process_headroom: bool = False, max_workers: int | None = None) -> int:
    """Determine safe number of parallel workers.

    Parameters
    ----------
    check_process_headroom : bool
        When *True* (useful for ``loky`` / process-based backends), also
        verify that the user has enough ``RLIMIT_NPROC`` headroom before
        returning > 1.  If headroom is dangerously low the function
        returns 1 regardless of the CPU-based estimate.
    max_workers : int | None
        Optional hard cap for max workers.  When set from the eval config
        (``max_workers`` key in the YAML), it overrides the default of 36.

    Auto-detection priority:
    1. ``$SLURM_CPUS_PER_TASK`` — CPUs allocated to this task (preferred).
    2. ``$SLURM_CPUS_ON_NODE`` — CPUs available on the node.
    3. ``os.cpu_count()`` — fallback outside Slurm.

    The detected CPU count is capped at *max_workers* (default 36).
    """
    _max_workers = max_workers if max_workers is not None else 36

    # Prefer Slurm-aware CPU counts — they reflect the actual allocation,
    # not the full node (which os.cpu_count() returns).
    slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK") or os.environ.get("SLURM_CPUS_ON_NODE")
    if slurm_cpus is not None:
        try:
            n = max(1, int(slurm_cpus))
            n = min(n, _max_workers)
            _logger.info(f"Auto-detected {slurm_cpus} Slurm CPUs. Using n_workers={n}.")
        except ValueError:
            slurm_cpus = None  # fall through

    if slurm_cpus is None:
        cpu_count = os.cpu_count() or 16
        n = max(1, min(cpu_count, _max_workers))
        _logger.info(f"No Slurm environment detected (cpu_count={cpu_count}). Using n_workers={n}.")

    # --- Optional process-headroom guard (for loky / process backends) ---
    if check_process_headroom and n > 1:
        n = _apply_process_headroom(n)

    return n


def _apply_process_headroom(n: int) -> int:
    """Reduce *n* to 1 when the user's RLIMIT_NPROC headroom is dangerously low."""
    try:
        soft_limit, _ = resource.getrlimit(resource.RLIMIT_NPROC)
        if soft_limit == resource.RLIM_INFINITY:
            soft_limit = 65536

        result = subprocess.run(
            ["ps", "-u", str(os.getuid()), "--no-headers", "-o", "pid"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        user_procs = len(result.stdout.strip().splitlines()) if result.returncode == 0 else 0

        available = soft_limit - user_procs
        if available < 64:
            _logger.info(
                f"Low process headroom ({available}/{soft_limit} slots free). Forcing n_workers=1."
            )
            return 1

        capped = min(n, available // 8)
        if capped < n:
            _logger.info(
                f"Process headroom {available}/{soft_limit} free. "
                f"Capping n_workers from {n} to {capped}."
            )
        return max(1, capped)

    except Exception as exc:
        _logger.debug(f"Could not check process headroom ({exc}). Keeping n_workers={n}.")
        return n


# Generic parallel dispatch with fallback


def dispatch_parallel(
    calls: list,
    *,
    n_workers: int,
    backend: str = "loky",
    desc: str = "",
    verbose: int = 2,
) -> list:
    """Run *calls* with ``joblib.Parallel``, falling back to sequential on error.

    Parameters
    ----------
    calls
        Pre-built ``delayed(fn)(*args, **kwargs)`` objects.
    n_workers
        Requested parallelism.  Automatically capped to ``len(calls)``.
    backend
        Joblib backend (``"loky"``, ``"threading"``, …).
    desc
        Description shown in the ``tqdm`` progress bar when running sequentially.
    verbose
        Joblib verbosity level (only used when ``n_workers > 1``).

    Returns
    -------
    list
        Collected results, one per call, in the same order as *calls*.

    Notes
    -----
    * ``Parallel(n_jobs=1)`` already runs sequentially, so the only reason we
      keep a try/except path is that **loky** can fail at pool creation time
      (RLIMIT_NPROC exhausted, sandbox issues, etc.).
    * When *n_workers* ≤ 1 **and** the backend is ``"loky"`` we also skip the
      ``Parallel`` call to avoid any pool-creation overhead.
    """
    n_tasks = len(calls)
    if n_tasks == 0:
        return []

    effective = min(n_workers, n_tasks)
    # what the pool is about, before joblib's own progress lines
    _logger.info(f"{desc}: {n_tasks} task(s) on {effective} {backend} worker(s).")

    # skip Parallel entirely when sequential loky to avoid pool-creation overhead
    if effective <= 1 and backend == "loky":
        results = [c[0](*c[1], **c[2]) for c in calls]

    # parallel: try, then fall back to sequential on pool-creation failure.
    else:
        try:
            results = Parallel(n_jobs=effective, backend=backend, verbose=verbose)(calls)
            if backend == "loky":
                with contextlib.suppress(Exception):
                    get_reusable_executor().shutdown(wait=True)
        except Exception as exc:
            _logger.warning(
                f"{desc}: parallel pool failed ({type(exc).__name__}: {exc}). "
                f"Falling back to sequential."
            )
            if backend == "loky":
                with contextlib.suppress(Exception):
                    get_reusable_executor().shutdown(wait=True)
            results = [c[0](*c[1], **c[2]) for c in calls]

    return results


def build_io_state(
    run_id: str,
    fname_zarr: Path,
    stream: str,
    stream_cfg: dict,
    all_channels: list[str],
    is_gridded: bool,
    fsteps: list[int],
    samples: list[int],
    channels: list[str],
    ensemble: list[str],
    n_io_workers: int,
    ens_select: EnsembleSelect,
    rank: str = "",
    sample_labels: list[int] | None = None,
    target_source: AnemoiTargetSource | None = None,
    coords_meta: tuple | None = None,
    group: str = "prediction",
) -> IOState:
    """Resolve all I/O parameters that are shared between the two impl paths.

    *coords_meta* is ``_read_coords_and_meta`` of this rank file and stream when the caller
    has it already (the reader caches it across its ``get_data`` calls); read here otherwise.
    """
    zarr_path = str(fname_zarr)
    is_zip = zarr_path.endswith(".zip")

    # ---- Read coordinates and channel names from zarr (once) ----
    if coords_meta is None:
        coords_meta = _read_coords_and_meta(zarr_path, stream, fsteps[0], is_zip, group)
    coords, zarr_channels, _ = coords_meta
    read_channels: list[str] = zarr_channels if zarr_channels else all_channels
    channel_idxs: list[int] | None = None if zarr_channels else list(range(len(all_channels)))
    offset = stream_cfg.get("offset")
    if offset is not None:
        offset = np.timedelta64(pd.Timedelta(offset).value, "h")
    # ---- Early channel selection (skip unrequested channels at numpy level) ----
    channel_idxs, read_channels = _compute_early_channel_selection(
        read_channels, channels, stream_cfg
    )

    lat = coords[:, 0]
    lon = coords[:, 1]

    regrid_opts = stream_cfg.get("regrid") if is_gridded else {}
    if isinstance(regrid_opts, bool) and regrid_opts:
        regrid_opts = {"target_grid": [1.5, 1.5]}

    regridder = Regridder(regrid_opts) if regrid_opts else None

    return IOState(
        run_id=run_id,
        zarr_path=zarr_path,
        is_zip=is_zip,
        stream=stream,
        stream_cfg=stream_cfg,
        fsteps=fsteps,
        samples=samples,
        channels=channels,
        ensemble=ensemble,
        ens_select=ens_select,
        is_gridded=is_gridded,
        channel_idxs=channel_idxs,
        read_channels=read_channels,
        coords=coords,
        lat=lat,
        lon=lon,
        n_workers=n_io_workers,
        rank=rank,
        offset=offset,
        regridder=regridder,
        sample_labels=sample_labels,
        target_source=target_source,
        group=group,
    )


def _parallel_read(
    zarr_path: str,
    samples: list[int],
    stream: str,
    fsteps_arg: list[int],
    channel_idxs: list[int] | None,
    is_zip: bool,
    need_coords: bool,
    is_gridded: bool,
    n_workers: int,
    backend: str,
    label: str,
    read_target: bool = True,
    group: str = "prediction",
) -> tuple[list, bool]:
    """Dispatch _read_sample over samples, with parallel→sequential fallback.

    Returns
    -------
    tuple[list, bool]
        ``(results, fell_back)`` — the per-sample results and whether
        the dispatch fell back from parallel to sequential execution.
    """
    kwargs = dict(
        zarr_path=zarr_path,
        stream=stream,
        fsteps=fsteps_arg,
        channel_idxs=channel_idxs,
        is_zip=is_zip,
        read_coords=need_coords,
        is_gridded=is_gridded,
        read_target=read_target,
        group=group,
    )

    calls = [delayed(_read_sample)(sample=s, **kwargs) for s in samples]
    effective = min(n_workers, len(calls))

    if effective <= 1:
        results = [c[0](*c[1], **c[2]) for c in calls]
        return results, False

    try:
        results = Parallel(n_jobs=effective, backend=backend, verbose=5)(calls)
        with contextlib.suppress(Exception):
            get_reusable_executor().shutdown(wait=True)
        return results, False
    except Exception as exc:
        _logger.warning(
            f"{label}: parallel pool failed ({type(exc).__name__}: {exc}). "
            f"Falling back to sequential."
        )
        with contextlib.suppress(Exception):
            get_reusable_executor().shutdown(wait=True)
        results = [c[0](*c[1], **c[2]) for c in calls]
        return results, True


def _extract_init_times(
    results: list, samples: list[int], offset: np.timedelta64 | None = None
) -> NDArray:
    """Build a (n_samples,) datetime64[ns] array of initialisation times (last source time).

    If source_interval is empty, fall back to first_valid_time - offset so that
    lead_time for the first sub-step of fstep 1 equals offset.
    """
    si_list = []
    for i in range(len(samples)):
        si = results[i][3].get("source_interval", {})
        last_str = si.get("end", None)
        if last_str is not None:
            si_list.append(np.datetime64(last_str, "ns"))
        elif offset is not None:
            # Fallback: infer init_time from the first valid_time minus 1h
            time_entry = results[i][2][0] if results[i][2] else []
            if len(time_entry) > 0:
                first_vt = np.datetime64(time_entry[0], "ns")
                si_list.append(first_vt - offset)
        else:
            si_list.append(np.datetime64("NaT", "ns"))
    return np.array(si_list)


def _fill_external_targets(state: IOState, results: list) -> None:
    """Fill the targets of worker *results* (left ``None``) from ``state.target_source``."""
    requests = []
    for ri, (preds_all, _, times_all, meta) in enumerate(results):
        k = 0
        for fi, n_sub in enumerate(meta["n_substeps"]):
            for si in range(n_sub):
                # Gridded fsteps hold one valid time per sub-step (none if empty).
                times = (
                    times_all[fi][si] if state.is_gridded and len(times_all[fi]) else times_all[fi]
                )
                requests.append(TargetRequest(ri, k, len(preds_all[k]), times))
                k += 1
    targets = state.target_source.fill_targets(requests, state.read_channels)
    for req, target in zip(requests, targets, strict=True):
        results[req.result_idx][1][req.target_idx] = target


def _assemble_substep(
    state: IOState,
    results: list,
    tars_list: list[NDArray],
    preds_list: list[NDArray],
    per_sample_valid_times: list,
    init_times: NDArray,
    forecast_step_val: int,
    fstep_idx: int,  # index into results[i][2] for scatter obs_times
) -> tuple[xr.DataArray, xr.DataArray]:
    """Build and post-process (select, scale, add lead_time) one sub-step's DataArrays.
    Parameters
    ----------
    state
        The shared I/O state.
    results
        The per-sample raw results from _parallel_read, needed for scatter coords and obs_times.
    tars_list
        List of target arrays for this sub-step, one per sample.
    preds_list
        List of prediction arrays for this sub-step, one per sample.
    per_sample_valid_times
        List of valid_time for each sample, aligned with tars_list and preds_list.
    init_times
        Array of initialisation times for each sample, aligned with tars_list and preds_list.
    forecast_step_val
        The forecast step value to assign to the output DataArrays (either fs or fstep_counter
        depending on whether this sub-step is split from a larger fstep or not).
    fstep_idx
        The index into results[i][2] to extract the obs_time for this sub-step when
        building scatter DataArrays.  For gridded DataArrays this is always 0 since
        there's only one valid_time per fstep.
    Returns
    -------
    tuple[xr.DataArray, xr.DataArray]
        The assembled and post-processed target and prediction DataArrays for this
        sub-step, ready for channel selection, scaling, and (for gridded) regridding.

    """
    if state.is_gridded:
        da_tar, da_pred = build_gridded_dataarrays(
            tars_list,
            preds_list,
            state.samples,
            state.read_channels,
            state.lat,
            state.lon,
            per_sample_valid_times,
            init_times,
            forecast_step_val,
            state.ens_select,
            regridder=state.regridder,
            run_id=state.run_id,
        )
    else:
        # meta["coords"] is a list[NDArray | None] with one entry per fstep.
        # Extract the coords for the current fstep_idx from each sample's result.
        all_coords_lists = [results[i][3].get("coords", []) for i in range(len(state.samples))]
        per_sample_coords = [
            (cl[fstep_idx] if cl and fstep_idx < len(cl) else None) for cl in all_coords_lists
        ]
        per_sample_obs_times = [results[i][2][fstep_idx] for i in range(len(state.samples))]
        da_tar, da_pred = build_scatter_dataarrays(
            tars_list,
            preds_list,
            state.get_sample_labels(),
            state.read_channels,
            per_sample_valid_times,
            init_times,
            forecast_step_val,
            state.ens_select,
            per_sample_coords,
            state.coords,
            per_sample_obs_times=per_sample_obs_times,
        )

    da_tar, da_pred = select_channels(
        da_tar, da_pred, state.stream, state.channels, state.stream_cfg
    )

    if state.is_gridded and state.group != "source":  # normalised: no unit to scale
        da_tar = add_lead_time_coord(da_tar)
        da_pred = add_lead_time_coord(da_pred)
        da_pred = scale_z_channels(da_pred, state.stream)
        da_tar = scale_z_channels(da_tar, state.stream)

    return da_tar, da_pred


def _collect_substep_valid_times(results: list, n_sub: int, sub_idx: int, fstep_idx: int) -> list:
    """Extract per-sample valid_times for one sub-step."""
    per_sample_valid_times = []
    for i in range(len(results)):
        time_entry = results[i][2][fstep_idx]
        if n_sub > 1 and sub_idx < len(time_entry):
            per_sample_valid_times.append(np.datetime64(time_entry[sub_idx], "ns"))
        elif len(time_entry) > 0:
            per_sample_valid_times.append(np.datetime64(time_entry[0], "ns"))
        else:
            per_sample_valid_times.append(np.datetime64("NaT", "ns"))
    return per_sample_valid_times


def _store_substep(
    da_tar: xr.DataArray,
    da_pred: xr.DataArray,
    n_sub: int,
    label: int,
    da_tars_dict: dict,
    da_preds_dict: dict,
) -> None:
    """Store one sub-step into the output dicts under its forecast-step *label*.

    Sub-step ``i`` of forecast step ``fs`` is labelled ``(fs - 1) * n_sub + i + 1``: the
    same label whichever forecast steps are loaded with it, so the chunks of a chunked
    evaluation merge (``build_scoring_chunk_tasks``).  Without sub-steps the label is ``fs``.
    """
    if n_sub > 1:
        da_tar = da_tar.assign_coords(forecast_step=label)
        da_pred = da_pred.assign_coords(forecast_step=label)
    da_tars_dict[label] = da_tar
    da_preds_dict[label] = da_pred


# ---------------------------------------------------------------------------
# LocalStore implementation: fstep-serial, samples-parallel
# ---------------------------------------------------------------------------


def get_data_dirstore(state: IOState) -> ReaderOutput:
    """LocalStore fast-path: one fstep at a time, all samples in parallel.

    Processes one forecast step at a time to keep peak memory bounded at
    ``n_samples × 1 × n_ipoints × n_channels × 4 bytes``.
    """
    _logger.info(
        f"RUN {state.run_id} [rank {state.rank}] - {state.stream}: "
        f"Loading {len(state.samples)} samples × "
        f"{len(state.fsteps)} fsteps via zarr I/O "
        f"(workers={state.n_workers}, backend={state.backend})..."
    )

    da_tars_dict: dict = {}
    da_preds_dict: dict = {}
    n_sub_stream: int | None = None
    init_times: NDArray | None = None
    n_workers = state.n_workers

    for fi, fs in enumerate(state.fsteps):
        _logger.info(
            f"RUN {state.run_id} [rank {state.rank}] - {state.stream}: "
            f"Reading fstep {fs} ({fi + 1}/{len(state.fsteps)})..."
        )

        results, fell_back = _parallel_read(
            zarr_path=state.zarr_path,
            samples=state.samples,
            stream=state.stream,
            fsteps_arg=[fs],
            channel_idxs=state.channel_idxs,
            is_zip=state.is_zip,
            need_coords=not state.is_gridded,
            is_gridded=state.is_gridded,
            n_workers=n_workers,
            backend=state.backend,
            label=f"RUN {state.run_id} [rank {state.rank}] - {state.stream} fstep {fs}",
            read_target=state.target_source is None,
            group=state.group,
        )
        if state.target_source is not None:
            _fill_external_targets(state, results)
        # If _parallel_read fell back to sequential, honour that for the rest
        if fell_back:
            n_workers = 1

        if init_times is None:
            init_times = _extract_init_times(results, state.samples, state.offset)

        n_sub = results[0][3]["n_substeps"][0]
        n_sub_stream = n_sub_stream or n_sub
        # the sub-step labels (_store_substep) hold only with as many sub-steps everywhere
        if any(r[3]["n_substeps"][0] != n_sub_stream for r in results):
            raise ValueError(
                f"RUN {state.run_id} - {state.stream}: forecast step {fs} does not have "
                f"{n_sub_stream} sub-steps in every sample; sub-steps must be the same in "
                "all forecast steps and samples."
            )

        for sub_idx in range(n_sub):
            tars_list = [results[i][1][sub_idx] for i in range(len(state.samples))]
            preds_list = [results[i][0][sub_idx] for i in range(len(state.samples))]
            per_sample_valid_times = _collect_substep_valid_times(results, n_sub, sub_idx, 0)

            label = (int(fs) - 1) * n_sub + sub_idx + 1
            da_tar, da_pred = _assemble_substep(
                state,
                results,
                tars_list,
                preds_list,
                per_sample_valid_times,
                init_times,
                label,
                0,
            )
            del tars_list, preds_list
            _store_substep(da_tar, da_pred, n_sub, label, da_tars_dict, da_preds_dict)

        del results

    if n_workers > 1:
        get_reusable_executor().shutdown(wait=True)

    _logger.info(
        f"RUN {state.run_id} [rank {state.rank}] - {state.stream}: I/O complete. "
        f"{len(da_tars_dict)} forecast entries loaded."
    )
    return ReaderOutput(target=da_tars_dict, prediction=da_preds_dict)


# ---------------------------------------------------------------------------
# ZipStore implementation: all fsteps per sample in one dispatch
# ---------------------------------------------------------------------------


def read_sample_calls(state: IOState) -> list:
    """The ``_read_sample`` calls of *state*, one per (sample, forecast step), in the order
    ``get_data_zipstore`` expects their results.  The calls of several rank files can share
    one pool (``WeatherGenZarrReader.get_data``).

    Parameters
    ----------
    state : IOState
        The read request of one rank file (``build_io_state``).

    Returns
    -------
    list
        ``joblib.delayed`` calls, sample-major, for ``dispatch_parallel``.
    """
    kwargs = dict(
        zarr_path=state.zarr_path,
        stream=state.stream,
        channel_idxs=state.channel_idxs,
        is_zip=state.is_zip,
        read_coords=not state.is_gridded,
        is_gridded=state.is_gridded,
        read_target=state.target_source is None,
        group=state.group,
    )
    return [
        delayed(_read_sample)(sample=s, fsteps=[fs], **kwargs)
        for s in state.samples
        for fs in state.fsteps
    ]


def get_data_zipstore(state: IOState, flat_results: list | None = None) -> ReaderOutput:
    """ZipStore fast-path: dispatch *all* (sample, fstep) pairs in parallel.

    Each worker opens its own ZipStore handle, so the zip central-directory
    is parsed once per worker (not once per task) thanks to loky worker
    reuse.  With ``samples × fsteps`` tasks the pool utilises all available
    workers instead of being capped at ``len(samples)``.

    Parameters
    ----------
    state : IOState
        The read request of one rank file (``build_io_state``).
    flat_results : list or None
        The results of ``read_sample_calls(state)`` when the caller ran them (with those
        of other rank files in one pool); read here otherwise.

    Returns
    -------
    ReaderOutput
        The targets and predictions of the request, per forecast step (sub-steps split).
    """
    n_total = len(state.samples) * len(state.fsteps)
    _logger.info(
        f"RUN {state.run_id} [rank {state.rank}] - {state.stream}: "
        f"Loading {len(state.samples)} samples × "
        f"{len(state.fsteps)} windows = {n_total} items \n"
        f"via ZipStore-parallel zarr I/O "
        f"(workers={state.n_workers}, backend={state.backend})..."
    )

    # --- Dispatch every (sample, fstep) pair as a separate task -----------
    if flat_results is None:
        flat_results = dispatch_parallel(
            read_sample_calls(state),
            n_workers=state.n_workers,
            backend=state.backend,
            desc=f"RUN {state.run_id} [rank {state.rank}] - {state.stream} (ZipStore)",
            verbose=5,
        )
    if state.target_source is not None:
        _fill_external_targets(state, flat_results)

    # --- Re-group: flat_results[sample_idx * n_fsteps + fstep_idx] --------
    n_fsteps = len(state.fsteps)
    # Gather per-sample results in the same shape as get_data_dirstore expects
    init_times = _extract_init_times(
        [flat_results[si * n_fsteps] for si in range(len(state.samples))],
        state.samples,
        state.offset,
    )

    da_tars_dict: dict = {}
    da_preds_dict: dict = {}
    n_sub_stream: int | None = None

    for fi, fs in enumerate(state.fsteps):
        # Each (sample, fstep) result has n_substeps for that single fstep
        n_sub = flat_results[fi][3]["n_substeps"][0]  # from first sample
        n_sub_stream = n_sub_stream or n_sub
        # the sub-step labels (_store_substep) hold only with as many sub-steps everywhere
        if any(
            flat_results[si * n_fsteps + fi][3]["n_substeps"][0] != n_sub_stream
            for si in range(len(state.samples))
        ):
            raise ValueError(
                f"RUN {state.run_id} - {state.stream}: forecast step {fs} does not have "
                f"{n_sub_stream} sub-steps in every sample; sub-steps must be the same in "
                "all forecast steps and samples."
            )

        for sub_idx in range(n_sub):
            tars_list = [
                flat_results[si * n_fsteps + fi][1][sub_idx] for si in range(len(state.samples))
            ]
            preds_list = [
                flat_results[si * n_fsteps + fi][0][sub_idx] for si in range(len(state.samples))
            ]
            per_sample_valid_times = []
            for si in range(len(state.samples)):
                res = flat_results[si * n_fsteps + fi]
                time_entry = res[2][0]  # single fstep → index 0
                if n_sub > 1 and sub_idx < len(time_entry):
                    per_sample_valid_times.append(np.datetime64(time_entry[sub_idx], "ns"))
                elif len(time_entry) > 0:
                    per_sample_valid_times.append(np.datetime64(time_entry[0], "ns"))
                else:
                    per_sample_valid_times.append(np.datetime64("NaT", "ns"))

            label = (int(fs) - 1) * n_sub + sub_idx + 1
            # Build a per-sample results list compatible with _assemble_substep
            per_sample_results = [
                flat_results[si * n_fsteps + fi] for si in range(len(state.samples))
            ]
            da_tar, da_pred = _assemble_substep(
                state,
                per_sample_results,
                tars_list,
                preds_list,
                per_sample_valid_times,
                init_times,
                label,
                0,  # fstep_idx is always 0 since each result has a single fstep
            )
            del tars_list, preds_list
            _store_substep(da_tar, da_pred, n_sub, label, da_tars_dict, da_preds_dict)

    del flat_results

    if state.n_workers > 1:
        get_reusable_executor().shutdown(wait=True)

    _logger.debug(
        f"RUN {state.run_id} [rank {state.rank}] - {state.stream}: ZipStore-parallel I/O complete. "
        f"{len(da_tars_dict)} forecast entries loaded."
    )
    return ReaderOutput(target=da_tars_dict, prediction=da_preds_dict)
