# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Module-level loky worker functions and direct zarr I/O helpers.

These are module-level (not class-bound) so they are pickable and can be
dispatched to loky / ProcessPoolExecutor workers.
"""

import contextlib
import logging
import math
import zipfile

import numpy as np
import zarr
from numcodecs.zstd import Zstd
from numpy.typing import NDArray
from zarr.codecs import BytesCodec, ShardingCodec, ZstdCodec
from zarr.codecs.bytes import Endian
from zarr.codecs.sharding import MAX_UINT_64, ShardingCodecIndexLocation

from weathergen.evaluate.utils.derived_channels import is_derivable_channel

_logger = logging.getLogger(__name__)


def _compute_early_channel_selection(
    read_channels: list[str],
    requested_channels: list[str],
    stream_cfg: dict,
) -> tuple[list[int] | None, list[str]]:
    """Compute channel indices for early selection in _read_sample.

    When the stream does NOT use derived channels, we can select only the
    requested channels at the numpy level inside each worker, avoiding
    the transfer and stacking of unrequested channels.

    Parameters
    ----------
    read_channels : list[str]
        Full list of channels available in the zarr store.
    requested_channels : list[str]
        Channels the user requested for evaluation/plotting.
    stream_cfg : dict
        Stream configuration (checked for ``derive_channels`` key).

    Returns
    -------
    channel_idxs : list[int] | None
        Indices into ``read_channels`` to select, or ``None`` to read all.
    effective_channels : list[str]
        Channel names that will be returned (subset or full list).
    """
    # If derived channels are configured, or any requested channel is
    # auto-derivable (e.g. 10ff), we must keep ALL channels so that the
    # derivation logic in _select_channels has its source data.
    if "derive_channels" in stream_cfg:
        return None, read_channels

    if any(is_derivable_channel(ch) for ch in requested_channels):
        return None, read_channels

    # Find the intersection: requested channels that exist in the zarr store
    available_set = set(read_channels)
    needed = [ch for ch in requested_channels if ch in available_set]

    # If all channels are requested anyway, or the intersection is empty,
    # skip early selection.
    if not needed or len(needed) == len(read_channels):
        return None, read_channels

    # Build index list preserving zarr order for stable indexing
    chan_to_idx = {ch: i for i, ch in enumerate(read_channels)}
    idxs = sorted(chan_to_idx[ch] for ch in needed)
    effective = [read_channels[i] for i in idxs]

    _logger.debug(
        f"Early channel selection: {len(effective)}/{len(read_channels)} channels "
        f"({', '.join(effective[:5])}{'...' if len(effective) > 5 else ''})"
    )
    return idxs, effective


def _read_channels(
    array: zarr.Array, channel_idxs: list[int] | None, zip_file: zipfile.ZipFile | None = None
) -> NDArray:
    """
    Read a ``(ipoints, channels[, ens])`` zarr array, keeping only ``channel_idxs``.

    Parameters
    ----------
    array : zarr.Array
        Prediction or target data array.
    channel_idxs : list[int] | None
        Channel indices to read, or ``None`` for all channels.
    zip_file : zipfile.ZipFile | None
        The open zip of a ZipStore array: a sharded array with zstd chunks is then read
        shard by shard from the zip, the other arrays through zarr.

    Returns
    -------
    NDArray
        The array with only the selected channels.

    Notes
    -----
    The shards of the inference output are larger than the array along the channel and
    ensemble axes, so zarr never reads a shard whole: it fetches the inner chunks (53 KB
    each) one by one, each a seek and a read in the zip with asyncio overhead per chunk.
    One zip read per shard and a plain loop over its chunks reads the same bytes about
    six times faster.
    """
    sharding = array.metadata.codecs[0] if array.shards is not None else None
    if (
        zip_file is None
        or not isinstance(sharding, ShardingCodec)
        or sharding.index_location != ShardingCodecIndexLocation.end
        or [type(codec) for codec in sharding.codecs] != [BytesCodec, ZstdCodec]
        or sharding.codecs[0].endian != Endian.little
        or array.order != "C"
    ):
        if channel_idxs is None:
            return np.asarray(array)
        selection = (slice(None), channel_idxs) + (slice(None),) * (array.ndim - 2)
        return array.oindex[selection]

    shape, shards, chunks = array.shape, array.shards, array.chunks
    chunks_per_shard = tuple(s // c for s, c in zip(shards, chunks, strict=True))
    # the shard index at its end: (offset, nbytes) of each inner chunk, then a crc32c
    index_nbytes = 2 * 8 * math.prod(chunks_per_shard) + 4
    wanted = set(range(shape[1])) if channel_idxs is None else set(channel_idxs)
    members = set(zip_file.namelist())
    zstd = Zstd()
    out = np.full(shape, array.fill_value, dtype=array.dtype)
    for shard in np.ndindex(*(math.ceil(n / s) for n, s in zip(shape, shards, strict=True))):
        member = f"{array.path}/{array.metadata.chunk_key_encoding.encode_chunk_key(shard)}"
        if member not in members:
            continue  # a shard never written: the fill value
        blob = zip_file.read(member)
        index = np.frombuffer(blob[-index_nbytes:-4], dtype="<u8").reshape(*chunks_per_shard, 2)
        for chunk in np.ndindex(*chunks_per_shard):
            offset, nbytes = index[chunk]
            start = [
                s * ss + c * cs for s, c, ss, cs in zip(shard, chunk, shards, chunks, strict=True)
            ]
            if offset == MAX_UINT_64 or any(st >= n for st, n in zip(start, shape, strict=True)):
                continue  # an empty chunk, or one beyond the array in the padded last shard
            if wanted.isdisjoint(range(start[1], start[1] + chunks[1])):
                continue
            block = np.frombuffer(zstd.decode(blob[offset : offset + nbytes]), dtype=array.dtype)
            target = tuple(
                slice(st, min(st + c, n)) for st, c, n in zip(start, chunks, shape, strict=True)
            )
            out[target] = block.reshape(chunks)[tuple(slice(0, t.stop - t.start) for t in target)]
    if channel_idxs is None:
        return out
    return out[:, channel_idxs]


def _read_sample(
    zarr_path: str,
    sample: int,
    stream: str,
    fsteps: list[int],
    channel_idxs: list[int],
    is_zip: bool,
    read_coords: bool = False,
    is_gridded: bool = True,
    read_target: bool = True,
) -> tuple[list[NDArray], list[NDArray | None], list[NDArray], dict]:
    """
    Read all forecast steps for one sample via direct zarr array access.

    Bypasses ZarrIO / OutputDataset / as_xarray / dask for maximum speed.
    Each worker opens its own zarr store handle (safe for both ZipStore and
    LocalStore).

    Parameters
    ----------
    zarr_path : str
        Path to the zarr store (.zarr directory or .zip file).
    sample : int
        Sample index to read.
    stream : str
        Stream name (e.g. "ERA5").
    fsteps : list[int]
        Forecast steps to read.
    channel_idxs : list[int]
        Pre-computed indices into the channel axis (select only needed channels).
    is_zip : bool
        Whether the store is a ZipStore (.zip).
    read_coords : bool
        If True, also read per-sample coords (needed for scatter/non-gridded data).
    is_gridded : bool
        If True, split by unique valid_times to create sub-steps (gridded data
        with multiple forecast sub-steps per fstep).  If False (scatter/obs data),
        keep all observations in a single array per fstep — each observation has
        its own time and splitting would create one array per observation.
    read_target : bool
        If False, skip the zarr ``target`` group; targets are ``None`` and
        filled later by an :class:`AnemoiTargetSource`.

    Returns
    -------
    preds_all : list[np.ndarray]
        Per-fstep prediction arrays, shape (ipoints, channels[, ens]).
        For sub-steps, multiple arrays per fstep (one per unique valid_time).
    targets_all : list[np.ndarray]
        Per-fstep target arrays, shape (ipoints, channels).
    times_all : list[np.ndarray]
        Per-fstep time arrays (unique times per entry).
    meta : dict
        Metadata: {"source_interval": ..., "n_substeps": list[int],
                    "coords": list[np.ndarray | None]} where coords has
                    one entry per fstep (each may be None or shape (n_ip, 2)).
    """
    if is_zip:
        store = zarr.storage.ZipStore(zarr_path, mode="r")
        ds = zarr.open_group(store=store, mode="r")
        zip_file = zipfile.ZipFile(zarr_path)  # the data arrays are read from it shard by shard
    else:
        store = zarr.storage.LocalStore(zarr_path)
        ds = zarr.open_group(store=store, mode="r")
        zip_file = None

    preds_all, targets_all, times_all = [], [], []
    n_substeps = []  # track how many sub-steps per fstep
    source_interval = None

    # Recover the source interval once per sample. Older outputs store source
    # timestamps under ``.../0/source/times``; newer ones persist the same
    # metadata in the target/prediction group attrs.
    try:
        source_times = np.asarray(ds[f"{sample}/{stream}/0/source/times"])
        source_window_start = str(np.min(source_times))
        source_window_end = str(np.max(source_times))
        source_interval = {"start": source_window_start, "end": source_window_end}
    except (KeyError, AttributeError):
        source_interval = {}
        for fs in fsteps:
            base = f"{sample}/{stream}/{fs}"
            for group_name in ("target", "prediction"):
                try:
                    group = ds[f"{base}/{group_name}"]
                except KeyError:
                    continue

                source_interval_attr = group.attrs.get("source_interval")
                if source_interval_attr:
                    source_interval = dict(source_interval_attr)
                    break
            if source_interval:
                break

    for fs in fsteps:
        base = f"{sample}/{stream}/{fs}"

        # Direct array access — bypasses OutputDataset/as_xarray/dask entirely.
        # Channels are selected in the zarr read so unneeded chunks are never decoded.
        pred_data = _read_channels(ds[f"{base}/prediction/data"], channel_idxs, zip_file)
        target_data = (
            _read_channels(ds[f"{base}/target/data"], channel_idxs, zip_file)
            if read_target
            else None
        )
        times_data = np.asarray(ds[f"{base}/prediction/times"])

        # Handle sub-steps (gridded data with multiple valid_times per fstep).
        # For scatter/observation data each observation has its own timestamp,
        # so splitting by unique time would create one tiny array per obs —
        # thousands of them — causing the assembly code to hang.
        unique_times = np.unique(times_data)
        if is_gridded and len(unique_times) > 1:
            count = 0
            for ut in unique_times:
                mask = times_data == ut
                preds_all.append(pred_data[mask])
                targets_all.append(None if target_data is None else target_data[mask])
                count += 1
            times_all.append(unique_times)
            n_substeps.append(count)
        else:
            preds_all.append(pred_data)
            targets_all.append(target_data)
            # For scatter data, keep the full per-observation times array
            # so the DataArray builder can assign per-ipoint valid_time.
            # For gridded data with 1 unique time, unique_times suffices.
            if not is_gridded:
                times_all.append(times_data)
            else:
                times_all.append(unique_times)
            n_substeps.append(1)

    # Optionally read per-fstep coordinates (for scatter / non-gridded data).
    # Each fstep can have a different number of observations, so we read
    # the coordinate array for every fstep rather than just the first one.
    per_fstep_coords: list[NDArray | None] = []
    if read_coords and fsteps:
        for fs in fsteps:
            try:
                base_c = f"{sample}/{stream}/{fs}"
                per_fstep_coords.append(np.asarray(ds[f"{base_c}/prediction/coords"]))
            except (KeyError, AttributeError):
                per_fstep_coords.append(None)
    else:
        per_fstep_coords = [None] * len(fsteps)

    with contextlib.suppress(Exception):
        store.close()
    if zip_file is not None:
        zip_file.close()

    meta = {
        "source_interval": source_interval,
        "n_substeps": n_substeps,
        "coords": per_fstep_coords,
    }
    return preds_all, targets_all, times_all, meta


def _read_coords_and_meta(
    zarr_path: str,
    stream: str,
    fstep: int,
    is_zip: bool,
) -> tuple[NDArray, list[str], NDArray]:
    """
    Read coordinates and channel names from the zarr store (once).

    Returns
    -------
    coords : np.ndarray, shape (ipoints, 2) — lat, lon
    channels : list[str] — all channel names from zarr
    times_ref : np.ndarray — reference times from sample 0
    """
    if is_zip:
        store = zarr.storage.ZipStore(zarr_path, mode="r")
        ds = zarr.open_group(store=store, mode="r")
    else:
        store = zarr.storage.LocalStore(zarr_path)
        ds = zarr.open_group(store=store, mode="r")

    base = f"0/{stream}/{fstep}"
    coords = np.asarray(ds[f"{base}/prediction/coords"])
    times_ref = np.asarray(ds[f"{base}/prediction/times"])

    # Read channel names from group attributes
    pred_group = ds[f"{base}/prediction"]
    channels = list(pred_group.attrs.get("channels", []))

    with contextlib.suppress(Exception):
        store.close()

    return coords, channels, times_ref
