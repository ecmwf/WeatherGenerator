# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import dataclasses
import logging
import pathlib
import typing
from functools import cache

import astropy_healpix as hp
import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from omegaconf import OmegaConf

import weathergen.common.config as config
import weathergen.common.io as io
from weathergen.common.cf_latent_io import CFLatentWriter, LatentSpace
from weathergen.common.io import LATENT_STREAM, TimeRange, zarrio_writer
from weathergen.datasets.data_reader_base import TimeWindowHandler
from weathergen.model.engines import LatentState
from weathergen.utils.utils import is_stream_reconstructed

_logger = logging.getLogger(__name__)


def _empty_step(n_samples: int, n_ens: int, n_channels: int):
    """
    Zero-sized target/prediction entries for a step that carries no data.
    """
    return (
        [np.zeros((n_ens, 0, n_channels), dtype=np.float32) for _ in range(n_samples)],
        [np.zeros((0, n_channels), dtype=np.float32) for _ in range(n_samples)],
        [np.zeros((0, 2), dtype=np.float32) for _ in range(n_samples)],
        [np.array([]).astype("datetime64[ns]") for _ in range(n_samples)],
    )


def _extract_one_tstep(
    forecast_offset: int,
    t_idx: int,
    chunk_idx: int,
    n_samples: int,
    sname: str,
    streams,
    model_output,
    batch,
    target_aux_out,
    dn_data,
    chunked_inference,
):
    """
    Extract data for one time step
    """

    fp32 = torch.float32

    n_channels = len(streams[sname].val_target_channels)
    preds = model_output.get_physical_prediction(chunk_idx, sname)
    n_ens = preds[0].shape[0] if preds is not None and len(preds) > 0 else 1

    # handle spoof data: do not write since it might corrupt validation (spoofing invisible
    # there), also handle non-output streams
    not_reconstructed = not is_stream_reconstructed(streams[sname])

    # empty, no predition or spoofed step
    if t_idx < forecast_offset or not_reconstructed or preds is None:
        preds_s, targets_s, t_coords_s, t_times_s = _empty_step(n_samples, n_ens, n_channels)

    else:
        targets = target_aux_out.physical[t_idx][sname]["target"]
        preds_s, targets_s, t_coords_s, t_times_s = [], [], [], []
        # extract prediction and targets for different samples in batch
        for i_batch, (pred, target) in enumerate(zip(preds, targets, strict=True)):
            # empty sample for spoofed data
            if chunked_inference:
                sample = batch.source_samples.samples[i_batch]
                is_spoof = sample.streams_data[sname].is_spoof(t_idx)
            else:
                is_spoof = target_aux_out.physical[t_idx][sname]["is_spoof"][i_batch]

            if is_spoof:
                preds_s += [np.zeros((0, 0, n_channels), dtype=np.float32)]
                targets_s += [np.zeros((0, n_channels), dtype=np.float32)]
                t_coords_s += [np.zeros((0, 2), dtype=np.float32)]
                t_times_s += [np.array([]).astype("datetime64[ns]")]
                continue

            source_sample = batch.source_samples.samples[i_batch].streams_data[sname]
            t_times = source_sample.target_times_raw[t_idx]
            t_coords = source_sample.target_coords_raw[t_idx]
            idxs_inv = source_sample.idxs_inv[t_idx]

            if len(target) == 0:
                target = torch.zeros((0, n_channels), dtype=torch.float32)

            # invert random reordering from healpix cell-based embedding
            if idxs_inv is not None and len(idxs_inv > 0):
                pred = pred[:, idxs_inv]
                target = target[idxs_inv] if len(target) > 0 else target
                t_coords = t_coords[idxs_inv]
                t_times = t_times[idxs_inv]

            # denormalize data if requested and map to storage format
            preds_s += [dn_data(sname, pred.to(fp32)).detach().cpu().numpy()]
            targets_s += [dn_data(sname, target.to(fp32)).detach().cpu().numpy()]

            # extract original target coords and times from target data
            t_coords_s += [t_coords.cpu().numpy()]
            t_times_s += [t_times.astype("datetime64[ns]")]

    return preds_s, targets_s, t_coords_s, t_times_s


WRITER_ZARR = "zarr"
WRITER_CF_LATENT = "cf_latent"
# name of the (currently single) HEALPix latent space of the model
LATENT_SPACE_NAME = "main"


@dataclasses.dataclass
class OutputStreamCollection:
    """
    A set of streams that is written to one output file with one writer.

    Attrs:
        streams: Names of the streams to write, `latent` for latent outputs.
        filename: Name of the output file, used as {name} in config.get_path_results.
        writer: Writer used for the collection (zarr or cf_latent).
        options: Additional writer-specific options (e.g. title or spatial_subset for cf_latent).
    """

    streams: list[str]
    filename: str = "validation"
    writer: str = WRITER_ZARR
    options: dict[str, typing.Any] = dataclasses.field(default_factory=dict)


def get_output_collections(
    val_cfg, stream_names: list[str] | None = None
) -> list[OutputStreamCollection]:
    """
    Parse the output stream collections from the output config.

    Without `output.output_stream_collections`, a single collection with the streams in
    `output.streams` (default: all streams) is written to the default output file, e.g.:

        output:
          output_stream_collections:
            - filename: "physical"
              streams: ["ERA5", "latent"]
            - filename: "latent_cf"
              streams: ["latent"]
              writer: "cf_latent"

    Args:
        stream_names: Names of all model streams, used for validation if provided.
    """
    output_cfg = val_cfg.get("output", None) or {}
    collections_cfg = output_cfg.get("output_stream_collections", None)

    if collections_cfg is None:
        streams = output_cfg.get("streams", None)
        streams = list(streams) if streams is not None else list(stream_names or [])
        return [OutputStreamCollection(streams)]

    if output_cfg.get("streams", None) is not None:
        msg = "Specify either output.streams or output.output_stream_collections, not both."
        raise ValueError(msg)

    collections = []
    for entry in collections_cfg:
        entry = (
            OmegaConf.to_container(entry, resolve=True)
            if OmegaConf.is_config(entry)
            else dict(entry)
        )
        if entry.get("filename") is None or entry.get("streams") is None:
            raise ValueError(f"Output stream collection requires filename and streams: {entry}")
        for key in ("frequency", "average"):
            if entry.pop(key, None):
                _logger.warning(f"Output collection option '{key}' is not supported yet: ignored.")
        collection = OutputStreamCollection(
            streams=list(entry.pop("streams")),
            filename=str(entry.pop("filename")),
            writer=entry.pop("writer", WRITER_ZARR),
            options=entry,
        )
        _validate_collection(collection, stream_names)
        collections.append(collection)

    return collections


def _validate_collection(collection: OutputStreamCollection, stream_names: list[str] | None):
    if collection.writer not in _WRITERS:
        msg = f"Unknown writer '{collection.writer}', supported are: {list(_WRITERS.keys())}"
        raise ValueError(msg)
    if collection.writer == WRITER_CF_LATENT and collection.streams != [LATENT_STREAM]:
        msg = f"Writer '{WRITER_CF_LATENT}' only supports streams: ['{LATENT_STREAM}']."
        raise ValueError(msg)
    if collection.writer != WRITER_CF_LATENT and {"chunks", "shards"} & set(collection.options):
        msg = f"chunks and shards are only supported by writer '{WRITER_CF_LATENT}'."
        raise ValueError(msg)
    if stream_names is not None:
        unknown = set(collection.streams) - set(stream_names) - {LATENT_STREAM}
        if unknown:
            raise ValueError(f"Unknown output streams {unknown} in collection {collection}")


@dataclasses.dataclass
class _PhysicalOutput:
    """Physical predictions and targets for all streams, see io.OutputBatchData."""

    preds: list
    targets: list
    coords: list
    times: list
    lens: list


@dataclasses.dataclass
class _OutputContext:
    """Data shared by the writers of the different output collections."""

    cf: typing.Any
    val_cfg: typing.Any
    mini_epoch: int
    batch: typing.Any
    sample_start: int
    forecast_offset: int
    timestep_idxs_chunk: list[int]
    source_intervals: list[TimeRange]
    physical: _PhysicalOutput | None
    # latent step -> per sample dict of latent arrays (see get_latent_output)
    latents: dict[int, list[dict[str, npt.NDArray]]]

    @property
    def stream_names(self) -> list[str]:
        return list(self.cf.streams.keys())

    @property
    def time_step(self) -> np.timedelta64:
        time_step = self.val_cfg.get("forecast", {}).get("time_step", None)
        return _to_timedelta64(time_step if time_step is not None else 0)


def _to_timedelta64(value) -> np.timedelta64:
    return pd.to_timedelta(value).to_timedelta64()


def write_output(
    cf,
    val_cfg,
    batch_size,
    mini_epoch,
    batch_idx,
    dn_data,
    batch,
    model_output,
    target_aux_out,
    chunked_inference,
    store_path: pathlib.Path | None = None,
):
    """
    Interface for writing model output

    Each output stream collection (see get_output_collections) is written to its own file with
    the writer specified for the collection. `store_path` overrides the output file when
    output.output_stream_collections is not used.
    """

    stream_names = list(cf.streams.keys())
    collections = get_output_collections(val_cfg, stream_names)
    write_physical = any(s != LATENT_STREAM for c in collections for s in c.streams)
    write_latents = any(LATENT_STREAM in c.streams for c in collections)

    # _get_output_length clamps to at least one output step, so this always holds
    assert len(batch.get_output_idxs()) > 0, "Batch carries no output steps."
    forecast_offset = batch.get_output_idxs()[0]

    # chunk's ModelOutput includes a leading padding range [0..forecast_offset) so
    # that slot indices equal global forecast step numbers. zarr writing must
    # only emit the steps that this chunk actually computed
    chunk_forecast_offset = model_output.forecast_offset
    timestep_idxs_chunk = [s for s in model_output.forecast_steps if s >= chunk_forecast_offset]

    physical = None
    if write_physical:
        physical = _collect_physical_output(
            cf,
            val_cfg,
            batch,
            model_output,
            target_aux_out,
            dn_data,
            chunked_inference,
            forecast_offset,
            timestep_idxs_chunk,
        )
    latents = get_latent_output(batch, model_output) if write_latents else {}

    twh = TimeWindowHandler(
        val_cfg.start_date,
        val_cfg.end_date,
        val_cfg.time_window_len,
        val_cfg.time_window_step,
    )
    sample_idxs = [
        list(sample.streams_data.values())[0].sample_idx
        for sample in batch.get_source_samples().get_samples()
    ]
    source_windows = (twh.window(idx) for idx in sample_idxs)
    source_intervals = [TimeRange(window.start, window.end) for window in source_windows]

    ctx = _OutputContext(
        cf=cf,
        val_cfg=val_cfg,
        mini_epoch=mini_epoch,
        batch=batch,
        # calculate global sample indices for this batch by offsetting by sample_start
        sample_start=batch_idx * batch_size,
        forecast_offset=forecast_offset,
        timestep_idxs_chunk=timestep_idxs_chunk,
        source_intervals=source_intervals,
        physical=physical,
        latents=latents,
    )

    if store_path is not None and val_cfg.get("output", {}).get("output_stream_collections"):
        raise ValueError("store_path cannot be used with output.output_stream_collections.")
    paths = [store_path or _get_output_path(cf, mini_epoch, c) for c in collections]
    if len(set(paths)) != len(paths):
        msg = f"Output stream collections need unique output files (see output_name): {paths}"
        raise ValueError(msg)

    for collection, path in zip(collections, paths, strict=True):
        _WRITERS[collection.writer](ctx, collection, path)


def _get_output_path(cf, mini_epoch: int, collection: OutputStreamCollection) -> pathlib.Path:
    path = config.get_path_results(cf, mini_epoch, name=collection.filename)
    if collection.writer == WRITER_CF_LATENT:
        path = path.with_suffix(f".{CFLatentWriter.store_type.value}")
    return path


def _collect_physical_output(
    cf,
    val_cfg,
    batch,
    model_output,
    target_aux_out,
    dn_data,
    chunked_inference,
    forecast_offset,
    timestep_idxs_chunk,
) -> _PhysicalOutput:
    """Collect physical predictions and targets of all streams for the steps of the chunk."""

    # TODO: how to handle multiple physical loss terms
    outputs_physical = [
        loss_name
        for i, (loss_name, loss_term) in enumerate(val_cfg.losses.items())
        if loss_term.type == "LossPhysical"
    ]
    assert len(outputs_physical) == 1
    target_aux_out = target_aux_out[outputs_physical[0]]

    # collect all target / prediction-related information
    out = _PhysicalOutput([], [], [], [], [])

    n_samples = len(batch.get_source_samples().get_samples())

    # process all time steps in current chunk
    for t_idx in timestep_idxs_chunk:
        out.preds += [[]]
        out.targets += [[]]
        out.coords += [[]]
        out.times += [[]]
        out.lens += [[]]

        for sname in cf.streams.keys():
            chunk_idx = model_output.chunk_idx(t_idx)
            assert model_output.forecast_steps[chunk_idx] == t_idx, (
                f"Prediction at index {chunk_idx} is valid for forecast step "
                f"{model_output.forecast_steps[chunk_idx]}, but the target is valid for {t_idx}."
            )

            preds_s, targets_s, t_coords_s, t_times_s = _extract_one_tstep(
                forecast_offset,
                t_idx,
                chunk_idx,
                n_samples,
                sname,
                cf.streams,
                model_output,
                batch,
                target_aux_out,
                dn_data,
                chunked_inference,
            )

            out.lens[-1] += [[]]
            out.lens[-1][-1] += [t.shape[1] for t in preds_s]

            out.preds[-1] += [np.concatenate(preds_s, axis=1)]
            out.targets[-1] += [np.concatenate(targets_s)]
            out.coords[-1] += [np.concatenate(t_coords_s)]
            out.times[-1] += [np.concatenate(t_times_s)]

    return out


def _write_zarr(ctx: _OutputContext, collection: OutputStreamCollection, path: pathlib.Path):
    """Write physical (and latent) outputs in the WeatherGenerator zarr output format."""

    cf, val_cfg = ctx.cf, ctx.val_cfg
    stream_names = ctx.stream_names
    output_streams = {
        name: stream_names.index(name) for name in collection.streams if name != LATENT_STREAM
    }
    _logger.debug(f"Using output streams: {output_streams} from streams: {stream_names}")

    has_physical = ctx.physical is not None and any(
        step[stream_idx].shape[1] > 0
        for step in ctx.physical.preds
        for stream_idx in output_streams.values()
    )
    has_latents = LATENT_STREAM in collection.streams and len(ctx.latents) > 0
    if not has_physical and not has_latents:
        _logger.warning("Writing no data since predictions are empty.")
        return

    with zarrio_writer(path, val_cfg.get("output", {})) as zio:
        if has_physical:
            for subset in _get_output_batch_data(ctx, output_streams).items():
                zio.write_zarr(subset)

        if has_latents:
            # latent tokens always cover all HEALPix cells (masked cells included)
            coords = _get_healpix_coords(int(cf.healpix_level))
            for latent_step, latents_in_step in ctx.latents.items():
                for i_sample, latents_in_sample in enumerate(latents_in_step):
                    source_interval = ctx.source_intervals[i_sample]
                    valid_interval = np.array(
                        [source_interval.start, source_interval.end], "datetime64[ns]"
                    )
                    zio.write_latent(
                        ctx.sample_start + i_sample,
                        latent_step,
                        {
                            **latents_in_sample,
                            "valid_interval": valid_interval + latent_step * ctx.time_step,
                        },
                        coords=coords,
                        source_interval=source_interval,
                        valid_time=source_interval.start + latent_step * ctx.time_step,
                        num_register_tokens=int(cf.get("num_register_tokens", 0)),
                        num_class_tokens=int(cf.get("num_class_tokens", 0)),
                    )


def _get_output_batch_data(ctx: _OutputContext, output_streams: dict[str, int]):
    """Prepare io.OutputBatchData for the physical streams in output_streams."""

    # collect source information
    sources = []
    for sample in ctx.batch.get_source_samples().get_samples():
        sources += [[]]
        for _, stream_data in sample.streams_data.items():
            rdata = stream_data.source_raw[0]
            # TODO: support multiple input steps
            if rdata is not None and any(stream_data.source_is_spoof):
                rdata.clear()
            sources[-1] += [stream_data.source_raw[0]]

    stream_infos = list(ctx.cf.streams.values())
    target_channels: list[list[str]] = [list(stream.val_target_channels) for stream in stream_infos]
    source_channels: list[list[str]] = [list(stream.val_source_channels) for stream in stream_infos]
    geoinfo_channels = [[] for _ in stream_infos]  # TODO obtain channels

    return io.OutputBatchData(
        sources,
        ctx.source_intervals,
        ctx.physical.targets,
        ctx.physical.preds,
        ctx.physical.coords,
        ctx.physical.times,
        ctx.physical.lens,
        output_streams,
        target_channels,
        source_channels,
        geoinfo_channels,
        # latents are written separately with ZarrIO.write_latent
        latents=None,
        sample_start=ctx.sample_start,
        forecast_offset=ctx.forecast_offset,
        forecast_steps_override=ctx.timestep_idxs_chunk,
    )


def _write_cf_latent(ctx: _OutputContext, collection: OutputStreamCollection, path: pathlib.Path):
    """Write latent outputs into a CF compliant, xarray readable zarr store."""

    if len(ctx.latents) == 0:
        _logger.warning("Writing no CF latent data since latent outputs are empty.")
        return

    cf, val_cfg = ctx.cf, ctx.val_cfg
    n_reg = int(cf.get("num_register_tokens", 0))
    n_cls = int(cf.get("num_class_tokens", 0))
    time_step = ctx.time_step
    # one lead time per forecast step plus lead time 0, reserved for the initial encoded state
    leadtimes = np.arange(len(ctx.batch.get_output_idxs()) + 1) * time_step
    spatial_subset = collection.options.get("spatial_subset", None)
    run_id = config.get_run_id_from_config(cf)

    attrs = {
        "source": f"WeatherGenerator, {run_id}",
        "wg_metadata": {
            "run_id": run_id,
            "mini_epoch": ctx.mini_epoch,
        },
    }
    if collection.options.get("title") is not None:
        attrs["title"] = collection.options["title"]
    if spatial_subset is not None:
        attrs["wg_spatial_subset"] = spatial_subset

    writer = CFLatentWriter(
        path,
        leadtimes,
        _to_timedelta64(val_cfg.time_window_len),
        attrs,
        chunks=collection.options.get("chunks", None),
        shards=collection.options.get("shards", None),
    )

    latent_steps = sorted(ctx.latents.keys())
    # latent tokens always cover all HEALPix cells (masked cells included)
    coords = _get_healpix_coords(int(cf.healpix_level))
    cells = np.arange(len(coords), dtype=np.int64)
    selection = _select_cells(coords, spatial_subset)
    for i_sample in range(len(ctx.batch.get_source_samples().get_samples())):
        # (leadtime, token, channel)
        tokens = np.stack([ctx.latents[step][i_sample]["tokens"] for step in latent_steps])

        # auxiliary tokens are packed in front of the cell tokens: register, then class tokens;
        # register tokens are not written
        aux_tokens = {}
        if tokens.shape[1] == len(cells) + n_reg + n_cls:
            if n_cls > 0:
                aux_tokens["class"] = tokens[None, :, n_reg : n_reg + n_cls]
            tokens = tokens[:, n_reg + n_cls :]
        elif tokens.shape[1] != len(cells):
            msg = f"Number of latent tokens {tokens.shape[1]} does not match {len(cells)} cells."
            raise ValueError(msg)

        space = LatentSpace(
            tokens[None, :, selection],
            cells[selection],
            lats=coords[selection, 0],
            lons=coords[selection, 1],
            healpix_level=int(cf.healpix_level),
            aux_tokens=aux_tokens,
        )

        init_time = np.array([ctx.source_intervals[i_sample].start])
        writer.write(init_time, latent_steps, {LATENT_SPACE_NAME: space})


def _select_cells(coords: npt.NDArray, spatial_subset: dict | None) -> npt.NDArray:
    """Boolean selection of the cells within the bounds of the spatial subset (if any)."""
    if spatial_subset is None:
        return np.ones(len(coords), dtype=bool)
    bounds = spatial_subset["bounds"]
    lats, lons = coords[:, 0], coords[:, 1]
    sel = (lats >= bounds["south"]) & (lats <= bounds["north"])
    west, east = bounds["west"], bounds["east"]
    # bounds crossing the date line, e.g. west=170, east=-170
    sel_lon = (lons >= west) & (lons <= east) if west <= east else (lons >= west) | (lons <= east)
    return sel & sel_lon


_WRITERS: dict[
    str, typing.Callable[[_OutputContext, OutputStreamCollection, pathlib.Path], None]
] = {
    WRITER_ZARR: _write_zarr,
    WRITER_CF_LATENT: _write_cf_latent,
}


@cache
def _get_healpix_coords(healpix_level: int) -> npt.NDArray:
    """Cache latitude/longitude coordinates for each HEALPix level, in the order of the tokens.

    The tokenizer computes HEALPix indices with phi = lon + 180 deg (see
    theta_phi_to_standard_coords), so token c lies at the centre of nested pixel c shifted by
    -180 deg in longitude.
    """
    ipix = np.arange(12 * 4**healpix_level)
    lon, lat = hp.healpix_to_lonlat(ipix, 2**healpix_level, order="nested")
    lon = lon.to_value("deg") - 180.0
    return np.stack([lat.to_value("deg"), lon], axis=1).astype(np.float32)


def get_latent_output(batch, model_output) -> dict[int, list[dict[str, npt.NDArray]]]:
    """
    Collect per-sample latent arrays of the forecast steps computed in this chunk.

    Keys are latent steps, i.e. the number of forecast engine calls; latent step 0 is reserved
    for the initial encoded state.
    """
    forecast_offset = batch.get_output_idxs()[0]
    n_samples = len(batch.get_source_samples().get_samples())
    latents_all = {}
    for fstep in model_output.forecast_steps:
        latent_pred = model_output.get_latent_prediction(model_output.chunk_idx(fstep))
        if "latent_state" not in latent_pred:
            continue
        arrays = {}
        for name, value in latent_pred.items():
            if name == "posteriors":
                continue
            if isinstance(value, LatentState):
                # register tokens are not written
                fields = {"tokens": value.z_pre_norm, "class_token": value.class_token}
            else:
                fields = {name: value}
            arrays.update(
                (key, tensor.detach().to(torch.float32).cpu().numpy())
                for key, tensor in fields.items()
                if tensor is not None
            )
        latents_all[fstep - forecast_offset + 1] = [
            {name: array[sample] for name, array in arrays.items()} for sample in range(n_samples)
        ]
    return latents_all
