# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import logging

import numpy as np
import torch

import weathergen.common.config as config
import weathergen.common.io as io
from weathergen.common.io import TimeRange, zarrio_writer
from weathergen.datasets.data_reader_base import TimeWindowHandler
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
):
    """
    Interface for writing model output
    """

    # TODO: how to handle multiple physical loss terms
    outputs_physical = [
        loss_name
        for i, (loss_name, loss_term) in enumerate(val_cfg.losses.items())
        if loss_term.type == "LossPhysical"
    ]
    assert len(outputs_physical) == 1
    target_aux_out = target_aux_out[outputs_physical[0]]

    # collect all target / prediction-related information
    preds_all, targets_all, targets_coords_all, targets_times_all = [], [], [], []
    targets_lens = []

    # _get_output_length clamps to at least one output step, so this always holds
    assert len(batch.get_output_idxs()) > 0, "Batch carries no output steps."
    forecast_offset = batch.get_output_idxs()[0]

    # chunk's ModelOutput includes a leading padding range [0..forecast_offset) so
    # that slot indices equal global forecast step numbers. zarr writing must
    # only emit the steps that this chunk actually computed
    chunk_forecast_offset = model_output.forecast_offset
    timestep_idxs_chunk = [s for s in model_output.forecast_steps if s >= chunk_forecast_offset]

    n_samples = len(batch.get_source_samples().get_samples())

    # process all time steps in current chunk
    for t_idx in timestep_idxs_chunk:
        preds_all += [[]]
        targets_all += [[]]
        targets_coords_all += [[]]
        targets_times_all += [[]]
        targets_lens += [[]]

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

            targets_lens[-1] += [[]]
            targets_lens[-1][-1] += [t.shape[1] for t in preds_s]

            preds_all[-1] += [np.concatenate(preds_s, axis=1)]
            targets_all[-1] += [np.concatenate(targets_s)]
            targets_coords_all[-1] += [np.concatenate(t_coords_s)]
            targets_times_all[-1] += [np.concatenate(t_times_s)]

    if len(preds_all) == 0 or np.array([p.shape[1] for pp in preds_all for p in pp]).sum() == 0:
        _logger.warning("Writing no data since predictions are empty.")
        return

    # collect source information
    sources = []
    for sample in batch.get_source_samples().get_samples():
        sources += [[]]
        for _, stream_data in sample.streams_data.items():
            rdata = stream_data.source_raw[0]
            # TODO: support multiple input steps
            if rdata is not None and any(stream_data.source_is_spoof):
                rdata.clear()
            sources[-1] += [stream_data.source_raw[0]]

    sample_idxs = [
        list(sample.streams_data.values())[0].sample_idx
        for sample in batch.get_source_samples().get_samples()
    ]

    # more prep work

    # output stream names to be written, use specified ones or all if nothing specified
    stream_names = list(cf.streams.keys())
    stream_infos = list(cf.streams.values())
    if val_cfg.get("output").get("streams") is not None:
        output_stream_names = val_cfg.output.streams
    else:
        output_stream_names = stream_names

    output_streams = {name: stream_names.index(name) for name in output_stream_names}
    _logger.debug(f"Using output streams: {output_streams} from streams: {stream_names}")

    target_channels: list[list[str]] = [list(stream.val_target_channels) for stream in stream_infos]
    source_channels: list[list[str]] = [list(stream.val_source_channels) for stream in stream_infos]

    geoinfo_channels = [[] for _ in stream_infos]  # TODO obtain channels

    # calculate global sample indices for this batch by offsetting by sample_start
    sample_start = batch_idx * batch_size

    # write output

    start_date = val_cfg.start_date
    end_date = val_cfg.end_date

    twh = TimeWindowHandler(
        start_date,
        end_date,
        val_cfg.time_window_len,
        val_cfg.time_window_step,
    )
    source_windows = (twh.window(idx) for idx in sample_idxs)
    source_intervals = [TimeRange(window.start, window.end) for window in source_windows]

    data = io.OutputBatchData(
        sources,
        source_intervals,
        targets_all,
        preds_all,
        targets_coords_all,
        targets_times_all,
        targets_lens,
        output_streams,
        target_channels,
        source_channels,
        geoinfo_channels,
        sample_start,
        forecast_offset,
        forecast_steps_override=timestep_idxs_chunk,
    )
    with zarrio_writer(config.get_path_results(cf, mini_epoch), val_cfg.get("output", {})) as zio:
        for subset in data.items():
            zio.write_zarr(subset)
