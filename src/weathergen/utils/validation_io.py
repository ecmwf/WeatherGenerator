# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import logging
from functools import cache

import astropy_healpix as hp
import numpy as np
import numpy.typing as npt
import torch

import weathergen.common.config as config
import weathergen.common.io as io
from weathergen.common.io import TimeRange, zarrio_writer
from weathergen.datasets.data_reader_base import TimeWindowHandler
from weathergen.model.engines import LatentState
from weathergen.utils.utils import is_stream_reconstructed

_logger = logging.getLogger(__name__)


def _empty_step(n_samples: int, n_ens: int, n_channels: int):
    """Zero-sized target/prediction entries for a step that carries no data."""
    return (
        [np.zeros((n_ens, 0, n_channels), dtype=np.float32) for _ in range(n_samples)],
        [np.zeros((0, n_channels), dtype=np.float32) for _ in range(n_samples)],
        [np.zeros((0, 2), dtype=np.float32) for _ in range(n_samples)],
        [np.array([]).astype("datetime64[ns]") for _ in range(n_samples)],
    )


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
):
    """
    Interface for writing model output
    """

    stream_names = list(cf.streams.keys())
    output_stream_names = val_cfg.output.get("streams")
    if output_stream_names is None:
        output_stream_names = stream_names
    output_streams = {
        name: stream_names.index(name) for name in output_stream_names if name != io.LATENT_STREAM
    }
    latents_requested = io.LATENT_STREAM in output_stream_names
    latents_all = get_latent_output(batch, model_output) if latents_requested else []
    # Requested latent outputs may still contain no data to write.
    has_latents = any(sample for step in latents_all for sample in step)

    if output_streams:
        # TODO: how to handle multiple physical loss terms
        outputs_physical = [
            loss_name
            for loss_name, loss_term in val_cfg.losses.items()
            if loss_term.type == "LossPhysical"
        ]
        assert len(outputs_physical) == 1
        target_aux_out = target_aux_out[outputs_physical[0]]

    # collect all target / prediction-related information
    fp32 = torch.float32
    preds_all, targets_all, targets_coords_all, targets_times_all = [], [], [], []

    # skip_target_values: targets have zero width (values were never read) and no
    # target datasets are written; the target arrays below only provide row counts
    write_targets = not val_cfg.get("skip_target_values", False)

    # _get_output_length clamps to at least one output step, so this always holds
    assert len(batch.get_output_idxs()) > 0, "Batch carries no output steps."
    forecast_offset = batch.get_output_idxs()[0]

    # The chunk's ModelOutput includes a leading padding range [0..forecast_offset) so
    # that slot indices equal global forecast step numbers.  When writing to zarr we must
    # only emit the steps that this chunk actually computed, i.e. steps >= the chunk's own
    # forecast_offset (stored on the ModelOutput), not the batch's global offset.
    chunk_forecast_offset = model_output.forecast_offset
    timestep_idxs = [s for s in model_output.forecast_steps if s >= chunk_forecast_offset]

    source_samples = batch.get_source_samples().get_samples()
    n_samples = len(source_samples)

    # Diffusion inference inflates the model output's fstep dimension to one entry per
    # ODE denoising step (the trajectory). The batch only has the original physical
    # forecast indices, so synthesize a contiguous run of indices starting at the
    # original first index to cover every entry in model_output / target_aux_out.
    n_pred_steps = len(model_output.physical)
    if cf.get("fe_diffusion_model", False) and n_pred_steps > len(timestep_idxs):
        timestep_idxs = list(range(forecast_offset, forecast_offset + n_pred_steps))

    targets_lens = []

    # Collect physical data only when physical streams were requested.
    physical_steps = timestep_idxs if output_streams else []
    for t_idx in physical_steps:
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

            n_channels = len(cf.streams[sname].val_target_channels)

            # handle spoof data: do not write since it might corrupt validation (spoofing invisible
            # there)

            # Streams that are not physically reconstructed (forcing, or reconstruct: false
            # JEPA-only targets) have no physical decoder, so there are no predictions to
            # write. They may still carry non-empty targets (used by the teacher), so emit
            # empty per-stream slots to keep the per-stream array alignment used downstream.
            not_reconstructed = not is_stream_reconstructed(cf.streams[sname])

            # leading empty steps of the first chunk carry a source but no target/prediction
            if t_idx < forecast_offset:
                preds_s, targets_s, t_coords_s, t_times_s = _empty_step(n_samples, 1, n_channels)

            elif not_reconstructed or target_aux_out.physical[t_idx][sname]["is_spoof"][0]:
                preds = model_output.get_physical_prediction(chunk_idx, sname)
                n_ens = preds[0].shape[0] if preds is not None and len(preds) > 0 else 1
                preds_s, targets_s, t_coords_s, t_times_s = _empty_step(
                    n_samples, n_ens, n_channels
                )

            else:
                preds = model_output.get_physical_prediction(chunk_idx, sname)
                targets = target_aux_out.physical[t_idx][sname]["target"]

                preds_s, targets_s, t_coords_s, t_times_s = [], [], [], []

                # handle forcing streams or if sample is empty
                if preds is None:
                    # preds are empty so create empty preds with ensemble dimension
                    # (explicit width: targets have zero width under skip_target_values)
                    assert targets[0].shape[0] == 0, "Empty preds but non-empty targets."
                    preds = [target.new_zeros((1, 0, n_channels)) for target in targets]

                for i_batch, (pred, target) in enumerate(zip(preds, targets, strict=True)):
                    target_data = target_aux_out.physical[t_idx][sname]
                    t_coords = target_data["target_coords"][i_batch]
                    t_times = target_data["target_times"][i_batch]

                    idxs_inv = target_aux_out.physical[t_idx][sname]["idxs_inv"][i_batch]
                    if idxs_inv is not None:
                        pred = pred[:, idxs_inv]
                        target = target[idxs_inv]
                        t_coords = t_coords[idxs_inv]
                        t_times = t_times[idxs_inv]

                    # denormalize data if requested and map to storage format
                    preds_s += [dn_data(sname, pred.to(fp32)).detach().cpu().numpy()]
                    if write_targets:
                        targets_s += [dn_data(sname, target.to(fp32)).detach().cpu().numpy()]
                    else:
                        # zero-width targets cannot be denormalized (channel-count
                        # mismatch); only their row counts are used, for targets_lens
                        targets_s += [target.detach().cpu().numpy()]

                    # extract original target coords and times from target data
                    t_coords_s += [t_coords.cpu().numpy()]
                    t_times_s += [t_times.astype("datetime64[ns]")]

            targets_lens[-1] += [[]]
            targets_lens[-1][-1] += [t.shape[0] for t in targets_s]

            preds_all[-1] += [np.concatenate(preds_s, axis=1)]
            targets_all[-1] += [np.concatenate(targets_s)]
            targets_coords_all[-1] += [np.concatenate(t_coords_s)]
            targets_times_all[-1] += [np.concatenate(t_times_s)]

    has_physical = any(
        step[stream_idx].shape[1] > 0
        for step in preds_all
        for stream_idx in output_streams.values()
    )
    if not has_physical and not has_latents:
        _logger.warning("Writing no data because no physical or latent output data is available.")
        return

    # calculate global sample indices for this batch by offsetting by sample_start
    sample_start = batch_idx * batch_size

    twh = TimeWindowHandler(
        val_cfg.start_date,
        val_cfg.end_date,
        val_cfg.time_window_len,
        val_cfg.time_window_step,
    )
    source_windows = (
        twh.window(next(iter(sample.streams_data.values())).sample_idx) for sample in source_samples
    )
    source_intervals = [TimeRange(window.start, window.end) for window in source_windows]

    if has_physical:
        # TODO: support multiple input steps
        sources = [
            [stream_data.source_raw[0] for stream_data in sample.streams_data.values()]
            for sample in source_samples
        ]
        stream_infos = list(cf.streams.values())
        target_channels = [list(stream.val_target_channels) for stream in stream_infos]
        source_channels = [list(stream.val_source_channels) for stream in stream_infos]
        geoinfo_channels = [[] for _ in stream_infos]  # TODO obtain channels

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
            sample_start=sample_start,
            forecast_offset=forecast_offset,
            forecast_steps=timestep_idxs,
            write_targets=write_targets,
        )
    with zarrio_writer(config.get_path_results(cf, mini_epoch)) as zio:
        if has_physical:
            for subset in data.items():
                zio.write_zarr(subset)
        if has_latents:
            time_step = val_cfg.get("forecast", {}).get("time_step", np.timedelta64(0, "h"))
            for latent_step, latents_in_step in enumerate(
                latents_all, model_output.forecast_steps[0]
            ):
                for sample_idx, latents_in_sample in enumerate(latents_in_step):
                    if latents_in_sample:
                        source_interval = source_intervals[sample_idx]
                        latents_in_sample["valid_interval"] = (
                            np.array([source_interval.start, source_interval.end], "datetime64[ns]")
                            + latent_step * time_step
                        )
                        zio.write_latent(
                            sample_start + sample_idx,
                            latent_step,
                            latents_in_sample,
                            coords=_get_latent_coords(cf, source_samples[sample_idx]),
                            source_interval=source_interval,
                            valid_time=source_interval.start + latent_step * time_step,
                            num_register_tokens=int(cf.get("num_register_tokens", 0)),
                            num_class_tokens=int(cf.get("num_class_tokens", 0)),
                        )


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


def _get_latent_coords(cf, sample) -> npt.NDArray | None:
    """Collect HEALPix coordinates and apply the source sample's spatial mask."""
    if "healpix_level" not in cf:
        return None
    coords = _get_healpix_coords(int(cf.healpix_level))
    for meta in sample.meta_info.values():
        if hasattr(meta, "mask") and meta.mask is not None:
            mask = meta.mask.detach().cpu().numpy().astype(bool)
            if mask.shape[0] == coords.shape[0]:
                coords = coords[mask]
            break
    return coords


def get_latent_output(batch, model_output):
    """Collect per-sample latent arrays, including an encoded state at step 0."""
    n_samples = len(batch.get_source_samples().get_samples())
    latents_all = []
    for latent_pred in model_output.latent:
        arrays = {}
        for name, value in latent_pred.items():
            if name == "posteriors":
                continue
            if isinstance(value, LatentState):
                fields = {
                    "tokens": value.z_pre_norm,
                    "register_tokens": value.register_tokens,
                    "class_token": value.class_token,
                }
            else:
                fields = {name: value}
            arrays.update(
                (key, tensor.detach().to(torch.float32).cpu().numpy())
                for key, tensor in fields.items()
                if tensor is not None
            )
        latents_all.append(
            [{name: array[sample] for name, array in arrays.items()} for sample in range(n_samples)]
        )
    return latents_all
