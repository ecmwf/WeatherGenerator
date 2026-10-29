"""Latent output: ZarrIO.write_latent and the latent path of validation_io.write_output."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from astropy_healpix.healpy import ang2pix
from omegaconf import OmegaConf

import weathergen.common.io as io
import weathergen.utils.validation_io as validation_io
from weathergen.common.io import LATENT_STREAM, ItemKey, OutputDataset, OutputItem, TimeRange
from weathergen.datasets.tokenizer_utils import theta_phi_to_standard_coords
from weathergen.model.engines import LatentState
from weathergen.model.model import ModelOutput

HEALPIX_LEVEL = 1  # 48 cells
NUM_CELLS = 12 * 4**HEALPIX_LEVEL
NUM_REGISTERS = 2
DIM = 4
SIX_HOURS = np.timedelta64(6, "h")
START = np.datetime64("2023-06-01T00:00", "ns")


class AttrDict(dict):
    """Minimal stand-in for an OmegaConf mode config that can hold numpy times."""

    __getattr__ = dict.__getitem__


def _tokens(value: float, n_samples: int = 1) -> torch.Tensor:
    """Registers then spatial tokens, as the model's latent_state.z_pre_norm."""
    return torch.full((n_samples, NUM_REGISTERS + NUM_CELLS, DIM), value)


def _latent_state(value: float) -> LatentState:
    return LatentState(
        class_token=None, register_tokens=None, patch_tokens=None, z_pre_norm=_tokens(value)
    )


def _batch(output_idxs: list[int], sample_idx: int):
    sample = SimpleNamespace(
        streams_data={"ERA5": SimpleNamespace(sample_idx=sample_idx)}, meta_info={}
    )
    source = SimpleNamespace(get_samples=lambda: [sample])
    return SimpleNamespace(get_output_idxs=lambda: output_idxs, get_source_samples=lambda: source)


def _configs():
    cf = OmegaConf.create(
        {
            "streams": {"ERA5": {"val_target_channels": ["t"], "val_source_channels": ["t"]}},
            "healpix_level": HEALPIX_LEVEL,
            "num_register_tokens": NUM_REGISTERS,
            "num_class_tokens": 0,
        }
    )
    val_cfg = AttrDict(
        output=AttrDict(streams=[LATENT_STREAM]),
        losses=AttrDict(),
        skip_target_values=True,
        start_date=START,
        end_date=START + 40 * SIX_HOURS,
        time_window_len=SIX_HOURS,
        time_window_step=SIX_HOURS,
        forecast=AttrDict(time_step=SIX_HOURS),
    )
    return cf, val_cfg


@pytest.mark.parametrize("suffix", ["zarr", "zip"])
def test_write_output_latents_over_chunks(tmp_path, monkeypatch, suffix):
    """Encoded state and forecast states of a chunked rollout land at their global steps."""
    store = tmp_path / f"out.{suffix}"
    monkeypatch.setattr(validation_io.config, "get_path_results", lambda cf, mini_epoch: store)
    cf, val_cfg = _configs()
    sample_idx = 3  # source window [18Z, 00Z)

    # first chunk: slot 0 holds the encoded state, slot 1 forecast step 1
    first = ModelOutput([1], 1, None)
    first.add_latent_prediction(0, "latent_state", _latent_state(0.0))
    first.add_latent_prediction(1, "latent_state", _latent_state(1.0))
    # second chunk resumes at step 2 without a padding slot
    second = ModelOutput([2], 1, None)
    second.add_latent_prediction(0, "latent_state", _latent_state(2.0))

    for chunk in (first, second):
        validation_io.write_output(
            cf, val_cfg, 1, 0, 0, None, _batch([1, 2], sample_idx), chunk, {}
        )

    source_start = START + sample_idx * SIX_HOURS
    with io.zarrio_reader(store) as zio:
        assert zio.streams == [LATENT_STREAM]
        assert zio.forecast_offset == 0
        assert [int(step) for step in zio.forecast_steps] == [0, 1, 2]
        expected_coords = validation_io._get_healpix_coords(HEALPIX_LEVEL)
        for step in (0, 1, 2):
            item = zio.get_data(0, LATENT_STREAM, step)
            pred = item.prediction
            assert pred.channels == [f"latent_{i}" for i in range(DIM)]
            assert np.asarray(pred.data).shape == (NUM_CELLS, DIM, 1)
            np.testing.assert_array_equal(np.asarray(pred.data), float(step))
            np.testing.assert_array_equal(np.asarray(pred.coords), expected_coords)
            # step k is valid at the source window start + k time steps:
            # the encoded state at the window start, step 1 at the window end
            assert set(np.asarray(pred.times)) == {source_start + step * SIX_HOURS}
            assert pred.source_interval.start == source_start
            window_start = source_start + step * SIX_HOURS
            interval = zio.data_root[f"0/{LATENT_STREAM}/{step}/valid_interval"][:]
            np.testing.assert_array_equal(interval, [window_start, window_start + SIX_HOURS])
            registers = zio.data_root[f"0/{LATENT_STREAM}/{step}/register_tokens"][:]
            assert registers.shape == (NUM_REGISTERS, DIM)


def test_write_output_without_requested_latents_writes_nothing(tmp_path, monkeypatch):
    store = tmp_path / "out.zarr"
    monkeypatch.setattr(validation_io.config, "get_path_results", lambda cf, mini_epoch: store)
    cf, val_cfg = _configs()
    val_cfg["output"] = AttrDict(streams=[])
    chunk = ModelOutput([1], 1, None)
    chunk.add_latent_prediction(1, "latent_state", _latent_state(1.0))
    validation_io.write_output(cf, val_cfg, 1, 0, 0, None, _batch([1], 0), chunk, {})
    assert not store.exists()


@pytest.mark.parametrize("healpix_level", [HEALPIX_LEVEL, 5])
def test_latent_coords_are_in_their_token_cells(healpix_level):
    """The tokenizer puts the coords written for token c into cell c."""
    coords = validation_io._get_healpix_coords(healpix_level)
    thetas, phis = theta_phi_to_standard_coords(coords)
    cells = ang2pix(2**healpix_level, thetas, phis, nest=True)
    np.testing.assert_array_equal(cells, np.arange(12 * 4**healpix_level))


def test_write_latent_rejects_mismatched_coords(tmp_path):
    with io.zarrio_writer(tmp_path / "out.zarr") as zio:
        with pytest.raises(ValueError):
            zio.write_latent(
                0,
                0,
                {"tokens": np.zeros((NUM_CELLS + 1, DIM), dtype=np.float32)},
                coords=np.zeros((NUM_CELLS, 2), dtype=np.float32),
                source_interval=TimeRange(START, START + SIX_HOURS),
                valid_time=START,
            )


def test_physical_stream_sets_offset_of_mixed_store(tmp_path):
    """A latent state 0 must not make a forecast_offset 1 store look like offset 0."""
    interval = TimeRange(START, START + SIX_HOURS)
    store = tmp_path / "out.zarr"
    with io.zarrio_writer(store) as zio:
        for step in (0, 1):
            zio.write_latent(
                0,
                step,
                {"tokens": np.zeros((NUM_CELLS, DIM), dtype=np.float32)},
                coords=validation_io._get_healpix_coords(HEALPIX_LEVEL),
                source_interval=interval,
                valid_time=START + step * SIX_HOURS,
            )
        source_key = ItemKey(0, 0, "ERA5")
        target_key = ItemKey(0, 1, "ERA5")

        def dataset(name, key):
            return OutputDataset(
                name,
                key,
                interval,
                data=np.zeros((5, 1, 1), dtype=np.float32),
                times=np.full(5, START, dtype="datetime64[ns]"),
                coords=np.zeros((5, 2), dtype=np.float32),
                geoinfo=np.zeros((5, 0), dtype=np.float32),
                channels=["t"],
                geoinfo_channels=[],
            )

        zio.write_zarr(OutputItem(source_key, 1, source=dataset("source", source_key)))
        zio.write_zarr(
            OutputItem(
                target_key,
                1,
                target=dataset("target", target_key),
                prediction=dataset("prediction", target_key),
            )
        )
    with io.zarrio_reader(store) as zio:
        assert zio.example_key.stream == "ERA5"
        assert zio.forecast_offset == 1
        assert [int(step) for step in zio.forecast_steps] == [1]
