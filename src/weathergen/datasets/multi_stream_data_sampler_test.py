# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Tests for the stream channels and the skipping of empty batches in MultiStreamDataSampler."""

from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import OmegaConf

import weathergen.datasets.multi_stream_data_sampler as msds
from weathergen.train.utils import TEST
from weathergen.utils.utils import (
    is_stream_diagnostic,
    is_stream_forcing,
    is_stream_reconstructed,
)


@pytest.fixture
def sampler():
    """Sampler in the test stage, without the setup done in __init__."""
    sampler = msds.MultiStreamDataSampler.__new__(msds.MultiStreamDataSampler)
    sampler._stage = TEST
    sampler.time_window_handler = None
    return sampler


def _init_streams(sampler, monkeypatch, tmp_path, source, target, **stream_info):
    """Init the datasets of one stream whose reader selects the given channels."""
    reader = SimpleNamespace(
        source_channels=source, target_channels=target, target_channel_weights=None
    )
    monkeypatch.setattr(msds, "DataReaderAnemoi", lambda **_: reader)
    stream = {"type": "anemoi", "filenames": [str(tmp_path)], **stream_info}
    cf = OmegaConf.create({"streams": {"ERA5": stream}})
    sampler._init_stream_datasets(cf)
    return cf.streams.ERA5


def test_reloaded_stream_is_used_in_inference(sampler, monkeypatch, tmp_path):
    """A stream without train and val channels keeps its sources, targets and decoder."""
    stream = _init_streams(sampler, monkeypatch, tmp_path, ["t_850", "z_850"], ["t_850"])

    assert stream.val_source_channels == ["t_850", "z_850"]
    assert stream.val_target_channels == ["t_850"]
    assert is_stream_reconstructed(stream)
    assert not is_stream_forcing(stream, TEST)
    assert not is_stream_diagnostic(stream, TEST)


def test_reloaded_forcing_stream_stays_forcing(sampler, monkeypatch, tmp_path):
    """A stream whose reader selects no target channels has no decoder."""
    stream = _init_streams(sampler, monkeypatch, tmp_path, ["t_850"], [])

    assert is_stream_forcing(stream, TEST)
    assert not is_stream_reconstructed(stream)


def test_saved_val_channels_are_kept(sampler, monkeypatch, tmp_path):
    """Val channels saved with the trained model are not overwritten."""
    stream = _init_streams(
        sampler,
        monkeypatch,
        tmp_path,
        ["t_850", "z_850"],
        ["t_850", "z_850"],
        val_source_channels=["t_850"],
        val_target_channels=[],
    )

    assert stream.val_source_channels == ["t_850"]
    assert stream.val_target_channels == []


def _iterate(sampler, monkeypatch, valid_idxs, num_samples=5):
    """Iterate over one batch, where only the samples in valid_idxs have sources."""
    sampler.batch_size = 1
    sampler.len = 1
    sampler.mode_cfg = {"training_mode": ["masking"]}
    visited = []

    def get_batch(idx, _num_forecast_steps):
        visited.append(int(idx))
        return SimpleNamespace(sources_empty=lambda: idx not in valid_idxs, is_nan=lambda: False)

    monkeypatch.setattr(sampler, "worker_workset", lambda: (0, 1))
    monkeypatch.setattr(sampler, "reset", lambda: (np.arange(num_samples), np.zeros(1, dtype=int)))
    monkeypatch.setattr(sampler, "_get_batch", get_batch)
    return visited, iter(sampler)


def test_empty_batches_are_skipped(sampler, monkeypatch):
    """The last sample is still reached when all others are empty."""
    visited, batches = _iterate(sampler, monkeypatch, valid_idxs={4})

    assert len(list(batches)) == 1
    assert visited == [0, 1, 2, 3, 4]


def test_no_valid_batch_raises(sampler, monkeypatch):
    """Without any valid sample the iteration fails after one pass instead of looping forever."""
    visited, batches = _iterate(sampler, monkeypatch, valid_idxs=set())

    with pytest.raises(ValueError, match="No valid batch"):
        next(batches)
    assert visited == [0, 1, 2, 3, 4]
