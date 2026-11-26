# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""data_loading.exact_epochs: every pass over the data reads each time window exactly once,
across ranks, loader workers (persistent or not), mini-epochs and restarts. Runs on CPU with a
sampler whose data access is replaced by window ids."""

import copy
import types

import numpy as np
import pytest
import torch

from weathergen.datasets.multi_stream_data_sampler import MultiStreamDataSampler


class _Batch:
    def __init__(self, idx, valid):
        self.idx, self.valid = idx, valid

    def sources_empty(self):
        return not self.valid

    def is_nan(self):
        return False

    def targets_empty(self):
        return False


class _Sampler(MultiStreamDataSampler):
    """MultiStreamDataSampler without data: windows are 100 .. 100 + U - 1."""

    def __init__(self, rank, world_size, spme, num_windows, seed=7, batch_size=1, invalid=()):
        self.exact_epochs = True
        self.mini_epoch = 0
        self._passes_since_advance = 0
        self._pass_cache = {}
        self.rank, self.world_size, self.batch_size = rank, world_size, batch_size
        self.samples_per_mini_epoch = spme
        self.len = (spme // world_size) * batch_size
        self.data_loader_rng_seed = seed
        self.mode_cfg = {"training_mode": ["masking"]}
        self.forecast_policy = None
        self.tokenizer = types.SimpleNamespace(reset_rng=lambda rng: None)
        self.num_windows, self.invalid = num_windows, set(invalid)

    def _reset_rng(self):
        return np.random.default_rng(0)

    def _get_fsm(self, mini_epoch=None):
        return 0

    def _calc_baseperms(self, fsm):
        return np.arange(100, 100 + self.num_windows)

    def _get_batch(self, idx, num_forecast_steps):
        return _Batch(int(idx), int(idx) not in self.invalid)


def _iterate(sampler, worker_id, num_workers, monkeypatch):
    info = types.SimpleNamespace(id=worker_id, num_workers=num_workers)
    monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda: info)
    positions = sampler.exact_epoch_positions(
        sampler.mini_epoch + sampler._passes_since_advance, worker_id, num_workers
    )
    return dict(zip(positions, [b.idx for b in sampler._iter_exact_epochs()], strict=True))


def _run(monkeypatch, ranks, workers, spme, num_windows, epochs, persistent, start=0, seed=7):
    """{global position: window} read by all ranks/workers over mini-epochs [start, epochs)."""
    read = {}
    mains = [_Sampler(r, ranks, spme, num_windows, seed) for r in range(ranks)]
    for main in mains:
        main.mini_epoch = start  # as set by the trainer on resume
    # persistent workers: copies made once, at the first epoch
    copies = {(r, w): copy.deepcopy(mains[r]) for r in range(ranks) for w in range(workers)}
    for _ in range(start, epochs):
        for r in range(ranks):
            for w in range(workers):
                sampler = copies[(r, w)] if persistent else copy.deepcopy(mains[r])
                got = _iterate(sampler, w, workers, monkeypatch)
                assert not set(got) & set(read), "position read twice"
                read |= got
        for main in mains:
            main.advance()
    return read


@pytest.mark.parametrize("spme", [7, 10, 25])  # S < U, S = U, S > U (not dividing U)
@pytest.mark.parametrize("persistent", [False, True])
def test_every_pass_covers_all_windows(monkeypatch, spme, persistent):
    num_windows, ranks, workers, epochs = 10, 2, 3, 7
    read = _run(monkeypatch, ranks, workers, spme, num_windows, epochs, persistent)
    per_epoch = (spme // ranks) * ranks
    assert sorted(read) == list(range(epochs * per_epoch))  # contiguous, nothing skipped
    for k in range(len(read) // num_windows):
        windows = [read[g] for g in range(k * num_windows, (k + 1) * num_windows)]
        assert sorted(windows) == list(range(100, 100 + num_windows)), k
    # passes are shuffled differently
    assert [read[g] for g in range(10)] != [read[g] for g in range(10, 20)]


def test_persistent_equals_non_persistent_and_restart(monkeypatch):
    args = (2, 3, 7, 10, 6)
    ref = _run(monkeypatch, *args, persistent=False)
    assert _run(monkeypatch, *args, persistent=True) == ref
    # resume at mini-epoch 4 in a new process: same positions and windows
    resumed = _run(monkeypatch, *args, persistent=True, start=4)
    assert resumed == {g: w for g, w in ref.items() if g >= 4 * 6}
    # a different seed gives a different order
    assert _run(monkeypatch, *args, persistent=False, seed=8) != ref


def test_invalid_window_replaced_without_consuming_positions(monkeypatch):
    sampler = _Sampler(0, 1, 10, 10, invalid={103})
    got = _iterate(sampler, 0, 1, monkeypatch)
    assert sorted(got) == list(range(10))
    assert 103 not in got.values()
    assert len(got) == 10  # same number of batches on every rank


def test_default_mode_reset_unchanged():
    """reset() draws permutation and forecast steps from the per-worker rng as before."""
    s = object.__new__(MultiStreamDataSampler)
    s.exact_epochs = False
    s.mini_epoch, s._num_rng_resets, s.rank, s._stage = 0, 0, 0, "train"
    s.data_loader_rng_seed, s.world_size, s.batch_size, s.num_workers = 3, 1, 1, 2
    s.repeat_data, s.shuffle, s.samples_per_mini_epoch = False, True, 8
    s.index_range = types.SimpleNamespace(start=0, end=40)
    s.time_step = s.step_timedelta = s.len_timedelta = np.timedelta64(6, "h")
    s.output_offset, s.max_input_steps = 1, 1
    s.forecast_policy, s.list_num_forecast_steps = "random", np.array([1, 2], dtype=np.int32)
    s.tokenizer = types.SimpleNamespace(reset_rng=lambda rng: None)
    perms, fs = s.reset()

    # reference: the code before exact_epochs
    s._num_rng_resets = 0
    rng = s._reset_rng()
    ref_perms = rng.permutation(np.arange(1, 40 - 3))
    ref_fs = rng.integers(low=1, high=3, size=8, dtype=np.int64)
    np.testing.assert_array_equal(perms, ref_perms)
    np.testing.assert_array_equal(fs, ref_fs)
