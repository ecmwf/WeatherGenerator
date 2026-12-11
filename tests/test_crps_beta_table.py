# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Unit tests for the kernel CRPS spread scale beta per channel and output step."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from weathergen.train.loss_modules.crps_beta import CrpsBetaTable, get_crps_beta
from weathergen.train.loss_modules.loss_functions import kernel_crps
from weathergen.train.loss_modules.loss_module_physical import LossPhysical
from weathergen.train.utils import TRAIN, VAL

REPO = Path(__file__).parent.parent
STREAM = "ERA5"
CHANNELS = ["z_500", "t_850", "q_700"]
# beta per channel for steps 1-3
BETA = {"z_500": [1.0, 1.05, 1.1], "t_850": [1.02, 1.04, 1.06], "q_700": [1.0, 1.0, 1.2]}
ENS = 4


def _beta(step):
    return torch.tensor([BETA[ch][step - 1] for ch in CHANNELS])


def _crps_reference(target, preds, beta):
    """E|X-y| - beta/2 E|X-X'| per channel with the fair (M(M-1)) estimate of E|X-X'|."""
    m = preds.shape[0]
    mae = (preds - target[None]).abs().mean(0).mean(0)
    pairs = (preds[:, None] - preds[None, :]).abs().sum((0, 1)) / (m * (m - 1))
    return mae - 0.5 * beta * pairs.mean(0)


# --- the table


def test_values():
    tab = CrpsBetaTable({STREAM: BETA}, first_step=1)
    torch.testing.assert_close(tab.values(STREAM, CHANNELS, 3, "cpu"), _beta(3))
    # channels in the order requested, extra table channels ignored
    torch.testing.assert_close(
        tab.values(STREAM, ["q_700", "z_500"], 2, "cpu"), torch.tensor([1.0, 1.05])
    )
    # first_step shifts the table
    tab2 = CrpsBetaTable({STREAM: BETA}, first_step=2)
    torch.testing.assert_close(tab2.values(STREAM, CHANNELS, 2, "cpu"), _beta(1))


def test_scale():
    tab = CrpsBetaTable({STREAM: BETA}, default=1.0, scale=0.95)
    torch.testing.assert_close(tab.values(STREAM, CHANNELS, 3, "cpu"), 0.95 * _beta(3))
    torch.testing.assert_close(tab.values("other", ["a"], 1, "cpu"), torch.tensor([0.95]))
    cfg = OmegaConf.create({"crps_beta": {"scale": 0.95, "beta": {STREAM: BETA}}})
    torch.testing.assert_close(
        get_crps_beta(cfg).values(STREAM, CHANNELS, 2, "cpu"), 0.95 * _beta(2)
    )
    # the scaled values are checked: 1.2 * 1.2 >= sqrt 2
    with pytest.raises(AssertionError):
        CrpsBetaTable({STREAM: BETA}, scale=1.2)
    with pytest.raises(AssertionError):
        CrpsBetaTable({STREAM: BETA}, scale=0.0)


def test_scale_then_clip():
    raw = {STREAM: {"z_500": [0.85, 0.95, 1.05, 1.15, 1.3]}}
    tab = CrpsBetaTable(raw, scale=0.98, clip=(0.9, 1.1))
    expected = torch.tensor([0.9, 0.95 * 0.98, 1.05 * 0.98, 1.1, 1.1])
    for step in range(1, 6):
        torch.testing.assert_close(
            tab.values(STREAM, ["z_500"], step, "cpu"), expected[step - 1 : step]
        )
    # a raw value >= sqrt 2 is fine when the clip brings it back
    CrpsBetaTable({STREAM: {"z_500": [1.6]}}, clip=(0.9, 1.1))
    # the clip applies to default too
    tab = CrpsBetaTable(raw, default=1.3, clip=(0.9, 1.1))
    torch.testing.assert_close(tab.values("other", ["a"], 1, "cpu"), torch.tensor([1.1]))
    cfg = OmegaConf.create({"crps_beta": {"scale": 0.98, "clip": [0.9, 1.1], "beta": raw}})
    torch.testing.assert_close(get_crps_beta(cfg).values(STREAM, ["z_500"], 5, "cpu"), expected[4:])


@pytest.mark.parametrize("clip", [(1.1, 0.9), (0.0, 1.1), (0.9, 1.5)])
def test_invalid_clip(clip):
    with pytest.raises(AssertionError):
        CrpsBetaTable({STREAM: BETA}, clip=clip)


def test_loss_with_scaled_beta_table():
    preds, targets, metadata = _loss_inputs()
    cb = {"scale": 0.95, "beta": {STREAM: BETA}}
    out = _loss_module(TRAIN, crps_beta=cb).compute_loss(preds, targets, metadata)
    torch.testing.assert_close(out.loss, _expected_loss(preds, targets, lambda s: 0.95 * _beta(s)))


def test_stream_without_entry_uses_default():
    tab = CrpsBetaTable({STREAM: BETA}, default=1.03)
    torch.testing.assert_close(tab.values("other", ["a", "b"], 7, "cpu"), torch.full((2,), 1.03))


@pytest.mark.parametrize(
    "beta, first_step, default",
    [
        ({}, 1, 1.0),
        ({STREAM: {}}, 1, 1.0),
        ({STREAM: {"z_500": []}}, 1, 1.0),
        ({STREAM: {"z_500": [1.0, 0.0]}}, 1, 1.0),
        ({STREAM: {"z_500": [1.0, 1.5]}}, 1, 1.0),  # >= sqrt 2: unbounded below
        ({STREAM: {"z_500": [1.0, float("nan")]}}, 1, 1.0),
        ({STREAM: {"z_500": [1.0]}}, -1, 1.0),
        ({STREAM: {"z_500": [1.0]}}, 1, 1.5),
    ],
)
def test_invalid_table(beta, first_step, default):
    with pytest.raises(AssertionError):
        CrpsBetaTable(beta, first_step=first_step, default=default)


@pytest.mark.parametrize(
    "channels, step",
    [
        ([*CHANNELS, "2t"], 1),  # channel not in the table
        (CHANNELS, 0),  # before the first step
        (CHANNELS, 4),  # after the last step
    ],
)
def test_missing_entries(channels, step):
    tab = CrpsBetaTable({STREAM: BETA})
    with pytest.raises(AssertionError):
        tab.values(STREAM, channels, step, "cpu")


def test_unequal_lengths():
    tab = CrpsBetaTable({STREAM: {"z_500": [1.0, 1.1], "t_850": [1.0]}})
    with pytest.raises(AssertionError):
        tab.values(STREAM, ["z_500", "t_850"], 1, "cpu")


def test_get_crps_beta_from_config():
    assert get_crps_beta(OmegaConf.create({})) is None
    assert get_crps_beta(None) is None
    tab = get_crps_beta(OmegaConf.create({"crps_beta": {"beta": {STREAM: BETA}}}))
    torch.testing.assert_close(tab.values(STREAM, CHANNELS, 2, "cpu"), _beta(2))


# --- kernel_crps with beta


def _ens(seed=0, num_points=40):
    rng = np.random.default_rng(seed)
    target = torch.tensor(rng.normal(size=(num_points, 3)), dtype=torch.float32)
    preds = torch.tensor(rng.normal(size=(ENS, num_points, 3)), dtype=torch.float32)
    return target, preds


def test_kernel_crps_beta_one_unchanged():
    target, preds = _ens()
    loss, chs = kernel_crps(target, preds, None, None)
    loss1, chs1 = kernel_crps(target, preds, None, None, beta=torch.ones(3))
    torch.testing.assert_close(chs1, chs)
    torch.testing.assert_close(loss1, loss)
    torch.testing.assert_close(chs, _crps_reference(target, preds, torch.ones(3)))


def test_kernel_crps_beta_per_channel():
    target, preds = _ens()
    beta = torch.tensor([1.0, 1.1, 1.2])
    _, chs = kernel_crps(target, preds, None, None, beta=beta)
    torch.testing.assert_close(chs, _crps_reference(target, preds, beta))
    # each channel as with the scalar beta of that channel
    for c in range(3):
        _, chs_c = kernel_crps(target, preds, None, None, beta=float(beta[c]))
        torch.testing.assert_close(chs[c], chs_c[c])


# --- the physical loss with the beta table


def _loss_inputs(num_steps=3, num_points=50, seed=0):
    """Ensemble predictions and targets of one sample with one source-target correspondence."""
    rng = np.random.default_rng(seed)
    preds = SimpleNamespace(physical=[{}])
    targets = SimpleNamespace(physical=[{}], output_idxs=list(range(1, num_steps + 1)))
    meta = {STREAM: SimpleNamespace(global_params={"idx": 0})}
    for _ in range(1, num_steps + 1):
        target = torch.tensor(rng.normal(size=(num_points, len(CHANNELS))), dtype=torch.float32)
        pred = target + torch.tensor(
            rng.normal(size=(ENS, num_points, len(CHANNELS))), dtype=torch.float32
        )
        preds.physical.append({STREAM: [pred]})
        targets.physical.append(
            {
                STREAM: {
                    "target": [target],
                    "target_coords": [torch.zeros(num_points, 2)],
                    "target_times": [np.zeros(num_points, dtype="datetime64[ns]")],
                    "target_metda_data": [meta],
                    "is_spoof": [False],
                }
            }
        )
    output_info = [SimpleNamespace(global_params={"correspondence": 0, "loss": ["kernel_crps"]})]
    return preds, targets, (None, output_info, None, None)


def _loss_module(stage, crps_beta=None, kcrps_params=None):
    cf = OmegaConf.create(
        {
            "streams": {
                STREAM: {
                    "train_target_channels": CHANNELS,
                    "val_target_channels": CHANNELS,
                    "loss_weight": 1.0,
                }
            }
        }
    )
    forecast = {} if crps_beta is None else {"crps_beta": crps_beta}
    mode_cfg = OmegaConf.create({"forecast": forecast})
    params = OmegaConf.create(kcrps_params or {"weight": 1.0})
    return LossPhysical(cf, mode_cfg, stage, "cpu", kernel_crps=params)


def _expected_loss(preds, targets, beta_fn):
    losses = []
    for step in targets.output_idxs:
        pred = preds.physical[step][STREAM][0]
        target = targets.physical[step][STREAM]["target"][0]
        losses.append(_crps_reference(target, pred, beta_fn(step)).mean())
    return torch.stack(losses).mean()


def test_loss_with_beta_table():
    preds, targets, metadata = _loss_inputs()
    out = _loss_module(TRAIN, crps_beta={"beta": {STREAM: BETA}}).compute_loss(
        preds, targets, metadata
    )
    torch.testing.assert_close(out.loss, _expected_loss(preds, targets, _beta))
    # the logged per-channel values are those of the training objective
    torch.testing.assert_close(
        out.losses_all[STREAM]["kernel_crps"]["t_850"]["2"],
        _crps_reference(
            targets.physical[2][STREAM]["target"][0], preds.physical[2][STREAM][0], _beta(2)
        )[1],
    )


def test_loss_with_scalar_beta():
    preds, targets, metadata = _loss_inputs()
    params = {"weight": 1.0, "loss_extra_args": {"beta": 1.1}}
    out = _loss_module(TRAIN, kcrps_params=params).compute_loss(preds, targets, metadata)
    expected = _expected_loss(preds, targets, lambda s: torch.full((3,), 1.1))
    torch.testing.assert_close(out.loss, expected)


def test_validation_is_proper_crps():
    preds, targets, metadata = _loss_inputs()
    params = {"weight": 1.0, "loss_extra_args": {"beta": 1.1}}
    out = _loss_module(VAL, crps_beta={"beta": {STREAM: BETA}}).compute_loss(
        preds, targets, metadata
    )
    out_s = _loss_module(VAL, kcrps_params=params).compute_loss(preds, targets, metadata)
    expected = _expected_loss(preds, targets, lambda s: torch.ones(3))
    torch.testing.assert_close(out.loss, expected)
    torch.testing.assert_close(out_s.loss, expected)


def test_beta_set_twice_is_an_error():
    params = {"weight": 1.0, "loss_extra_args": {"beta": 1.1}}
    with pytest.raises(AssertionError):
        _loss_module(TRAIN, crps_beta={"beta": {STREAM: BETA}}, kcrps_params=params)


def test_beta_table_gradient():
    """The spread term's gradient scales with beta; the error term's does not."""
    preds, targets, metadata = _loss_inputs(num_steps=1)
    pred = preds.physical[1][STREAM][0].requires_grad_(True)
    target = targets.physical[1][STREAM]["target"][0]
    beta = {STREAM: {ch: [b] for ch, b in zip(CHANNELS, [1.0, 1.1, 1.2], strict=True)}}
    out = _loss_module(TRAIN, crps_beta={"beta": beta}).compute_loss(preds, targets, metadata)
    (g,) = torch.autograd.grad(out.loss, pred)
    p = pred.detach().clone().requires_grad_(True)
    ref = _crps_reference(target, p, torch.tensor([1.0, 1.1, 1.2])).mean()
    (g_ref,) = torch.autograd.grad(ref, p)
    torch.testing.assert_close(g, g_ref)


def test_committed_table_covers_era5_targets():
    """The cq62 table covers the ERA5 targets of crps8long at steps 1-40, within the clip."""
    cfg = OmegaConf.load(REPO / "config" / "config_crps_beta_cq62.yml")
    tab = get_crps_beta(cfg.training_config.forecast)
    streams_dir = "gjl6a0kb_reproduction_n320_new_channels_forecast_iasi_channels_mnt_cw"
    era5 = OmegaConf.load(REPO / "config" / "streams" / streams_dir / "era5.yml").ERA5
    channels = list(era5.target)
    for step in range(1, 41):
        b = tab.values(STREAM, channels, step, "cpu")
        assert b.shape == (len(channels),) and ((b >= 0.9) & (b <= 1.1)).all()
    with pytest.raises(AssertionError):
        tab.values(STREAM, channels, 41, "cpu")
