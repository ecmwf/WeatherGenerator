# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Unit tests for the diffusion ensemble-inference features (CPU only)."""

import math
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from weathergen.model.diffusion import (
    ConditioningNoise,
    DiffusionForecastEngineBase,
    ParticleGuidance,
    stage_forecast_offset,
)
from weathergen.model.model import Model, decode_target_tokens_in_cell_groups

SIGMA = torch.tensor([2.0])
SIGMA_MAX = 4.0
# annealing input of ParticleGuidance: sigma / sigma_max (EDM / flow-matching ve)
ANNEAL = float(SIGMA.item()) / SIGMA_MAX


def _pg(**kwargs) -> ParticleGuidance:
    n_special = kwargs.pop("n_special", 0)
    fstep_offset = kwargs.pop("fstep_offset", 0)
    return ParticleGuidance({"enabled": True, **kwargs}, fstep_offset, n_special)


# --- particle guidance ---


def test_pg_no_correction_for_single_member():
    torch.manual_seed(0)
    x, den, drift = (torch.randn(1, 8, 4) for _ in range(3))
    out, alpha, _ = _pg().correct_drift(drift, x, den, ANNEAL, fstep=0)
    assert out is drift and alpha == 0.0


def test_pg_zero_force_on_non_spatial_tokens():
    torch.manual_seed(0)
    x, den = torch.randn(3, 10, 4), torch.randn(3, 10, 4)
    force, _, _ = _pg(n_special=2).repulsion(x, den, ANNEAL, fstep=0)
    assert torch.all(force[:, :2] == 0)
    assert torch.all(force[:, 2:].abs().sum(dim=-1) > 0)


def test_pg_cell_chunking_is_exact():
    torch.manual_seed(0)
    x, den = torch.randn(4, 13, 6), torch.randn(4, 13, 6)
    f_all, a_all, s_all = _pg(cell_chunk=0).repulsion(x, den, ANNEAL, fstep=0)
    f_one, a_one, s_one = _pg(cell_chunk=1).repulsion(x, den, ANNEAL, fstep=0)
    torch.testing.assert_close(f_all, f_one)
    assert a_all == a_one and s_one == pytest.approx(s_all)


def test_pg_pushes_members_apart_with_drift_relative_magnitude():
    torch.manual_seed(0)
    x = torch.randn(3, 5, 4)
    drift = torch.randn(3, 5, 4)
    out, alpha, _ = _pg(strength=0.2, kernel_space="xt").correct_drift(drift, x, x, 1.0, fstep=0)
    assert alpha == pytest.approx(0.2)
    assert (out - drift).norm() == pytest.approx(0.2 * drift.norm().item(), rel=1e-5)
    # the correction is -scale * force, i.e. the step moves members away from each other
    x_next = x - 0.1 * (out - drift)
    assert torch.cdist(x_next[:, 0], x_next[:, 0]).sum() > torch.cdist(x[:, 0], x[:, 0]).sum()


@pytest.mark.parametrize("step_sign", [-1.0, 1.0])
def test_pg_step_moves_members_apart_for_both_integration_directions(step_sign):
    # EDM / ve integrate sigma downwards (dt < 0), condot integrates t upwards (dt > 0)
    torch.manual_seed(0)
    x = torch.randn(3, 5, 4)
    drift = torch.zeros(3, 5, 4) + 1e-3 * torch.randn(3, 5, 4)
    out, _, _ = _pg(strength=0.5, kernel_space="xt").correct_drift(
        drift, x, x, 1.0, fstep=0, step_sign=step_sign
    )
    dt = 0.1 * step_sign
    spread = lambda y: torch.cdist(y.transpose(0, 1), y.transpose(0, 1)).sum()  # noqa: E731
    assert spread(x + dt * out) > spread(x + dt * drift)


def test_pg_fstep_fade():
    pg = _pg(fstep_decay=3.0, fstep_offset=1)
    assert pg.fstep_fade(0) == 1.0  # clamped below the offset
    assert pg.fstep_fade(1) == 1.0
    for k in (1, 2, 5):
        assert pg.fstep_fade(1 + k) == pytest.approx(math.exp(-k / 3.0))
    assert _pg(fstep_decay=0.0).fstep_fade(10) == 1.0
    x, den = torch.randn(2, 4, 3), torch.randn(2, 4, 3)
    _, alpha, _ = pg.repulsion(x, den, 1.0, fstep=3)
    assert alpha == pytest.approx(0.1 * math.exp(-2 / 3.0))


@pytest.mark.parametrize("bad", [{"kernel_space": "z"}, {"cell_chunk": -1}])
def test_pg_validation(bad):
    with pytest.raises(AssertionError):
        _pg(**bad)


def test_stage_forecast_offset():
    cf = OmegaConf.create(
        {
            "stage": "inference",
            "training_config": {"forecast": {"offset": 0}},
            "validation_config": {},
            "test_config": {"forecast": {"offset": 1}},
        }
    )
    assert stage_forecast_offset(cf) == 1
    cf.stage = "train"
    assert stage_forecast_offset(cf) == 0
    cf.test_config = None
    cf.stage = "inference"
    assert stage_forecast_offset(cf) == 0


# --- conditioning noise ---


def _cond(n_members=1, n_aux=2, n_cells=64, dim=32):
    torch.manual_seed(1)
    c = torch.randn(1, n_aux + n_cells, dim) * torch.linspace(0.1, 10.0, n_aux + n_cells)[:, None]
    return c.expand(n_members, -1, -1)


def test_conditioning_noise_disabled_is_noop_and_keeps_rng():
    c = _cond(3)
    cn = ConditioningNoise({}, num_non_spatial_tokens=2)
    rng = torch.get_rng_state()
    assert cn.perturb(c, fstep=0) is c
    assert torch.equal(torch.get_rng_state(), rng)


def test_conditioning_noise_faded_out_and_cads_gamma_one_are_noops():
    c = _cond(2)
    cn = ConditioningNoise({"std": 0.1, "schedule": "cads"}, num_non_spatial_tokens=2)
    rng = torch.get_rng_state()
    assert cn.perturb(c, fstep=0, gamma=1.0) is c
    assert torch.equal(torch.get_rng_state(), rng)


def test_conditioning_noise_per_member_token_scope():
    std = 0.05
    c = _cond(4, n_cells=4096, dim=256)
    cn = ConditioningNoise({"std": std}, num_non_spatial_tokens=2)
    out = cn.perturb(c, fstep=0)
    assert out.shape == c.shape
    torch.testing.assert_close(out[:, :2], c[:, :2])  # aux tokens untouched
    delta = (out - c)[:, 2:]
    assert not torch.allclose(delta[0], delta[1])  # independent draw per member
    token_rms = c[:, 2:].pow(2).mean(-1).sqrt()
    noise_rms = delta.pow(2).mean(-1).sqrt()
    ratio = noise_rms / token_rms
    assert ratio.mean().item() == pytest.approx(std, rel=0.02)


def test_conditioning_noise_member_scope_and_fade():
    c = _cond(2, n_cells=4096, dim=64)
    cn = ConditioningNoise(
        {"std": 0.1, "norm_scope": "member", "fstep_decay": 2.0}, 1, num_non_spatial_tokens=2
    )
    delta = (cn.perturb(c, fstep=3) - c)[:, 2:]
    member_rms = c[:, 2:].pow(2).mean(dim=(1, 2)).sqrt()
    ratio = delta.pow(2).mean(dim=(1, 2)).sqrt() / member_rms
    expected = torch.full_like(ratio, 0.1 * math.exp(-1.0))
    torch.testing.assert_close(ratio, expected, rtol=0.02, atol=0)


def test_conditioning_noise_cads():
    cn = ConditioningNoise({"std": 0.5, "schedule": "cads", "tau1": 0.6, "tau2": 1.0}, 0, 2)
    assert cn.cads_gamma(0, 11) == 0.0  # t = 1 >= tau2
    assert cn.cads_gamma(2, 11) == pytest.approx(0.5)  # t = 0.8
    assert cn.cads_gamma(10, 11) == 1.0
    c = _cond(2)
    out = cn.perturb(c, fstep=0, gamma=0.5)
    # psi = 1: renormalised to the clean per-member mean/std of the spatial tokens
    torch.testing.assert_close(out[:, 2:].std(dim=(1, 2)), c[:, 2:].std(dim=(1, 2)))
    torch.testing.assert_close(out[:, :2], c[:, :2])


@pytest.mark.parametrize(
    "bad",
    [{"norm_scope": "x"}, {"schedule": "x"}, {"tau1": 0.9, "tau2": 0.5}, {"rescale_psi": 2.0}],
)
def test_conditioning_noise_validation(bad):
    with pytest.raises(AssertionError):
        ConditioningNoise(bad)


def test_fixed_conditioning_noise_updates_meta_info():
    engine = SimpleNamespace(
        conditioning="forecast",
        conditioning_noise=ConditioningNoise({"std": 0.1}, num_non_spatial_tokens=2),
    )
    c = _cond(3)
    meta = {"conditioning_tokens": c[:1]}
    out = DiffusionForecastEngineBase._store_perturbed_conditioning(engine, c, 0, meta)
    assert meta["conditioning_tokens"] is out and out.shape == c.shape
    assert not torch.equal(out, c)

    engine.conditioning_noise = ConditioningNoise({}, num_non_spatial_tokens=2)
    meta = {"conditioning_tokens": c}
    assert DiffusionForecastEngineBase._store_perturbed_conditioning(engine, c, 0, meta) is c
    assert meta["conditioning_tokens"] is c


# --- decoding ---


class _GroupMeanEngine(torch.nn.Module):
    """Varlen stand-in for the target token engine: every point gets the mean of its group's
    latent tokens added, so mixing up groups or offsets changes the result."""

    def forward(self, latent, output, latent_lens, output_lens, coordinates):
        lat_off = torch.cumsum(latent_lens, 0).tolist()
        out_off = torch.cumsum(output_lens, 0).tolist()
        res = output.clone()
        for g in range(len(out_off) - 1):
            mean = latent[lat_off[g] : lat_off[g + 1]].mean(0)
            res[out_off[g] : out_off[g + 1]] += mean + coordinates[out_off[g] : out_off[g + 1], :1]
        return res


@pytest.mark.parametrize("cells_per_pass", [1, 3, 7, 100])
def test_cell_chunked_decoding_matches_single_pass(cells_per_pass):
    torch.manual_seed(0)
    n_groups, dim = 7, 5
    tcls = torch.tensor([3, 0, 0, 4, 1, 0, 2], dtype=torch.int32)  # incl. empty groups
    t_coords = torch.randn(int(tcls.sum()), 3)
    tokens_nbors = torch.randn(n_groups * 9, dim)
    tokens_nbors_lens = torch.full((n_groups + 1,), 9, dtype=torch.int32)
    tokens_nbors_lens[0] = 0
    embed = torch.nn.Linear(3, dim)
    head = torch.nn.Linear(dim, 2)

    def pred_head(t):
        return head(t).unsqueeze(0)

    tte = _GroupMeanEngine()
    tcs_lens = torch.cat([torch.zeros(1, dtype=torch.int32), tcls])
    ref = pred_head(tte(tokens_nbors, embed(t_coords), tokens_nbors_lens, tcs_lens, t_coords))
    out = decode_target_tokens_in_cell_groups(
        tte, pred_head, embed, t_coords, tokens_nbors, tokens_nbors_lens, tcls, cells_per_pass
    )
    torch.testing.assert_close(out, ref)


def test_cell_chunked_decoding_skips_all_empty_slices():
    calls = []

    class _Recorder(_GroupMeanEngine):
        def forward(self, latent, output, *args, **kwargs):
            calls.append(output.shape[0])
            return super().forward(latent, output, *args, **kwargs)

    tcls = torch.tensor([0, 0, 2, 0], dtype=torch.int32)
    lens = torch.tensor([0, 9, 9, 9, 9], dtype=torch.int32)
    out = decode_target_tokens_in_cell_groups(
        _Recorder(),
        lambda t: t.unsqueeze(0),
        torch.nn.Identity(),
        torch.randn(2, 4),
        torch.randn(36, 4),
        lens,
        tcls,
        1,
    )
    assert calls == [2] and out.shape == (1, 2, 4)


def _fake_model(members_per_pass: int, offload: bool, training: bool = False):
    cf = OmegaConf.create(
        {
            "diffusion": {
                "decode": {
                    "members_per_pass": members_per_pass,
                    "offload_predictions_to_cpu": offload,
                }
            }
        }
    )
    calls = []

    def predict_decoders(model_params, step, tokens, batch, output, out_step=None):
        calls.append(tokens.shape[0])
        # one (1, n_points, channels) prediction per member, depending on the member's tokens
        preds = tuple(t.sum(dim=0, keepdim=True)[None, :, :2] for t in tokens)
        output.add_physical_prediction(out_step, "ERA5", preds)
        return output

    return SimpleNamespace(cf=cf, training=training, predict_decoders=predict_decoders), calls


@pytest.mark.parametrize("members_per_pass", [1, 3])
def test_member_chunked_decoding_matches_single_pass(members_per_pass):
    tokens = torch.randn(4, 6, 5)
    model, _ = _fake_model(0, False)
    ref = Model._decode_ensemble_members(model, None, 1, tokens, None)["ERA5"]
    model, calls = _fake_model(members_per_pass, False)
    out = Model._decode_ensemble_members(model, None, 1, tokens, None)["ERA5"]
    assert ref.shape == (4, 1, 2)
    torch.testing.assert_close(out, ref)
    assert calls == {1: [1, 1, 1, 1], 3: [3, 1]}[members_per_pass]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_member_decoding_offloads_predictions_to_cpu_in_eval_only():
    tokens = torch.randn(2, 6, 5, device="cuda")
    model, _ = _fake_model(1, True)
    assert Model._decode_ensemble_members(model, None, 1, tokens, None)["ERA5"].is_cpu
    model, _ = _fake_model(1, True, training=True)
    assert Model._decode_ensemble_members(model, None, 1, tokens, None)["ERA5"].is_cuda
