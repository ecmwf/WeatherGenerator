# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Unit tests for the mixture-of-experts MLP."""

import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from torch.utils.checkpoint import checkpoint

from weathergen.model.embeddings import StreamEmbedTransformer
from weathergen.model.engines import (
    ForecastingEngine,
    GlobalAssimilationEngine,
    LocalAssimilationEngine,
)
from weathergen.model.layers import MLP
from weathergen.model.moe import (
    MoEMLP,
    _bf16_to_key,
    _key_to_float,
    create_moe_mlp,
    update_moe_routing_biases,
)

DIM = 16


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def _moe(**kwargs):
    defaults = dict(num_experts=4, top_k=2, hidden_factor=1.0, with_residual=True)
    return MoEMLP(DIM, DIM, **(defaults | kwargs))


def _per_token_reference(moe, x):
    """Slow MoE forward, one token and one expert at a time."""
    x_norm = moe.norm(x).reshape(-1, DIM)
    expert_idx, weights = moe.route(x_norm)
    ref = []
    for t in range(x_norm.shape[0]):
        out = torch.zeros(DIM)
        for e, w in zip(expert_idx[t].tolist(), weights[t], strict=True):
            h = moe.nonlin(x_norm[t] @ moe.w1[e] + moe.b1[e])
            out = out + w * (h @ moe.w2[e] + moe.b2[e])
        if moe.shared is not None:
            out = out + moe.shared(x_norm[t])
        ref.append(out)
    return x + torch.stack(ref).reshape(x.shape)


def test_matches_per_token_reference():
    moe = _moe().eval()
    x = torch.randn(3, 5, DIM)

    torch.testing.assert_close(moe(x), _per_token_reference(moe, x))


def test_gradients_match_per_token_reference():
    moe = _moe().eval()
    x = torch.randn(3, 5, DIM)
    params = (moe.w1, moe.b1, moe.w2, moe.b2, moe.router.weight)

    moe(x).pow(2).sum().backward()
    grads = [p.grad.clone() for p in params]
    moe.zero_grad()
    _per_token_reference(moe, x).pow(2).sum().backward()

    for g, p in zip(grads, params, strict=True):
        torch.testing.assert_close(g, p.grad)


def test_shared_experts_match_per_token_reference():
    moe = _moe(num_experts=8, top_k=2, hidden_factor=0.5, num_shared_experts=2).eval()
    x = torch.randn(3, 5, DIM)

    assert moe.shared[0].out_features == 2 * DIM // 2
    torch.testing.assert_close(moe(x), _per_token_reference(moe, x))


def test_shared_experts_get_gradients():
    moe = _moe(num_shared_experts=1).train()
    moe(torch.randn(4, 6, DIM)).pow(2).sum().backward()

    assert all(p.grad is not None for p in moe.shared.parameters())


def test_single_expert_equals_dense_mlp():
    moe = _moe(num_experts=1, top_k=1, hidden_factor=2.0).eval()
    mlp = MLP(DIM, DIM, hidden_factor=2.0, with_residual=True).eval()
    with torch.no_grad():
        mlp.layers[0].load_state_dict(moe.norm.state_dict())
        mlp.layers[1].weight.copy_(moe.w1[0].t())
        mlp.layers[1].bias.copy_(moe.b1[0])
        mlp.layers[4].weight.copy_(moe.w2[0].t())
        mlp.layers[4].bias.copy_(moe.b2[0])
    x = torch.randn(2, 7, DIM)

    torch.testing.assert_close(moe(x, None, None), mlp(x, None, None))


def test_routing_selects_distinct_experts_with_normalised_weights():
    moe = _moe(num_experts=8, top_k=3)
    expert_idx, weights = moe.route(torch.randn(50, DIM))

    assert expert_idx.shape == weights.shape == (50, 3)
    assert all(len(set(row.tolist())) == 3 for row in expert_idx)
    torch.testing.assert_close(weights.sum(-1), torch.ones(50))


def test_tokens_counted_once_with_activation_checkpointing():
    moe = _moe().train()
    x = torch.randn(2, 10, DIM, requires_grad=True)

    y = checkpoint(moe, x, None, None, use_reentrant=False)
    y.sum().backward()

    counts = moe.take_token_counts()
    assert counts.sum().item() == 2 * 10 * moe.top_k
    assert moe.take_token_counts().sum().item() == 0


def test_no_tokens_counted_in_eval():
    moe = _moe().eval()
    moe(torch.randn(4, DIM))
    assert moe.tokens_per_expert is None


def test_gradients_reach_router_and_experts():
    moe = _moe().train()
    moe(torch.randn(4, 6, DIM)).pow(2).sum().backward()

    assert moe.router.weight.grad is not None and moe.router.weight.grad.abs().sum() > 0
    for p in (moe.w1, moe.b1, moe.w2, moe.b2):
        assert p.grad is not None
    assert moe.routing_bias.grad is None


def _skewed_moe(num_experts, top_k):
    """MoE whose router sends (almost) every token to expert 0."""
    moe = _moe(num_experts=num_experts, top_k=top_k, pre_layer_norm=False).train()
    with torch.no_grad():
        moe.router.weight.normal_(0.0, 0.1)
        moe.router.weight[0] += 0.3
    return moe


def test_bias_update_lowers_overused_expert():
    num_experts, rate = 4, 1e-3
    moe = _skewed_moe(num_experts, top_k=1)
    moe(torch.randn(64, DIM) + 2.0)

    stats = update_moe_routing_biases(moe, rate)

    bias = moe.routing_bias.detach()
    assert bias[0] < 0 and (bias[1:] > 0).all()
    torch.testing.assert_close(bias.sum(), torch.tensor(0.0))
    assert stats["moe..max_load"].item() == pytest.approx(num_experts)


def test_bias_update_balances_load_over_steps():
    moe = _skewed_moe(num_experts=4, top_k=1)
    x = torch.randn(256, DIM) + 2.0

    loads = []
    for _ in range(300):
        moe(x)
        loads.append(update_moe_routing_biases(moe, 0.01)["moe..max_load"].item())

    assert loads[0] == pytest.approx(4.0)
    assert loads[-1] < 1.5


def test_update_without_moe_layers_is_noop():
    assert update_moe_routing_biases(nn.Linear(4, 4), 1e-3) == {}


def _forecasting_cfg(**overrides):
    cf = dict(
        forecast_att_dense_rate=1.0,
        fe_num_blocks=3,
        fe_num_heads=2,
        fe_dropout_rate=0.0,
        fe_with_qk_lnorm=True,
        ae_global_dim_embed=DIM,
        ae_local_num_queries=1,
        ae_global_block_factor=4,
        with_flash_attention=True,
        norm_type="LayerNorm",
        norm_eps=1e-5,
        mlp_norm_eps=1e-5,
        attention_dtype="fp32",
    )
    return OmegaConf.create(cf | overrides)


@pytest.mark.parametrize("mlp_type", ["mlp", "moe"])
def test_forecasting_engine_mlp_type(mlp_type):
    cf = _forecasting_cfg(fe_mlp_type=mlp_type, fe_moe_num_dense_blocks=1)
    mode_cfg = OmegaConf.create({"forecast": {"policy": "fixed"}})

    engine = ForecastingEngine(cf, mode_cfg, num_healpix_cells=12)

    mlps = [b for b in engine.fe_blocks if isinstance(b, MLP | MoEMLP)]
    expected = [MLP, MLP, MLP] if mlp_type == "mlp" else [MLP, MoEMLP, MoEMLP]
    assert [type(b) for b in mlps] == expected
    # experts get the small init of the forecasting engine
    for moe in mlps[1:] if mlp_type == "moe" else []:
        assert moe.w1.std().item() == pytest.approx(1e-3, rel=0.1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("mlp_type", ["mlp", "moe"])
def test_forecasting_engine_forward_on_gpu(mlp_type):
    cf = _forecasting_cfg(fe_mlp_type=mlp_type, attention_dtype="bf16")
    mode_cfg = OmegaConf.create({"forecast": {"policy": "fixed"}})
    engine = ForecastingEngine(cf, mode_cfg, num_healpix_cells=12).cuda().eval()

    x = torch.randn(2, 12, DIM, device="cuda")
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        y = engine(x, 0)

    assert y.shape == x.shape and torch.isfinite(y).all()


def test_forecasting_engine_rejects_unknown_mlp_type():
    cf = _forecasting_cfg(fe_mlp_type="dense")
    mode_cfg = OmegaConf.create({"forecast": {"policy": "fixed"}})
    with pytest.raises(ValueError, match="fe_mlp_type"):
        ForecastingEngine(cf, mode_cfg, num_healpix_cells=12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_bf16_autocast_with_checkpointing_on_gpu():
    moe = _moe(num_experts=8, top_k=2).cuda().train()
    x = torch.randn(2, 128, DIM, device="cuda", requires_grad=True)

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        y = checkpoint(moe, x, None, None, use_reentrant=False)
    y.float().sum().backward()

    assert torch.isfinite(x.grad).all()
    assert moe.take_token_counts().sum().item() == 2 * 128 * 2


def _cfg(**overrides):
    cf = dict(norm_type="LayerNorm", mlp_norm_eps=1e-5)
    return OmegaConf.create(cf | overrides)


def test_create_moe_mlp_dense_by_default_and_for_first_blocks():
    assert create_moe_mlp(_cfg(), "ae_global", 3, DIM, 0.0) is None
    cf = _cfg(ae_global_mlp_type="moe", ae_global_moe_num_dense_blocks=2)
    assert create_moe_mlp(cf, "ae_global", 1, DIM, 0.0) is None
    assert isinstance(create_moe_mlp(cf, "ae_global", 2, DIM, 0.0), MoEMLP)


def test_create_moe_mlp_reads_prefixed_keys():
    cf = _cfg(
        ae_local_mlp_type="moe",
        ae_local_moe_num_dense_blocks=0,
        ae_local_moe_num_experts=16,
        ae_local_moe_top_k=4,
        ae_local_moe_hidden_factor=0.25,
        ae_local_moe_num_shared_experts=1,
        fe_mlp_type="moe",
    )
    moe = create_moe_mlp(cf, "ae_local", 0, DIM, 0.0)

    assert (moe.num_experts, moe.top_k) == (16, 4)
    assert moe.w1.shape == (16, DIM, DIM // 4)
    assert moe.shared[0].out_features == DIM // 4
    # other engines are unaffected
    assert create_moe_mlp(cf, "ae_global", 0, DIM, 0.0) is None


def test_create_moe_mlp_rejects_unknown_type_and_swiglu():
    with pytest.raises(ValueError, match="ae_global_mlp_type"):
        create_moe_mlp(_cfg(ae_global_mlp_type="dense"), "ae_global", 1, DIM, 0.0)
    with pytest.raises(ValueError, match="mlp_type mlp"):
        create_moe_mlp(_cfg(embed_mlp_type="moe", mlp_type="swiglu"), "embed", 1, DIM, 0.0)


def _encoder_cfg(**overrides):
    cf = dict(
        ae_local_num_blocks=3,
        ae_local_dim_embed=DIM,
        ae_local_num_heads=2,
        ae_local_dropout_rate=0.0,
        ae_local_with_qk_lnorm=True,
        ae_local_num_queries=1,
        ae_global_num_blocks=3,
        ae_global_dim_embed=DIM,
        ae_global_num_heads=2,
        ae_global_dropout_rate=0.0,
        ae_global_with_qk_lnorm=True,
        ae_global_att_dense_rate=1.0,
        ae_global_block_factor=4,
        ae_global_mlp_hidden_factor=2,
        with_flash_attention=True,
        norm_type="LayerNorm",
        norm_eps=1e-5,
        mlp_norm_eps=1e-5,
        attention_dtype="fp32",
    )
    return OmegaConf.create(cf | overrides)


def _mlp_types(blocks):
    return [type(b) for b in blocks if isinstance(b, MLP | MoEMLP)]


@pytest.mark.parametrize("mlp_type", ["mlp", "moe"])
def test_global_engine_mlp_type(mlp_type):
    cf = _encoder_cfg(ae_global_mlp_type=mlp_type, ae_global_moe_num_dense_blocks=1)
    engine = GlobalAssimilationEngine(cf, num_healpix_cells=12, tap_global_layers={0, 2})

    expected = [MLP, MLP, MLP] if mlp_type == "mlp" else [MLP, MoEMLP, MoEMLP]
    assert _mlp_types(engine.ae_global_blocks) == expected


@pytest.mark.parametrize("mlp_type", ["mlp", "moe"])
def test_local_engine_mlp_type(mlp_type):
    cf = _encoder_cfg(ae_local_mlp_type=mlp_type, ae_local_moe_num_dense_blocks=0)
    engine = LocalAssimilationEngine(cf)

    expected = [MLP] * 3 if mlp_type == "mlp" else [MoEMLP] * 3
    assert _mlp_types(engine.ae_local_blocks) == expected


@pytest.mark.parametrize("mlp_type", ["mlp", "moe"])
def test_stream_embed_mlp_type(mlp_type):
    cf = _cfg(embed_mlp_type=mlp_type, embed_moe_num_dense_blocks=1)
    embed = StreamEmbedTransformer(
        mode="channels",
        num_tokens=1,
        token_size=8,
        num_channels=3,
        dim_embed=DIM,
        dim_out=DIM,
        num_blocks=2,
        num_heads=2,
        unembed_mode="block",
        moe_cf=cf,
    )

    expected = [MLP, MLP] if mlp_type == "mlp" else [MLP, MoEMLP]
    assert _mlp_types(embed.layers) == expected
    if mlp_type == "moe":
        assert embed.layers[3].norm.eps == 1e-5  # same norm as the dense MLP


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_global_engine_moe_forward_taps_moe_layers_on_gpu():
    cf = _encoder_cfg(
        ae_global_mlp_type="moe", ae_global_moe_num_dense_blocks=0, attention_dtype="bf16"
    )
    engine = GlobalAssimilationEngine(cf, num_healpix_cells=12, tap_global_layers={0, 2})
    engine = engine.cuda().eval()

    x = torch.randn(2, 12, DIM, device="cuda")
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        y, intermediates = engine(x)

    assert y.shape == x.shape and torch.isfinite(y).all()
    assert len(intermediates) == 2


def test_bf16_keys_round_trip_and_keep_order():
    x = torch.cat([torch.randn(1000) * 10, torch.tensor([0.0, -0.0, 1e-30, -1e-30])]).bfloat16()
    keys = _bf16_to_key(x)

    assert keys.min() >= 0 and keys.max() < 2**16
    torch.testing.assert_close(_key_to_float(keys), x.float())
    order = torch.argsort(keys, stable=True)
    assert (x.float()[order].diff() >= 0).all()


def _eqb_reference(moe, x):
    """EQB expert bias by sorting: b_e = -(r + 1)th largest of Z_:e + a, centred."""
    with torch.no_grad():
        logits = moe.norm(x) @ moe.router.weight.t()
        biased = logits + moe.routing_bias
        token_bias = -biased.topk(moe.top_k + 1, dim=-1).values[:, -1:]
        z = (logits + token_bias).bfloat16().float()
        r = z.shape[0] * moe.top_k // moe.num_experts
        bias = -z.sort(dim=0, descending=True).values[r]
        return bias - bias.mean()


@pytest.mark.parametrize("num_experts,top_k", [(8, 2), (64, 6)])
def test_eqb_bias_is_exact_quantile(num_experts, top_k):
    moe = _moe(num_experts=num_experts, top_k=top_k, bias_update="eqb").train()
    with torch.no_grad():
        moe.routing_bias.normal_(0.0, 0.1)
    x = torch.randn(3000, DIM)
    expected = _eqb_reference(moe, x)

    moe(x[:1000])  # several calls per step, as with forecast steps
    moe(x[1000:])
    update_moe_routing_biases(moe, 1e-3)

    torch.testing.assert_close(moe.routing_bias.detach(), expected)
    assert moe.adjusted_logits == []


def test_eqb_balances_skewed_router_in_few_steps():
    moe = _skewed_moe(num_experts=8, top_k=2)
    moe.bias_update = "eqb"
    x = torch.randn(4096, DIM) + 2.0

    loads = []
    for _ in range(6):
        moe(x)
        loads.append(update_moe_routing_biases(moe, 0.0)["moe..max_load"].item())

    # one quantile alternation per step, no step size to tune
    assert loads[0] > 2.0 and loads[1] < 1.5 and loads[-1] < 1.1, loads


def test_eqb_keeps_bias_without_tokens():
    moe = _moe(bias_update="eqb").train()
    with torch.no_grad():
        moe.routing_bias.copy_(torch.tensor([0.1, -0.1, 0.2, -0.2]))

    update_moe_routing_biases(moe, 1e-3)

    torch.testing.assert_close(moe.routing_bias.detach(), torch.tensor([0.1, -0.1, 0.2, -0.2]))


def test_bias_update_with_different_expert_counts():
    model = nn.ModuleList([_moe(num_experts=4), _moe(num_experts=16, top_k=4, bias_update="eqb")])
    model.train()
    for m in model:
        m(torch.randn(64, DIM))

    stats = update_moe_routing_biases(model, 1e-3)

    assert len(stats) == 2


def test_eqb_skips_recompute_and_eval():
    moe = _moe(bias_update="eqb").train()
    x = torch.randn(2, 10, DIM, requires_grad=True)
    checkpoint(moe, x, None, None, use_reentrant=False).sum().backward()
    assert len(moe.adjusted_logits) == 1

    moe.eval()
    moe(torch.randn(4, DIM))
    assert len(moe.adjusted_logits) == 1
