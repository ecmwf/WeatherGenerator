# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Unit tests for the Multi-Head LatentMoE MLP and its FlexAttention expert kernel."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.checkpoint import checkpoint

from weathergen.model.embeddings import StreamEmbedTransformer
from weathergen.model.engines import (
    ForecastingEngine,
    GlobalAssimilationEngine,
    LocalAssimilationEngine,
)
from weathergen.model.flex_experts import BLOCK, build_block_mask, flex_experts
from weathergen.model.layers import MLP
from weathergen.model.mh_moe import (
    MultiHeadLatentMoEMLP,
    _GatherRows,
    experts_grouped_mm,
    experts_reference,
)
from weathergen.model.moe import MoEMLP, create_moe_mlp, update_moe_routing_biases

DIM = 32
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def _mh(**kwargs):
    defaults = dict(
        num_heads=4,
        num_experts=4,
        top_k=2,
        latent_factor=0.5,
        expert_hidden_factor=2.0,
        shared_hidden_factor=0.5,
        with_residual=True,
        expert_backend="reference",
    )
    return MultiHeadLatentMoEMLP(DIM, DIM, **(defaults | kwargs))


def _per_token_reference(m, x):
    """Slow forward, one token, head and expert at a time."""
    xn = m.norm(x).reshape(-1, DIM)
    z = m.w_in(xn).reshape(xn.shape[0], m.num_heads, m.dim_head)
    expert_idx, gates = m.route(z)
    out = []
    for t in range(xn.shape[0]):
        heads = []
        for h in range(m.num_heads):
            o = torch.zeros(m.dim_head)
            for e, g in zip(expert_idx[t, h].tolist(), gates[t, h], strict=True):
                o = o + g * (F.gelu(z[t, h] @ m.w1[h, e]) @ m.w2[h, e])
            heads.append(o)
        y = m.w_out(torch.cat(heads))
        if m.shared is not None:
            y = y + m.shared(xn[t])
        out.append(y)
    return x + torch.stack(out).reshape(x.shape)


def _random_routing(num_rows, num_experts, device, empty=(1,), skew=0):
    """Sorted expert ids with some empty experts and optionally one dominant expert."""
    choices = torch.tensor([e for e in range(num_experts) if e not in empty])
    expert = choices[torch.randint(len(choices), (num_rows,))]
    if skew:
        expert[: num_rows // 2] = skew
    expert = expert.sort().values.to(device)
    counts = torch.zeros(num_experts, dtype=torch.long, device=device)
    counts.scatter_add_(0, expert, torch.ones_like(expert))
    return expert, counts


# ---------------------------------------------------------------- module (CPU)


def test_shapes():
    m = _mh()
    assert (m.dim_head, m.dim_expert) == (4, 8)
    assert m.w1.shape == (4, 4, 4, 8) and m.w2.shape == (4, 4, 8, 4)
    assert m.router.shape == (4, 4, 4) and m.routing_bias.shape == (4, 4)
    assert m.shared[0].out_features == DIM // 2


def test_matches_per_token_reference():
    m = _mh().eval()
    x = torch.randn(3, 5, DIM)
    torch.testing.assert_close(m(x), _per_token_reference(m, x))


def test_grouped_mm_matches_reference_with_gradients():
    m = _mh(expert_hidden_factor=4.0).eval()  # d_e = 16: grouped_mm alignment
    x = torch.randn(4, 6, DIM)
    params = [m.w1, m.w2, m.router, m.w_in.weight, m.w_out.weight]

    m(x).pow(2).sum().backward()
    ref_grads = [p.grad.clone() for p in params]
    m.zero_grad()
    m.expert_backend = "grouped_mm"
    m(x).pow(2).sum().backward()

    for g, p in zip(ref_grads, params, strict=True):
        torch.testing.assert_close(p.grad, g, rtol=1e-4, atol=1e-5)


def test_single_expert_per_head_is_dense():
    m = _mh(num_experts=1, top_k=1, bias_update="sign", shared_hidden_factor=0.0).eval()
    x = torch.randn(2, 7, DIM)
    z = m.w_in(m.norm(x)).reshape(2, 7, m.num_heads, m.dim_head)
    h = torch.einsum("bthd,hde->bthe", z, m.w1[:, 0])
    y = torch.einsum("bthe,hed->bthd", F.gelu(h), m.w2[:, 0]).reshape(2, 7, -1)
    torch.testing.assert_close(m(x), x + m.w_out(y))


@pytest.mark.parametrize("k", [1, 3])
def test_gather_rows_matches_index_select_with_gradients(k):
    src = torch.randn(7, 5, requires_grad=True)
    order = torch.randperm(7 * k)
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(7 * k)
    dy = torch.randn(7 * k, 5)

    y = _GatherRows.apply(src, order, inverse, k)
    (g,) = torch.autograd.grad((y * dy).sum(), src)
    y_ref = src.index_select(0, order // k)
    (g_ref,) = torch.autograd.grad((y_ref * dy).sum(), src)

    torch.testing.assert_close(y, y_ref)
    torch.testing.assert_close(g, g_ref)


def test_router_logits_match_per_head_einsum():
    m = _mh(num_experts=8, top_k=2, bias_update="sign")
    z = torch.randn(50, 4, m.dim_head, requires_grad=True)
    expert_idx, gates = m.route(z)
    logits = torch.einsum("thd,hde->the", z, m.router)
    expected_idx = logits.topk(2, dim=-1).indices
    torch.testing.assert_close(expert_idx, expected_idx)
    torch.testing.assert_close(gates, torch.softmax(logits.gather(-1, expert_idx), -1))
    gates.pow(2).sum().backward()
    assert m.router.grad is not None and z.grad is not None


def test_routing_distinct_experts_per_head_and_softmax_gates():
    m = _mh(num_experts=8, top_k=3)
    idx, gates = m.route(torch.randn(50, 4, m.dim_head))
    assert idx.shape == gates.shape == (50, 4, 3)
    assert all(len(set(r.tolist())) == 3 for r in idx.reshape(-1, 3))
    torch.testing.assert_close(gates.sum(-1), torch.ones(50, 4))


def test_routing_bias_changes_selection_not_gates():
    m = _mh(num_experts=4, top_k=1, bias_update="sign")
    z = torch.randn(64, 4, m.dim_head)
    with torch.no_grad():
        m.routing_bias[:, 0] = 100.0
    idx, gates = m.route(z)
    assert (idx == 0).all()
    torch.testing.assert_close(gates, torch.ones_like(gates))


def test_gradients_reach_router_experts_shared_not_bias():
    m = _mh().train()
    m(torch.randn(4, 6, DIM)).pow(2).sum().backward()
    for p in (m.router, m.w1, m.w2, m.w_in.weight, m.w_out.weight, *m.shared.parameters()):
        assert p.grad is not None and p.grad.abs().sum() > 0
    assert m.routing_bias.grad is None


def test_aux_norm_and_residual():
    m = _mh(dim_aux=8).eval()
    x, aux = torch.randn(2, 5, DIM), torch.randn(2, 5, 8)
    assert m(x, None, aux).shape == x.shape


def test_tokens_counted_once_with_activation_checkpointing():
    m = _mh().train()
    x = torch.randn(2, 10, DIM, requires_grad=True)
    checkpoint(m, x, None, None, use_reentrant=False).sum().backward()
    counts = m.take_token_counts()
    assert counts.shape == (4 * 4,)
    assert (counts.view(4, 4).sum(-1) == 2 * 10 * 2).all()
    assert len(m.adjusted_logits) == 1 and m.adjusted_logits[0].shape == (20, 16)
    assert m.take_token_counts().sum().item() == 0


def test_no_counting_in_eval():
    m = _mh().eval()
    m(torch.randn(4, DIM))
    assert m.tokens_per_expert is None and m.adjusted_logits == []


def test_state_dict_round_trip():
    m, m2 = _mh(), _mh()
    with torch.no_grad():
        m.routing_bias.normal_()
    m2.load_state_dict(m.state_dict())
    x = torch.randn(3, DIM)
    torch.testing.assert_close(m.eval()(x), m2.eval()(x))


# ---------------------------------------------------------------- balancing


def _eqb_reference_per_head(m, x):
    """EQB bias per head by sorting: b_he = -(r + 1)th largest of Z_:he + a_:h, centred per head."""
    with torch.no_grad():
        z = m.w_in(m.norm(x)).reshape(x.shape[0], m.num_heads, m.dim_head)
        logits = torch.einsum("thd,hde->the", z, m.router)
        biased = logits + m.routing_bias
        token_bias = -biased.topk(m.top_k + 1, dim=-1).values[..., -1:]
        adj = (logits + token_bias).bfloat16().float()
        r = x.shape[0] * m.top_k // m.num_experts
        bias = -adj.sort(dim=0, descending=True).values[r]
        return bias - bias.mean(-1, keepdim=True)


def test_eqb_bias_is_exact_quantile_per_head():
    m = _mh(num_experts=8, top_k=2, bias_update="eqb").train()
    with torch.no_grad():
        m.routing_bias.normal_(0.0, 0.1)
    x = torch.randn(3000, DIM)
    expected = _eqb_reference_per_head(m, x)

    m(x[:1000])
    m(x[1000:])
    update_moe_routing_biases(m, 0.0)

    torch.testing.assert_close(m.routing_bias.detach(), expected)
    assert m.adjusted_logits == []


def _skewed(bias_update):
    m = _mh(num_experts=8, top_k=2, bias_update=bias_update, pre_layer_norm=False).train()
    with torch.no_grad():
        m.router.normal_(0.0, 0.1)
        # every head prefers its expert 0 for inputs near 2
        z = m.w_in(torch.full((DIM,), 2.0)).view(m.num_heads, m.dim_head)
        m.router[:, :, 0] += 0.5 * z.sign()
    return m


def test_eqb_balances_every_head():
    m = _skewed("eqb")
    x = torch.randn(4096, DIM) + 2.0
    loads = []
    for _ in range(6):
        m(x)
        loads.append(update_moe_routing_biases(m, 0.0)["moe..max_load"].item())
    assert loads[0] > 2.0 and loads[-1] < 1.15, loads


def test_sign_update_zero_mean_per_head():
    m = _skewed("sign")
    m(torch.randn(256, DIM) + 2.0)
    update_moe_routing_biases(m, 1e-3)
    bias = m.routing_bias.detach()
    torch.testing.assert_close(bias.sum(-1), torch.zeros(4))
    assert (bias[:, 0] < 0).all()


def test_bias_update_mixes_moe_and_mhmoe_layers():
    moe = MoEMLP(DIM, DIM, num_experts=4, top_k=2, bias_update="eqb")
    model = nn.ModuleList([moe, _mh(bias_update="eqb"), _mh(bias_update="sign")]).train()
    for m in model:
        m(torch.randn(64, DIM))
    stats = update_moe_routing_biases(model, 1e-3)
    assert len(stats) == 3
    assert moe.routing_bias.shape == (4,)


# ---------------------------------------------------------------- factory and engines


def _cfg(**overrides):
    return OmegaConf.create(dict(norm_type="LayerNorm", mlp_norm_eps=1e-5) | overrides)


def test_create_moe_mlp_reads_mhmoe_keys():
    cf = _cfg(
        ae_local_mlp_type="mhmoe",
        ae_local_moe_num_dense_blocks=0,
        ae_local_moe_num_heads=2,
        ae_local_moe_num_experts=8,
        ae_local_moe_top_k=3,
        ae_local_moe_latent_factor=1.0,
        ae_local_moe_expert_hidden_factor=4.0,
        ae_local_moe_shared_hidden_factor=0.0,
        ae_local_moe_expert_backend="grouped_mm",
        moe_bias_update="eqb",
    )
    m = create_moe_mlp(cf, "ae_local", 0, DIM, 0.0)
    assert isinstance(m, MultiHeadLatentMoEMLP)
    assert (m.num_heads, m.num_experts, m.top_k, m.dim_head, m.dim_expert) == (2, 8, 3, 16, 64)
    assert m.shared is None and m.expert_backend == "grouped_mm" and m.bias_update == "eqb"
    assert create_moe_mlp(cf, "ae_global", 0, DIM, 0.0) is None


def _encoder_cfg(**overrides):
    cf = dict(
        ae_local_num_blocks=2,
        ae_local_dim_embed=DIM,
        ae_local_num_heads=2,
        ae_local_dropout_rate=0.0,
        ae_local_with_qk_lnorm=True,
        ae_local_num_queries=1,
        ae_global_num_blocks=2,
        ae_global_dim_embed=DIM,
        ae_global_num_heads=2,
        ae_global_dropout_rate=0.0,
        ae_global_with_qk_lnorm=True,
        ae_global_att_dense_rate=1.0,
        ae_global_block_factor=4,
        ae_global_mlp_hidden_factor=2,
        forecast_att_dense_rate=1.0,
        fe_num_blocks=2,
        fe_num_heads=2,
        fe_dropout_rate=0.0,
        fe_with_qk_lnorm=True,
        with_flash_attention=True,
        norm_type="LayerNorm",
        norm_eps=1e-5,
        mlp_norm_eps=1e-5,
        attention_dtype="fp32",
    )
    for p in ("ae_local", "ae_global", "fe", "embed"):
        cf |= {f"{p}_mlp_type": "mhmoe", f"{p}_moe_num_dense_blocks": 0}
    return OmegaConf.create(cf | overrides)


def _types(blocks):
    return [type(b) for b in blocks if isinstance(b, MLP | MoEMLP | MultiHeadLatentMoEMLP)]


def test_all_engines_build_mhmoe():
    cf = _encoder_cfg()
    mode_cfg = OmegaConf.create({"forecast": {"policy": "fixed"}})
    expected = [MultiHeadLatentMoEMLP] * 2
    assert _types(LocalAssimilationEngine(cf).ae_local_blocks) == expected
    glob = GlobalAssimilationEngine(cf, num_healpix_cells=12, tap_global_layers={0})
    assert _types(glob.ae_global_blocks) == expected
    fe = ForecastingEngine(cf, mode_cfg, num_healpix_cells=12)
    assert _types(fe.fe_blocks) == expected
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
    assert _types(embed.layers) == expected


def test_forecasting_engine_small_init_keeps_w_in():
    cf = _encoder_cfg()
    mode_cfg = OmegaConf.create({"forecast": {"policy": "fixed"}})
    fe = ForecastingEngine(cf, mode_cfg, num_healpix_cells=12)
    m = [b for b in fe.fe_blocks if isinstance(b, MultiHeadLatentMoEMLP)][0]
    for p in (m.w1, m.w2, m.router, m.w_out.weight):
        assert p.std().item() == pytest.approx(1e-3, rel=0.2)
    assert m.w_in.weight.std().item() > 0.05


def test_forecasting_engine_rejects_mhmoe_with_diffusion():
    cf = _encoder_cfg(fe_diffusion_model=True)
    mode_cfg = OmegaConf.create({"forecast": {"policy": "fixed"}})
    with pytest.raises(ValueError, match="fe_diffusion_model"):
        ForecastingEngine(cf, mode_cfg, num_healpix_cells=12)


# ---------------------------------------------------------------- flex kernel (GPU)


@cuda
def test_block_mask_sees_only_own_expert():
    num_experts, d_e = 5, 256
    counts = torch.tensor([130, 0, 1, 256, 7], device="cuda")
    block_mask, pad_start = build_block_mask(counts, d_e, num_rows_padded=1024)
    dense = block_mask.to_dense()[0, 0]  # [q blocks, kv blocks]
    kv_per = d_e // BLOCK
    padded = (counts + BLOCK - 1) // BLOCK * BLOCK
    torch.testing.assert_close(pad_start, torch.cumsum(padded, 0) - padded)
    q = 0
    for e in range(num_experts):
        for _ in range(int(padded[e]) // BLOCK):
            row = torch.zeros(num_experts * kv_per, dtype=dense.dtype, device="cuda")
            row[e * kv_per : (e + 1) * kv_per] = 1
            assert torch.equal(dense[q], row), (e, q)
            q += 1
    assert dense[q:].sum() == 0  # trailing blocks attend nothing


@cuda
@pytest.mark.parametrize("d_h,d_e,num_experts,num_rows", [(64, 128, 8, 1000), (128, 256, 32, 333)])
def test_flex_experts_match_reference_fp32(d_h, d_e, num_experts, num_rows):
    expert, counts = _random_routing(num_rows, num_experts, "cuda", empty=(1,), skew=3)
    rows = torch.randn(num_rows, d_h, device="cuda", requires_grad=True)
    w1 = (torch.randn(num_experts, d_h, d_e, device="cuda") / d_h**0.5).requires_grad_()
    w2 = (torch.randn(num_experts, d_e, d_h, device="cuda") / d_e**0.5).requires_grad_()
    dy = torch.randn(num_rows, d_h, device="cuda")

    y = flex_experts(rows, expert, counts, w1, w2)
    grads = torch.autograd.grad((y * dy).sum(), (rows, w1, w2))
    y_ref = experts_reference(rows, expert, w1, w2)
    grads_ref = torch.autograd.grad((y_ref * dy).sum(), (rows, w1, w2))

    torch.testing.assert_close(y, y_ref, rtol=1e-3, atol=1e-3)
    for g, g_ref in zip(grads, grads_ref, strict=True):
        torch.testing.assert_close(g, g_ref, rtol=1e-3, atol=1e-3)


@cuda
def test_flex_experts_no_rows():
    w1 = torch.randn(4, 64, 128, device="cuda")
    w2 = torch.randn(4, 128, 64, device="cuda")
    empty = torch.zeros(0, dtype=torch.long, device="cuda")
    counts = torch.zeros(4, dtype=torch.long, device="cuda")
    y = flex_experts(torch.zeros(0, 64, device="cuda"), empty, counts, w1, w2)
    assert y.shape == (0, 64)


@cuda
def test_flex_experts_bf16_production_shape_close_to_grouped_mm():
    """d_h 256, d_e 2048, 32 experts (4 heads x 8): bf16 error of flex vs grouped_mm vs fp32."""
    num_experts, d_h, d_e, num_rows = 32, 256, 2048, 20000
    expert, counts = _random_routing(num_rows, num_experts, "cuda", empty=())
    rows = torch.randn(num_rows, d_h, device="cuda")
    w1 = torch.randn(num_experts, d_h, d_e, device="cuda") / d_h**0.5
    w2 = torch.randn(num_experts, d_e, d_h, device="cuda") / d_e**0.5

    ref = experts_grouped_mm(rows, counts, w1, w2)  # fp32
    rb = rows.bfloat16()
    err_flex = (flex_experts(rb, expert, counts, w1, w2) - ref).norm() / ref.norm()
    err_gmm = (experts_grouped_mm(rb, counts, w1, w2).float() - ref).norm() / ref.norm()
    assert err_flex < 3 * err_gmm + 1e-3, f"bf16 rel. error flex {err_flex:.2e}, gmm {err_gmm:.2e}"


@cuda
def test_module_flex_matches_grouped_mm_on_gpu():
    m = MultiHeadLatentMoEMLP(
        512, 512, num_heads=4, expert_hidden_factor=2.0, with_residual=True, expert_backend="flex"
    ).cuda()  # d_h 64, d_e 128
    x = torch.randn(2, 300, 512, device="cuda")
    params = [m.w1, m.w2, m.router, m.w_in.weight]
    m(x).pow(2).sum().backward()
    grads = [p.grad.clone() for p in params]
    m.zero_grad()
    m.expert_backend = "grouped_mm"
    m(x).pow(2).sum().backward()
    for g, p in zip(grads, params, strict=True):
        torch.testing.assert_close(g, p.grad, rtol=2e-3, atol=2e-4)


@cuda
def test_forecasting_engine_bf16_checkpointed_on_gpu():
    cf = _encoder_cfg(ae_global_dim_embed=1024, fe_num_heads=8, attention_dtype="bf16")
    mode_cfg = OmegaConf.create({"forecast": {"policy": "fixed"}})
    fe = ForecastingEngine(cf, mode_cfg, num_healpix_cells=12).cuda().train()
    m = [b for b in fe.fe_blocks if isinstance(b, MultiHeadLatentMoEMLP)][0]
    x = torch.randn(2, 12 * 64, 1024, device="cuda", requires_grad=True)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        y = checkpoint(m, x, None, None, use_reentrant=False)
    y.float().sum().backward()
    assert torch.isfinite(x.grad).all()
    assert (m.take_token_counts().view(4, 8).sum(-1) == 2 * 12 * 64 * 2).all()
    x = torch.randn(2, 12, 1024, device="cuda")
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        assert fe(x, 0).shape == x.shape
