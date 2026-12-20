# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""attention_cudnn: off is the old code path, on keeps parameters and gives the same
results up to rounding. CPU tests, GPU parts skipped without CUDA."""

import pytest
import torch

import weathergen.model.attention as attention
from weathergen.model.attention import (
    MultiSelfAttentionHead,
    MultiSelfAttentionHeadVarlen,
    _use_cudnn,
)
from weathergen.model.model_interface import set_speed_options

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_use_cudnn_only_for_supported_calls():
    att = MultiSelfAttentionHead(64, num_heads=4)
    q16 = torch.zeros(1, 8, 4, 16, dtype=torch.bfloat16)
    q32 = q16.float()
    assert not _use_cudnn(att, q16, 0.0)  # attention_cudnn off
    att.attention_cudnn = True
    assert _use_cudnn(att, q16, 0.0)
    assert not _use_cudnn(att, q32, 0.0)  # fp32
    assert not _use_cudnn(att, q16, 0.1)  # dropout
    att.softcap = 30.0
    assert not _use_cudnn(att, q16, 0.0)  # softcap


def test_attention_cudnn_dropout_warns_once(caplog):
    # dropout in training: flash_attn is used, with one warning for all calls
    attention._warn_cudnn_dropout.cache_clear()
    att = MultiSelfAttentionHead(64, num_heads=4)
    att.attention_cudnn = True
    q16 = torch.zeros(1, 8, 4, 16, dtype=torch.bfloat16)
    with caplog.at_level("WARNING", logger="weathergen.model.attention"):
        assert not _use_cudnn(att, q16, 0.1)
        assert not _use_cudnn(att, q16, 0.1)
    assert sum("dropout" in r.getMessage() for r in caplog.records) == 1


class _Holder(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        for name, module in kwargs.items():
            self.add_module(name, module)


def test_set_speed_options_targets():
    def att():
        return MultiSelfAttentionHead(64, num_heads=4)

    def att_varlen():
        return MultiSelfAttentionHeadVarlen(64, num_heads=4)

    model = _Holder(
        encoder=_Holder(
            ae_global_engine=_Holder(blocks=torch.nn.ModuleList([att()])),
            ae_aggregation_engine=_Holder(blocks=torch.nn.ModuleList([att_varlen()])),
            ae_local_engine=_Holder(blocks=torch.nn.ModuleList([att_varlen()])),
        ),
        forecast_engine=_Holder(net=_Holder(blocks=torch.nn.ModuleList([att()]))),
        latent_heads=_Holder(blocks=torch.nn.ModuleList([att()])),
    )
    set_speed_options(model)
    assert not any(
        m.attention_cudnn
        for m in model.modules()
        if isinstance(m, MultiSelfAttentionHead | MultiSelfAttentionHeadVarlen)
    )

    set_speed_options(model, attention_cudnn=True)
    cudnn = {
        name: m.attention_cudnn
        for name, m in model.named_modules()
        if isinstance(m, MultiSelfAttentionHead | MultiSelfAttentionHeadVarlen)
    }
    assert cudnn == {
        "encoder.ae_global_engine.blocks.0": True,
        "encoder.ae_aggregation_engine.blocks.0": True,
        "encoder.ae_local_engine.blocks.0": False,
        "forecast_engine.net.blocks.0": True,
        "latent_heads.blocks.0": False,
    }


def _attention_pair(cls, dim, heads):
    torch.manual_seed(0)
    att = cls(dim, num_heads=heads, with_residual=True).cuda().eval()
    return att


@requires_cuda
@pytest.mark.parametrize("cls", [MultiSelfAttentionHead, MultiSelfAttentionHeadVarlen])
def test_attention_cudnn_close_to_flash(cls):
    pytest.importorskip("flash_attn")
    dim, heads, seq = 256, 4, 1000
    att = _attention_pair(cls, dim, heads)
    torch.manual_seed(1)
    if cls is MultiSelfAttentionHead:
        x = torch.randn(2, seq, dim, device="cuda")
        kwargs = {}
    else:
        x = torch.randn(seq, dim, device="cuda")
        # one sequence over all rows, leading 0 as in the aggregation engine
        kwargs = {"x_lens": torch.tensor([0, seq], device="cuda", dtype=torch.int32)}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out_off = att(x, **kwargs)
        att.attention_cudnn = True
        out_on = att(x, **kwargs)
        att.attention_cudnn = False
        out_off2 = att(x, **kwargs)
    # off path is deterministic and unchanged by having switched attention_cudnn on and off
    assert torch.equal(out_off, out_off2)
    # bf16: compare the attention part only (residual x is the same in both)
    diff = (out_on.float() - out_off.float()).abs().max().item()
    scale = (out_off.float() - x).abs().max().item()
    assert diff <= 2e-2 * scale, (diff, scale)


@requires_cuda
def test_attention_cudnn_varlen_multi_sequence_uses_flash():
    pytest.importorskip("flash_attn")
    att = _attention_pair(MultiSelfAttentionHeadVarlen, 256, 4)
    x = torch.randn(300, 256, device="cuda")
    x_lens = torch.tensor([0, 100, 200], device="cuda", dtype=torch.int32)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out_off = att(x, x_lens=x_lens)
        att.attention_cudnn = True
        out_on = att(x, x_lens=x_lens)
    # more than one sequence: flash varlen path in both, bitwise equal
    assert torch.equal(out_on, out_off)
