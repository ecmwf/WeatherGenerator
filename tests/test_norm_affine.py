# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""`norm_affine` is a construction option of every norm (no learnable gain/bias if False).

With norm_affine True the parameters are those of a model without the option: LayerNorm / RMSNorm
with gain (and bias).
"""

import pytest
import torch

from weathergen.model.layers import MLP
from weathergen.model.norms import RMSNorm

DIM, HEADS = 64, 4


def _norm_params(model):
    norms = (torch.nn.LayerNorm, RMSNorm)
    return {
        f"{n}.{p}"
        for n, m in model.named_modules()
        if isinstance(m, norms)
        for p, _ in m.named_parameters(recurse=False)
    }


def _parts(norm_affine, norm_type="LayerNorm", qk_norm_type="RMSNorm"):
    pytest.importorskip("flash_attn")  # attention.py imports it at module level
    from weathergen.model import attention as A

    att = A.MultiSelfAttentionHead(
        DIM,
        HEADS,
        dropout_rate=0.0,
        norm_type=norm_type,
        qk_norm_type=qk_norm_type,
        norm_affine=norm_affine,
    )
    mlp = MLP(DIM, DIM, with_residual=True, norm_type=norm_type, norm_affine=norm_affine)
    return torch.nn.ModuleDict({"att": att, "mlp": mlp})


def test_affine_true_keeps_norm_parameters():
    model = _parts(True, norm_type="RMSNorm")
    # the pre-norm of the attention and MLP and the QK norms have a gain
    assert _norm_params(model) >= {
        "att.lnorm.weight",
        "att.lnorm_q.weight",
        "att.lnorm_k.weight",
        "mlp.layers.0.weight",
    }
    ln_mlp = _parts(True, norm_type="LayerNorm")["mlp"]
    assert _norm_params(ln_mlp) == {"layers.0.weight", "layers.0.bias"}


@pytest.mark.parametrize("norm_type", ["LayerNorm", "RMSNorm"])
def test_affine_false_no_parameter_belongs_to_a_norm(norm_type):
    on, off = _parts(True, norm_type), _parts(False, norm_type)
    assert _norm_params(on)
    assert _norm_params(off) == set()
    # the other parameters are identical
    assert set(on.state_dict()) - set(off.state_dict()) == _norm_params(on) - _norm_params(off)
    assert set(off.state_dict()) < set(on.state_dict())


def test_rmsnorm_without_weight_resets_and_runs():
    norm = RMSNorm(8, elementwise_affine=False)
    assert list(norm.parameters()) == []
    norm.reset_parameters()
    x = torch.randn(3, 8)
    torch.testing.assert_close(norm(x), x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + norm.eps))


def test_rmsnorm_default_unchanged():
    norm = RMSNorm(8)
    assert torch.equal(norm.weight, torch.ones(8))


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="flash attention needs CUDA")


@cuda
def test_no_affine_attention_forward_backward():
    model = _parts(False).cuda().to(torch.bfloat16)
    x = torch.randn(2, 32, DIM, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = model["mlp"](model["att"](x))
    y.float().pow(2).mean().backward()
    assert torch.isfinite(x.grad).all()
