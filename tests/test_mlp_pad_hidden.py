# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""mlp_pad_hidden: False is the old code path, True keeps parameters and gives the same results
up to rounding."""

from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from weathergen.common.config import load_streams
from weathergen.model.layers import MLP
from weathergen.model.model import Model
from weathergen.model.norms import AdaLayerNorm

CONFIG_DIR = Path(__file__).parents[1] / "config"


def _mlp(mlp_type="swiglu", dim_aux=None, num_layers=2, bias=True):
    torch.manual_seed(0)
    # dim 48, hidden factor 3.5: swiglu hidden int(2 * 168 / 3) = 112, padded by 16 to 128
    mlp = MLP(
        48,
        48,
        num_layers=num_layers,
        hidden_factor=3.5,
        with_residual=True,
        mlp_type=mlp_type,
        dim_aux=dim_aux,
    )
    if not bias:
        for layer in mlp.layers:
            if isinstance(layer, torch.nn.Linear):
                layer.bias = None
    # random last projection of AdaLayerNorm (zero init) so conditioning is used
    for module in mlp.modules():
        if isinstance(module, AdaLayerNorm):
            torch.nn.init.normal_(module.embed_aux[-1].weight)
    return mlp.eval()


def test_mlp_pad_hidden_dropout_same_on_average():
    # dropout in training: masks differ from the unpadded path (wider tensor), but the mean over
    # many draws of output and gradients is the eval result for both paths
    torch.manual_seed(0)
    mlp = MLP(48, 48, hidden_factor=3.5, with_residual=False, mlp_type="swiglu", dropout_rate=0.3)
    assert mlp.hidden_pad == 16
    x = torch.randn(4, 48)
    out_eval = mlp.eval()(x)
    out_eval.sum().backward()
    grads_eval = {n: p.grad.clone() for n, p in mlp.named_parameters()}
    mlp.train()
    for pad in (False, True):
        mlp.pad_hidden = pad
        mlp.zero_grad()
        # many draws at once: every row of the repeated batch gets its own dropout mask
        num = 4000
        out_mean = mlp(x.repeat(num, 1)).unflatten(0, (num, -1)).mean(0)
        out_mean.sum().backward()
        atol = 0.03 * out_eval.abs().max().item()
        torch.testing.assert_close(out_mean, out_eval, rtol=0.0, atol=atol)
        for n, p in mlp.named_parameters():
            atol = 0.05 * grads_eval[n].abs().max().item()
            torch.testing.assert_close(p.grad, grads_eval[n], rtol=0.0, atol=atol)


def _reference_forward(mlp, x, ada_ln_aux=None):
    """MLP forward as on develop before mlp_pad_hidden (not DIT)"""
    x_in = x
    for layer in mlp.layers:
        x = layer(x, ada_ln_aux) if isinstance(layer, AdaLayerNorm) else layer(x)
    return x_in + x


@pytest.mark.parametrize("mlp_type", ["swiglu", "mlp"])
def test_mlp_pad_hidden_off_is_old_path(mlp_type):
    mlp = _mlp(mlp_type)
    assert not mlp.pad_hidden
    x = torch.randn(7, 48)
    assert torch.equal(mlp(x), _reference_forward(mlp, x))


@pytest.mark.parametrize(
    "dim_aux,num_layers,bias", [(None, 2, True), (6, 2, True), (None, 3, True), (None, 2, False)]
)
def test_mlp_pad_hidden_same_output(dim_aux, num_layers, bias):
    mlp = _mlp(dim_aux=dim_aux, num_layers=num_layers, bias=bias)
    assert mlp.hidden_pad == 16
    x = torch.randn(3, 11, 48)
    aux = torch.randn(3, 11, dim_aux) if dim_aux else None
    out_ref = mlp(x, ada_ln_aux=aux)
    mlp.pad_hidden = True
    out_pad = mlp(x, ada_ln_aux=aux)
    torch.testing.assert_close(out_pad, out_ref, rtol=1e-6, atol=1e-6)


def test_mlp_pad_hidden_gradients_match():
    mlp = _mlp()
    x = torch.randn(5, 48)
    mlp(x).square().sum().backward()
    grads_ref = {n: p.grad.clone() for n, p in mlp.named_parameters()}
    mlp.zero_grad()
    mlp.pad_hidden = True
    mlp(x).square().sum().backward()
    for n, p in mlp.named_parameters():
        assert p.grad.shape == grads_ref[n].shape
        torch.testing.assert_close(p.grad, grads_ref[n], rtol=1e-5, atol=1e-6)


def test_mlp_pad_hidden_no_effect_when_aligned_or_plain_mlp():
    # hidden 128 needs no padding, plain mlp is never padded
    mlp = MLP(48, 48, hidden_factor=4, mlp_type="swiglu", with_residual=True).eval()
    assert mlp.hidden_pad == 0
    plain = _mlp("mlp")
    x = torch.randn(4, 48)
    for module in (mlp, plain):
        out_ref = module(x)
        module.pad_hidden = True
        assert torch.equal(module(x), out_ref)


def test_mlp_pad_hidden_checkpoint_compatible():
    off = _mlp()
    on = _mlp()
    on.pad_hidden = True
    sd_off, sd_on = off.state_dict(), on.state_dict()
    assert list(sd_off) == list(sd_on)
    assert all(sd_off[k].shape == sd_on[k].shape for k in sd_off)
    # load both ways, strict
    torch.manual_seed(1)
    for p in off.parameters():
        p.data.normal_()
    on.load_state_dict(off.state_dict(), strict=True)
    x = torch.randn(4, 48)
    torch.testing.assert_close(on(x), off(x), rtol=1e-6, atol=1e-6)
    off.load_state_dict(on.state_dict(), strict=True)


@pytest.mark.parametrize("mlp_pad_hidden", [False, True])
def test_model_create_sets_pad_hidden(mlp_pad_hidden):
    cf = OmegaConf.load(CONFIG_DIR / "default_config.yml")
    cf.streams = load_streams(CONFIG_DIR / "streams" / "era5_1deg")
    cf.mlp_type = "swiglu"
    cf.mlp_pad_hidden = mlp_pad_hidden
    # meta device: modules only, no memory for the weights
    with torch.device("meta"):
        model = Model(cf, [100], [80], [20]).create()
    mlps = [m for m in model.modules() if isinstance(m, MLP)]
    assert len(mlps) > 0
    assert all(m.pad_hidden == mlp_pad_hidden for m in mlps)
