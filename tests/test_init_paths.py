# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Model.reset_parameters (FSDP path: meta -> to_empty -> reset_parameters) reproduces the init
of plain construction for every parameter. Tiny model on CPU."""

import math

import pytest
import torch
from test_mup_scaling import DATASET_SIZES, _cfg

pytest.importorskip("flash_attn")  # weathergen.model imports it at module level

from weathergen.model.model import Model  # noqa: E402


def _reset_path(cf):
    with torch.device("meta"):
        model = Model(cf, *DATASET_SIZES).create()
    model.to_empty(device="cpu")
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(math.nan)
    model.reset_parameters()
    return model


@pytest.mark.parametrize("s", [1.0, 2.0])
@pytest.mark.parametrize("parametrization", ["sp", "mup"])
def test_reset_parameters_matches_construction(s, parametrization):
    cf = _cfg(s, training_config={"optimizer": {"parametrization": parametrization}})
    torch.manual_seed(0)
    plain = Model(cf, *DATASET_SIZES).create()
    torch.manual_seed(1)
    reset = _reset_path(cf)

    reset_params = dict(reset.named_parameters())
    for name, p in plain.named_parameters():
        q = reset_params[name].detach()
        p = p.detach()
        assert not torch.isnan(q).any(), f"{name} not initialised by reset_parameters"
        if p.numel() == 1 or float(p.std()) == 0.0:
            assert torch.equal(p, q), name  # zeros and constants are identical
        elif p.numel() >= 256:
            # same init distribution: mean, std and range
            assert float(q.std()) == pytest.approx(float(p.std()), rel=0.25), name
            assert abs(float(q.mean() - p.mean())) < 0.25 * float(p.std()), name
            assert float(q.abs().max()) <= 1.5 * float(p.abs().max()), name
    # buffers are not touched by reset_parameters
    assert [n for n, _ in plain.named_buffers()] == []
