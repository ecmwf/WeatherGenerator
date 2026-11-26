# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Guards of the attention FLOP counter (utils/scaling.py). Runs on CPU."""

import pytest
import torch


def test_attention_flop_counter_guards(monkeypatch):
    """flex modules whose function is not found, and attention modules without counted calls, fail
    loudly."""
    pytest.importorskip("flash_attn")
    from weathergen.model import attention as att_mod
    from weathergen.utils.scaling import AttentionFlopCounter, measure_train_flops_from_forward

    class FlexModule(att_mod.MultiSelfAttentionHeadLocal):
        def __init__(self, with_fn):
            torch.nn.Module.__init__(self)
            if with_fn:
                self.flex_attention = lambda q, k, v, **kw: q

    with AttentionFlopCounter(FlexModule(True)) as c:
        assert c.num_counted_modules == 1
    with pytest.raises(AssertionError, match="flex attention modules"):
        with AttentionFlopCounter(FlexModule(False)):
            pass

    # a model with a flash attention module that is not called in the step
    class FlashModule(att_mod.MultiSelfAttentionHead):
        def __init__(self):
            torch.nn.Module.__init__(self)

    with pytest.raises(AssertionError, match="no attention call was counted"):
        with measure_train_flops_from_forward(FlashModule()):
            pass
    # without attention modules nothing is required
    with measure_train_flops_from_forward(torch.nn.Linear(2, 2)) as result:
        pass
    assert result["attn_calls"] == {}


def test_flex_block_mask_sparsity_semantics():
    """BlockMask.sparsity() is the percentage (0-100) of blocks that are not computed, as assumed
    by the FLOP counter (density = 1 - sparsity / 100)."""
    from torch.nn.attention.flex_attention import create_block_mask

    def causal(b, h, q, k):
        return q >= k

    def full(b, h, q, k):
        return q >= 0

    n = 256  # 2 x 2 blocks of 128; the causal mask computes 3 of them
    sparse = create_block_mask(causal, None, None, n, n, device="cpu")
    dense = create_block_mask(full, None, None, n, n, device="cpu")
    assert float(dense.sparsity()) == pytest.approx(0.0)
    assert float(sparse.sparsity()) == pytest.approx(25.0)
