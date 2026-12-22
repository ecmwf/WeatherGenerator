# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Attention dropout and deterministic mode of the torch attention backend."""

import pytest
import torch

from weathergen.model import attention


@pytest.fixture(autouse=True)
def torch_backend():
    attention.set_attention_backend("torch")
    yield
    attention.set_attention_backend("auto")


def _skip_without(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a GPU")


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_dense_block_applies_dropout_only_in_training(device):
    _skip_without(device)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    torch.manual_seed(0)
    block = attention.MultiSelfAttentionHead(
        64, 4, dropout_rate=0.5, attention_dtype=dtype, with_residual=False
    ).to(device)
    x = torch.randn(2, 128, 64, device=device)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        assert not torch.equal(block(x), block(x))
        block.eval()
        assert torch.equal(block(x), block(x))


def test_varlen_backward_is_deterministic(monkeypatch):
    """Repeated backward passes are bitwise identical under use_deterministic_algorithms."""
    _skip_without("cuda")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(0)
    # cuDNN's backward varies between runs only for sequences of several hundred tokens or more
    lens = torch.randint(500, 3000, (20,))
    cu = torch.cat([torch.zeros(1), lens.cumsum(0)]).to("cuda", torch.int32)
    q, k, v, g = (
        torch.randn(int(lens.sum()), 4, 32, device="cuda", dtype=torch.bfloat16) for _ in range(4)
    )
    max_len = int(lens.max())

    def grads():
        inputs = [t.clone().requires_grad_() for t in (q, k, v)]
        attention.varlen_attention(*inputs, cu, cu, max_len, max_len).backward(g)
        return [t.grad for t in inputs]

    was_deterministic = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        first = grads()
        for _ in range(5):
            assert all(torch.equal(a, b) for a, b in zip(first, grads(), strict=True))
    finally:
        torch.use_deterministic_algorithms(was_deterministic)
