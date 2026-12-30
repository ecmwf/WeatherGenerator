"""Tests of the attention backend setting that run without a GPU."""

import pytest
import torch

from weathergen.model import attention


@pytest.fixture(autouse=True)
def reset_backend():
    """Each test starts from the default request and restores it afterwards."""
    attention.set_attention_backend("auto")
    yield
    attention.set_attention_backend("auto")


def test_unknown_backend_is_rejected():
    with pytest.raises(ValueError, match="attention_backend must be one of"):
        attention.set_attention_backend("fa2")


def test_auto_resolves_to_torch_on_cpu():
    assert attention.attention_backend(torch.device("cpu")) == "torch"


def test_dense_attention_matches_softmax_attention():
    """Layout (batch, seq, heads, head dim), as the dense flash attention blocks pass it."""
    q, k, v = (torch.randn(2, 33, 4, 16) for _ in range(3))
    probs = torch.softmax(torch.einsum("bqhd,bkhd->bhqk", q, k) / 16**0.5, dim=-1)
    expected = torch.einsum("bhqk,bkhd->bqhd", probs, v)
    torch.testing.assert_close(attention.dense_attention(q, k, v), expected)


def test_torch_backend_rejects_softcap():
    q = torch.randn(1, 8, 2, 16)
    with pytest.raises(ValueError, match="softcap"):
        attention.dense_attention(q, q, q, softcap=30.0)


def test_varlen_attention_needs_cuda():
    q = torch.randn(8, 2, 16)
    cu = torch.tensor([0, 8], dtype=torch.int32)
    with pytest.raises(NotImplementedError, match="CUDA GPU"):
        attention.varlen_attention(q, q, q, cu, cu, 8, 8)
