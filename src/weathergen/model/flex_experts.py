# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""
Expert MLPs computed as block-sparse attention with FlexAttention, so the expert hidden
activations [rows, d_e] are never stored (Cui et al. 2026, "Multi-Head LatentMoE", Sec. 3.4).

For rows u sorted by expert g, the expert output gelu(u W1_g) W2_g is a sum over the d_e hidden
units j of gelu(u . k_j) v_j with k_j the columns of W1_g and v_j the rows of W2_g: attention of
the query u over the keys/values of expert g only. With score_mod(s) = log(gelu(s) + c) the
softmax weights are (gelu(s_j) + c) / l, l = sum_j (gelu(s_j) + c), so

    gelu(u W1_g) W2_g = O' * l - c * sum_j v_j,

where O' is the attention output and l = exp(lse). c > max(-gelu) = 0.17 keeps the weights
positive; the paper uses c = 1, a smaller c makes the subtracted term (and its cancellation
error in bf16) smaller.

Each expert's rows are padded to a multiple of the 128-row block, so every query block sees
exactly the d_e / 128 key blocks of its expert and all blocks are full (no mask_mod). The
BlockMask is built on the GPU from the per-expert counts, without a host sync.
"""

import math

import torch
from torch.nn.attention.flex_attention import AuxRequest, BlockMask, flex_attention

BLOCK = 128
# weights (gelu(s) + OFFSET) / l must stay positive: gelu(s) >= -0.1700
OFFSET = 0.2

_compiled_flex = None


def _flex():
    global _compiled_flex
    if _compiled_flex is None:
        _compiled_flex = torch.compile(flex_attention, dynamic=False)
    return _compiled_flex


def _gelu_score_mod(score, b, h, q_idx, kv_idx):
    # exact (erf) GELU, as nn.GELU()
    gelu = 0.5 * score * (1.0 + torch.erf(score * 0.7071067811865476))
    return torch.log(gelu + OFFSET)


def padded_num_rows(num_rows: int, num_experts: int) -> int:
    """
    Static upper bound on the padded row count, rounded up to a coarse bucket (at most 1/16 of
    the size) so torch.compile sees few distinct shapes when the token count varies.
    """
    n = max(num_rows + num_experts * (BLOCK - 1), BLOCK)
    step = max(BLOCK, 2 ** (n.bit_length() - 4))
    return math.ceil(n / step) * step


def build_block_mask(counts, d_e: int, num_rows_padded: int):
    """
    Block mask in which query block i attends exactly to the key blocks of its expert.

    Args:
        counts: rows per expert [G], int.
        d_e: expert hidden size (keys per expert), a multiple of BLOCK.
        num_rows_padded: padded query length, a multiple of BLOCK.

    Returns:
        BlockMask, and the padded start row of each expert [G].
    """
    num_experts = counts.shape[0]
    kv_per_expert = d_e // BLOCK
    num_kv = num_experts * kv_per_expert
    num_q = num_rows_padded // BLOCK

    padded = (counts + BLOCK - 1) // BLOCK * BLOCK
    pad_end = torch.cumsum(padded, 0)
    q_start = torch.arange(num_q, device=counts.device) * BLOCK
    # expert of each query block; num_experts for the trailing blocks after the last expert
    expert = torch.searchsorted(pad_end, q_start, right=True)
    valid = expert < num_experts

    num_blocks = torch.where(valid, kv_per_expert, 0).to(torch.int32)
    # the expert's blocks first, then all others (ignored) so each row is a permutation
    first = expert.clamp_max(num_experts - 1) * kv_per_expert
    kv_idx = (first[:, None] + torch.arange(num_kv, device=counts.device)[None]) % num_kv
    kv_idx = kv_idx.to(torch.int32)[None, None]

    block_mask = BlockMask.from_kv_blocks(
        torch.zeros_like(num_blocks)[None, None],
        kv_idx,
        num_blocks[None, None],
        kv_idx,
        BLOCK_SIZE=BLOCK,
        seq_lengths=(num_rows_padded, num_experts * d_e),
    )
    return block_mask, pad_end - padded


def flex_experts(rows, expert, counts, w1, w2, kernel_options=None):
    """
    gelu(rows @ w1[expert]) @ w2[expert], row by row, without storing the hidden activations.

    Args:
        rows: inputs sorted by expert [P, d_h].
        expert: expert of each row, sorted [P].
        counts: rows per expert [G] (consistent with expert).
        w1: [G, d_h, d_e], d_e a multiple of 128.
        w2: [G, d_e, d_h].
        kernel_options: passed to flex_attention (e.g. smaller tiles for large d_h).

    Returns:
        [P, d_h] in float32.
    """
    num_experts, d_h, d_e = w1.shape
    assert d_e % BLOCK == 0, f"flex experts need d_e % {BLOCK} == 0, got {d_e}"
    num_rows = rows.shape[0]
    num_rows_padded = padded_num_rows(num_rows, num_experts)

    block_mask, pad_start = build_block_mask(counts, d_e, num_rows_padded)
    seg_start = torch.cumsum(counts, 0) - counts
    pos = torch.arange(num_rows, device=rows.device) - seg_start[expert] + pad_start[expert]

    q = rows.new_zeros(num_rows_padded, d_h).index_copy(0, pos, rows)
    k = w1.transpose(1, 2).reshape(num_experts * d_e, d_h).to(rows.dtype)
    v = w2.reshape(num_experts * d_e, d_h).to(rows.dtype)

    out, aux = _flex()(
        q[None, None],
        k[None, None],
        v[None, None],
        score_mod=_gelu_score_mod,
        block_mask=block_mask,
        scale=1.0,
        return_aux=AuxRequest(lse=True),
        kernel_options=kernel_options,
    )
    out = out[0, 0].index_select(0, pos).float()
    lse = aux.lse[0, 0].index_select(0, pos).float()
    v_sum = w2.float().sum(dim=1)  # [G, d_h]
    return out * lse.exp()[:, None] - OFFSET * v_sum.index_select(0, expert)
