# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Multi-Head LatentMoE MLP (Cui et al. 2026, arXiv 2602.04870)."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from weathergen.model.flex_experts import BLOCK, flex_experts
from weathergen.model.moe import MoEBase
from weathergen.model.norms import AdaLayerNorm, RMSNorm


def experts_reference(rows, expert, w1, w2):
    """Slow ground truth: every expert on every row, masked. [P, d_h] in float32."""
    out = torch.zeros(rows.shape[0], w2.shape[-1], device=rows.device)
    for g in range(w1.shape[0]):
        y = F.gelu(rows.float() @ w1[g].float()) @ w2[g].float()
        out = out + (expert == g).unsqueeze(-1) * y
    return out


def experts_grouped_mm(rows, counts, w1, w2):
    """All experts with two grouped matmuls, stores the hidden activations [P, d_e]."""
    offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
    h = F.gelu(torch._grouped_mm(rows, w1.to(rows.dtype), offs=offs))
    return torch._grouped_mm(h, w2.to(rows.dtype), offs=offs)


class _GatherRows(torch.autograd.Function):
    """
    src.index_select(0, order // k) where order is a permutation of range(len(src) * k), so every
    row of src is copied k times. The backward gathers through the inverse permutation and sums the
    k copies, instead of index_select's atomic index_add.
    """

    @staticmethod
    def forward(ctx, src, order, inverse, k):
        ctx.save_for_backward(inverse)
        ctx.k = k
        return src.index_select(0, order // k)

    @staticmethod
    def backward(ctx, grad):
        (inverse,) = ctx.saved_tensors
        grad = grad.index_select(0, inverse)
        return grad.view(-1, ctx.k, grad.shape[-1]).sum(dim=1), None, None, None


def _flex_supported(rows, d_h, d_e):
    return rows.is_cuda and d_e % BLOCK == 0 and 16 <= d_h <= 256 and d_h & (d_h - 1) == 0


class MultiHeadLatentMoEMLP(MoEBase):
    """
    Multi-Head LatentMoE MLP with an optional shared expert, same call signature as MLP.

    z = W_in x is split into num_heads sub-tokens of size d_h = latent_factor * dim_in / num_heads.
    Each head is an independent MoE: its own router picks top_k of its num_experts experts
    gelu(u W1) W2 (hidden size d_e = expert_hidden_factor * d_h, no biases), weighted by the
    softmax of the selected router logits. The head outputs are concatenated and projected back
    with W_out; a dense shared expert (hidden shared_hidden_factor * dim_in) on the full token is
    added. The routing bias [num_heads, num_experts] only changes which experts are picked; it is
    set by update_moe_routing_biases (sign steps or Exact Quantile Balancing, both on the logits).

    Dropout acts on the concatenated head outputs (the flex backend never forms the expert
    hidden activations) and inside the shared expert.

    Expert backends: "flex" (FlexAttention, hidden activations never stored, see flex_experts),
    "grouped_mm" (torch._grouped_mm), "reference" (slow loop, tests only), "auto" (flex on GPU
    when the shapes allow it, else grouped_mm). On GH200 with torch 2.9.1, flex saves ~40 % peak
    memory per block but is 3-8x slower than grouped_mm in fwd+bwd (scripts/bench_mh_moe.py).
    """

    def __init__(
        self,
        dim_in,
        dim_out,
        num_heads=4,
        num_experts=8,
        top_k=2,
        latent_factor=0.5,
        expert_hidden_factor=8.0,
        shared_hidden_factor=0.5,
        bias_update="eqb",
        expert_backend="auto",
        pre_layer_norm=True,
        dropout_rate=0.0,
        with_residual=False,
        norm_type="LayerNorm",
        dim_aux=None,
        norm_eps=1e-5,
        kernel_options=None,
        name: str | None = None,
    ):
        super().__init__()

        if name is not None:
            self.name = name

        dim_latent = int(dim_in * latent_factor)
        assert dim_latent % num_heads == 0, "latent dim must be divisible by num_heads"
        assert 1 <= top_k <= num_experts, "top_k must be in [1, num_experts]"
        if bias_update not in {"sign", "eqb"}:
            raise ValueError(f"Unsupported bias_update: {bias_update}")
        assert bias_update != "eqb" or top_k < num_experts, "eqb needs top_k < num_experts"
        if expert_backend not in {"auto", "flex", "grouped_mm", "reference"}:
            raise ValueError(f"Unsupported expert_backend: {expert_backend}")
        assert not with_residual or dim_in == dim_out, "residual requires dim_in == dim_out"

        self.num_heads = num_heads
        self.num_experts = num_experts
        self.top_k = top_k
        self.bias_update = bias_update
        self.expert_backend = expert_backend
        self.kernel_options = kernel_options
        self.with_residual = with_residual
        self.with_aux = dim_aux is not None
        self.dim_head = dim_latent // num_heads
        self.dim_expert = int(self.dim_head * expert_hidden_factor)

        self.norm = None
        if pre_layer_norm:
            norm = nn.LayerNorm if norm_type == "LayerNorm" else RMSNorm
            self.norm = (
                norm(dim_in, eps=norm_eps)
                if dim_aux is None
                else AdaLayerNorm(dim_in, dim_aux, norm_eps=norm_eps)
            )

        self.w_in = nn.Linear(dim_in, dim_latent, bias=False)
        self.router = nn.Parameter(torch.empty(num_heads, self.dim_head, num_experts))
        # frozen parameter (not a buffer) so checkpoints, FSDP and EMA handle it like other weights
        self.routing_bias = nn.Parameter(torch.zeros(num_heads, num_experts), requires_grad=False)
        self.w1 = nn.Parameter(torch.empty(num_heads, num_experts, self.dim_head, self.dim_expert))
        self.w2 = nn.Parameter(torch.empty(num_heads, num_experts, self.dim_expert, self.dim_head))
        self.w_out = nn.Linear(dim_latent, dim_out, bias=False)
        self.dropout = nn.Dropout(p=dropout_rate)

        self.shared = None
        dim_shared = int(dim_in * shared_hidden_factor)
        if dim_shared > 0:
            self.shared = nn.Sequential(
                nn.Linear(dim_in, dim_shared),
                nn.GELU(),
                nn.Dropout(p=dropout_rate),
                nn.Linear(dim_shared, dim_out),
            )

        self._init_balancing_state()
        self.reset_parameters()

    def reset_parameters(self):
        """Init like nn.Linear (uniform, bound 1/sqrt(fan_in)), zero routing bias."""
        self.w_in.reset_parameters()
        self.w_out.reset_parameters()
        if self.shared is not None:
            for m in self.shared:
                if isinstance(m, nn.Linear):
                    m.reset_parameters()
        for w, fan_in in ((self.router, self.dim_head), (self.w1, self.dim_head)):
            nn.init.uniform_(w, -1.0 / math.sqrt(fan_in), 1.0 / math.sqrt(fan_in))
        bound = 1.0 / math.sqrt(self.dim_expert)
        nn.init.uniform_(self.w2, -bound, bound)
        with torch.no_grad():
            self.routing_bias.zero_()
        self._init_balancing_state()

    def init_experts_normal(self, std):
        """
        Small init of the forecasting engine: experts and router from N(0, std). Called after the
        engine's nn.Linear init has set W_in, W_out and the shared expert to N(0, std); W_in is
        reset to the default init so the sub-tokens (and routing) stay O(1).
        """
        for p in (self.router, self.w1, self.w2):
            nn.init.normal_(p, mean=0.0, std=std)
        self.w_in.reset_parameters()

    def route(self, z):
        """
        Pick the top_k experts per head and token.

        Args:
            z: sub-tokens [num_tokens, num_heads, d_h].

        Returns:
            Expert indices within each head and gates, both [num_tokens, num_heads, top_k].
        """
        # route in fp32 for stability
        with torch.autocast(device_type=z.device.type, enabled=False):
            # one matmul with the block-diagonal router [N_h d_h, N_h N_e]; a batched einsum over
            # the heads runs as a slow non-tensor-core kernel with only N_e = 8 output columns
            router = torch.block_diag(*self.router.float().unbind(0))
            logits = (z.reshape(z.shape[0], -1).float() @ router).view(*z.shape[:2], -1)
            k = self.top_k + (self.bias_update == "eqb")
            biased, idx = torch.topk(logits + self.routing_bias.float(), k, dim=-1)
            expert_idx = idx[..., : self.top_k]
            if self.bias_update == "eqb" and self._is_counting():
                # the (top_k + 1)th largest biased logit gives the EQB token bias
                token_bias = -biased[..., self.top_k :]
                adjusted = (logits + token_bias).detach().bfloat16()
                self.adjusted_logits.append(adjusted.reshape(z.shape[0], -1))
            gates = torch.softmax(logits.gather(-1, expert_idx), dim=-1)
        return expert_idx, gates

    def _run_experts(self, rows, expert, counts):
        num_groups = self.num_heads * self.num_experts
        w1 = self.w1.reshape(num_groups, self.dim_head, self.dim_expert)
        w2 = self.w2.reshape(num_groups, self.dim_expert, self.dim_head)
        backend = self.expert_backend
        if backend == "auto":
            flex_ok = _flex_supported(rows, self.dim_head, self.dim_expert)
            backend = "flex" if flex_ok else "grouped_mm"
        if backend == "flex":
            return flex_experts(rows, expert, counts, w1, w2, self.kernel_options)
        if backend == "grouped_mm":
            return experts_grouped_mm(rows, counts, w1, w2)
        return experts_reference(rows, expert, w1, w2)

    def forward(self, *args):
        # FSDP skips its input cast when activation checkpointing recomputes this block,
        # so cast here or tokens near a tie can switch experts in the recompute
        x = x_in = args[0].to(self.w1.dtype)
        aux = args[-1]

        if self.norm is not None:
            x = self.norm(x, aux) if self.with_aux else self.norm(x)

        shape = x.shape
        x = x.reshape(-1, shape[-1])
        num_tokens = x.shape[0]

        z = self.w_in(x).reshape(num_tokens, self.num_heads, self.dim_head)
        expert_idx, gates = self.route(z)

        # global expert id head * num_experts + expert; sort (sub-token, expert) pairs by it
        head_offset = torch.arange(self.num_heads, device=x.device) * self.num_experts
        expert = (expert_idx + head_offset[:, None]).flatten()
        order = torch.argsort(expert, stable=True)
        expert = expert[order]
        counts = torch.zeros(
            self.num_heads * self.num_experts, dtype=torch.long, device=x.device
        ).scatter_add_(0, expert, torch.ones_like(expert))  # not bincount, which syncs
        self._count_tokens(counts)

        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(order.numel(), device=x.device)

        # sort, with gathers (not atomic index_add) in both directions of the backward
        z_flat = z.reshape(num_tokens * self.num_heads, self.dim_head)
        rows = _GatherRows.apply(z_flat, order, inverse, self.top_k)
        y_sorted = self._run_experts(rows, expert, counts).to(z.dtype)

        # unsort (a permutation, so the same gather trick with k = 1), then gate-weighted sum
        y = _GatherRows.apply(y_sorted, inverse, order, 1)
        y = y.reshape(num_tokens, self.num_heads, self.top_k, -1)
        y = (y * gates.unsqueeze(-1).to(y.dtype)).sum(dim=2)
        y = self.w_out(self.dropout(y.reshape(num_tokens, -1)))
        if self.shared is not None:
            y = y + self.shared(x).to(y.dtype)
        y = y.reshape(*shape[:-1], -1)

        if self.with_residual:
            y = x_in + y

        return y
