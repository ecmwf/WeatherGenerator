# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import math

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import DTensor, distribute_tensor

from weathergen.model.norms import AdaLayerNorm, RMSNorm


class MoEBase(nn.Module):
    """
    Routing-bias and load-counting state shared by the MoE MLPs, used by update_moe_routing_biases.

    Subclasses set num_heads (independent routers, 1 for MoEMLP), num_experts (per head), top_k
    (per head), bias_update, and a frozen routing_bias Parameter [num_heads * num_experts] or
    [num_heads, num_experts]. Counts and EQB logits are kept flat over (head, expert).
    """

    num_heads = 1

    def _init_balancing_state(self):
        # tokens per expert since the last bias update (plain attribute, so not saved or synced)
        self.tokens_per_expert = None
        # eqb: token-bias adjusted logits [num_tokens, num_heads * num_experts] in bf16
        self.adjusted_logits = []

    def _is_counting(self):
        # count only in training, and skip the recompute of activation checkpointing in backward
        return self.training and torch._C._current_graph_task_id() == -1

    def _count_tokens(self, counts):
        if not self._is_counting():
            return
        counts = counts.detach()
        if self.tokens_per_expert is None:
            self.tokens_per_expert = counts
        else:
            self.tokens_per_expert = self.tokens_per_expert + counts

    def take_token_counts(self):
        """Return the tokens per (head, expert) since the last call, flat, and reset the count."""
        counts = self.tokens_per_expert
        self.tokens_per_expert = None
        if counts is None:
            counts = torch.zeros(
                self.num_heads * self.num_experts, dtype=torch.long, device=self.routing_bias.device
            )
        return counts.flatten()

    @torch.no_grad()
    def add_to_routing_bias(self, delta):
        """Add delta (any shape with the bias's numel) to the routing bias, also under FSDP."""
        bias = self.routing_bias
        delta = delta.reshape(bias.shape)
        if isinstance(bias, DTensor):
            delta = distribute_tensor(
                delta.to(bias.dtype), bias.device_mesh, bias.placements, src_data_rank=None
            )
        bias.add_(delta)


class MoEMLP(MoEBase):
    """
    Mixture-of-experts version of MLP, with the same call signature.

    Each token goes to its top_k of num_experts small MLPs (sigmoid router as in DeepSeek-V3),
    no tokens are dropped. The routing bias only changes which experts are picked and is set by
    update_moe_routing_biases() to keep the experts evenly used, either with fixed-size steps
    (bias_update "sign", DeepSeek-V3, bias added to the sigmoid scores) or by Exact Quantile
    Balancing (bias_update "eqb", Kolibri / Neitemeier et al. 2026, bias added to the logits).

    Optionally, num_shared_experts experts of the same size are applied to every token, as one
    dense MLP of hidden size num_shared_experts * dim_hidden (DeepSeekMoE). Many small experts
    (fine-grained MoE) only need a small hidden_factor and a larger num_experts / top_k.
    Active hidden size per token: (top_k + num_shared_experts) * hidden_factor * dim_in.
    """

    def __init__(
        self,
        dim_in,
        dim_out,
        num_experts=8,
        top_k=2,
        hidden_factor=1.0,
        num_shared_experts=0,
        bias_update="sign",
        pre_layer_norm=True,
        dropout_rate=0.0,
        nonlin=nn.GELU,
        with_residual=False,
        norm_type="LayerNorm",
        dim_aux=None,
        norm_eps=1e-5,
        name: str | None = None,
    ):
        super().__init__()

        if name is not None:
            self.name = name

        assert 1 <= top_k <= num_experts, "top_k must be in [1, num_experts]"
        if bias_update not in {"sign", "eqb"}:
            raise ValueError(f"Unsupported bias_update: {bias_update}")
        assert bias_update != "eqb" or top_k < num_experts, "eqb needs top_k < num_experts"
        assert not with_residual or dim_in == dim_out, "residual requires dim_in == dim_out"

        self.num_experts = num_experts
        self.top_k = top_k
        self.bias_update = bias_update
        self.with_residual = with_residual
        self.with_aux = dim_aux is not None
        dim_hidden = int(dim_in * hidden_factor)

        self.norm = None
        if pre_layer_norm:
            norm = nn.LayerNorm if norm_type == "LayerNorm" else RMSNorm
            self.norm = (
                norm(dim_in, eps=norm_eps)
                if dim_aux is None
                else AdaLayerNorm(dim_in, dim_aux, norm_eps=norm_eps)
            )

        self.router = nn.Linear(dim_in, num_experts, bias=False)
        # frozen parameter (not a buffer) so checkpoints, FSDP and EMA handle it like other weights
        self.routing_bias = nn.Parameter(torch.zeros(num_experts), requires_grad=False)

        # weights of all experts stacked along dim 0
        self.w1 = nn.Parameter(torch.empty(num_experts, dim_in, dim_hidden))
        self.b1 = nn.Parameter(torch.empty(num_experts, dim_hidden))
        self.w2 = nn.Parameter(torch.empty(num_experts, dim_hidden, dim_out))
        self.b2 = nn.Parameter(torch.empty(num_experts, dim_out))
        self.nonlin = nonlin()
        self.dropout = nn.Dropout(p=dropout_rate)

        # shared experts, applied to every token
        self.shared = None
        if num_shared_experts > 0:
            dim_shared = num_shared_experts * dim_hidden
            self.shared = nn.Sequential(
                nn.Linear(dim_in, dim_shared),
                nonlin(),
                nn.Dropout(p=dropout_rate),
                nn.Linear(dim_shared, dim_out),
            )

        self._init_balancing_state()
        self.reset_parameters()

    def reset_parameters(self):
        """
        Init experts like nn.Linear and zero the routing bias; router and norm reset themselves.
        """
        for w, b in ((self.w1, self.b1), (self.w2, self.b2)):
            bound = 1.0 / math.sqrt(w.shape[1])
            nn.init.uniform_(w, -bound, bound)
            nn.init.uniform_(b, -bound, bound)
        with torch.no_grad():
            self.routing_bias.zero_()
        self._init_balancing_state()

    def init_experts_normal(self, std):
        """Init expert weights from N(0, std), like the forecasting engine's MLPs."""
        for p in (self.w1, self.b1, self.w2, self.b2):
            nn.init.normal_(p, mean=0.0, std=std)

    def route(self, x):
        """
        Pick the top_k experts per token.

        Args:
            x: tokens [num_tokens, dim_in].

        Returns:
            Expert indices and routing weights, both [num_tokens, top_k].
        """
        # route in fp32 for stability
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = x.float() @ self.router.weight.float().t()
            scores = torch.sigmoid(logits)
            if self.bias_update == "sign":
                _, expert_idx = torch.topk(scores + self.routing_bias.float(), self.top_k, dim=-1)
            else:
                # bias on the logits; the (top_k + 1)th largest gives the EQB token bias
                biased, idx = torch.topk(logits + self.routing_bias.float(), self.top_k + 1, dim=-1)
                expert_idx = idx[:, : self.top_k]
                if self._is_counting():
                    token_bias = -biased[:, self.top_k :]
                    self.adjusted_logits.append((logits + token_bias).detach().bfloat16())
            weights = scores.gather(-1, expert_idx)
            weights = weights / weights.sum(dim=-1, keepdim=True)
        return expert_idx, weights

    def _run_experts(self, x, onehot, counts):
        """
        Apply all experts with one grouped matmul per layer, without a host sync.

        Args:
            x: tokens sorted by expert [num_pairs, dim_in].
            onehot: expert of each row as one-hot [num_pairs, num_experts].
            counts: tokens per expert [num_experts].
        """
        # grouped_mm ignores autocast, so cast like nn.Linear would
        dev = x.device.type
        dtype = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else x.dtype
        offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
        # biases via a one-hot matmul, whose backward needs no atomic adds
        onehot = onehot.to(dtype)

        h = torch._grouped_mm(x.to(dtype), self.w1.to(dtype), offs=offs)
        h = self.dropout(self.nonlin(h + onehot @ self.b1.to(dtype)))
        y = torch._grouped_mm(h, self.w2.to(dtype), offs=offs)
        return y + onehot @ self.b2.to(dtype)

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

        expert_idx, weights = self.route(x)

        # sort (token, expert) pairs by expert, so each expert gets one contiguous chunk
        flat_expert_idx = expert_idx.flatten()
        order = torch.argsort(flat_expert_idx, stable=True)
        onehot = F.one_hot(flat_expert_idx[order], self.num_experts)
        counts = onehot.sum(dim=0)  # not bincount, which syncs with the host
        self._count_tokens(counts)

        # index_select, since the backward of x[idx] uses a slow sort-based kernel
        x_sorted = x.index_select(0, order // self.top_k)
        y_sorted = self._run_experts(x_sorted, onehot, counts)

        # unsort, then weighted sum over the top_k experts of each token
        y = torch.empty_like(y_sorted)
        y[order] = y_sorted
        y = y.reshape(num_tokens, self.top_k, -1)
        y = (y * weights.unsqueeze(-1).to(y.dtype)).sum(dim=1)
        if self.shared is not None:
            y = y + self.shared(x).to(y.dtype)
        y = y.reshape(*shape[:-1], -1)

        if self.with_residual:
            y = x_in + y

        return y


def create_moe_mlp(
    cf,
    prefix: str,
    block_idx: int,
    dim: int,
    dropout_rate: float,
    dim_aux: int | None = None,
    norm_type: str = "LayerNorm",
    norm_eps: float = 1e-5,
) -> "MoEBase | None":
    """
    MoE replacement for the residual MLP of block block_idx in the engine with config prefix
    `prefix` ("fe", "ae_global", "ae_local", "embed"), or None if that block stays dense.

    The block is an MoE when <prefix>_mlp_type is "moe" (MoEMLP) or "mhmoe"
    (MultiHeadLatentMoEMLP) and block_idx is at least <prefix>_moe_num_dense_blocks (default 1).
    Both read <prefix>_moe_num_experts and <prefix>_moe_top_k (per head for mhmoe).
    MoEMLP: <prefix>_moe_hidden_factor (expert hidden / dim), <prefix>_moe_num_shared_experts.
    MultiHeadLatentMoEMLP: <prefix>_moe_num_heads, <prefix>_moe_latent_factor (latent / dim),
    <prefix>_moe_expert_hidden_factor (expert hidden / head dim), <prefix>_moe_shared_hidden_factor
    (shared expert hidden / dim, 0 for none), <prefix>_moe_expert_backend.
    The bias balancing (moe_bias_update: "sign" or "eqb") is shared by all engines. Callers build
    their usual dense MLP when this returns None.
    """
    mlp_type = cf.get(f"{prefix}_mlp_type", "mlp")
    if mlp_type not in {"mlp", "moe", "mhmoe"}:
        raise ValueError(f"Unsupported {prefix}_mlp_type: {mlp_type}")
    if mlp_type == "mlp" or block_idx < cf.get(f"{prefix}_moe_num_dense_blocks", 1):
        return None
    # experts are plain GELU MLPs
    if cf.get("mlp_type", "mlp") != "mlp":
        raise ValueError(f"{prefix}_mlp_type {mlp_type} needs mlp_type mlp")

    common = dict(
        bias_update=cf.get("moe_bias_update", "sign"),
        dropout_rate=dropout_rate,
        with_residual=True,
        norm_type=norm_type,
        dim_aux=dim_aux,
        norm_eps=norm_eps,
    )
    if mlp_type == "mhmoe":
        from weathergen.model.mh_moe import MultiHeadLatentMoEMLP  # noqa: PLC0415 (cycle)

        return MultiHeadLatentMoEMLP(
            dim,
            dim,
            num_heads=cf.get(f"{prefix}_moe_num_heads", 4),
            num_experts=cf.get(f"{prefix}_moe_num_experts", 8),
            top_k=cf.get(f"{prefix}_moe_top_k", 2),
            latent_factor=cf.get(f"{prefix}_moe_latent_factor", 0.5),
            expert_hidden_factor=cf.get(f"{prefix}_moe_expert_hidden_factor", 8.0),
            shared_hidden_factor=cf.get(f"{prefix}_moe_shared_hidden_factor", 0.5),
            expert_backend=cf.get(f"{prefix}_moe_expert_backend", "auto"),
            **common,
        )

    return MoEMLP(
        dim,
        dim,
        num_experts=cf.get(f"{prefix}_moe_num_experts", 8),
        top_k=cf.get(f"{prefix}_moe_top_k", 2),
        hidden_factor=cf.get(f"{prefix}_moe_hidden_factor", 1.0),
        num_shared_experts=cf.get(f"{prefix}_moe_num_shared_experts", 0),
        **common,
    )


def _bf16_to_key(x):
    """Map bf16 values to int32 keys in [0, 2^16) with the same order (larger value, larger key)."""
    u = x.view(torch.int16).to(torch.int32) & 0xFFFF
    return torch.where(u >= 0x8000, 0xFFFF - u, u | 0x8000)


def _key_to_float(key):
    """Inverse of _bf16_to_key, as float32."""
    u = torch.where(key >= 0x8000, key & 0x7FFF, 0xFFFF - key)
    u = torch.where(u >= 0x8000, u - 0x10000, u).to(torch.int16)
    return u.view(torch.bfloat16).float()


def _all_reduce_sum(tensors):
    """Sum each tensor over ranks with a single all-reduce."""
    flat = torch.cat([t.flatten() for t in tensors])
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(flat)
    return list(flat.split([t.numel() for t in tensors]))


def _byte_histograms(keys_list, num_experts, prefix_bins=None, chunk=1 << 16):
    """
    Per-expert 256-bin histogram of one byte of the keys [num_tokens, num_experts].

    Without prefix_bins: of the high byte. With prefix_bins [num_experts]: of the low byte of the
    keys whose high byte equals prefix_bins of their expert.
    """
    device = prefix_bins.device if prefix_bins is not None else None
    hist = None
    offs = None
    for keys in keys_list:
        if hist is None:
            hist = torch.zeros(num_experts * 256, dtype=torch.int64, device=keys.device)
            offs = torch.arange(num_experts, device=keys.device) * 256
        for k in keys.split(chunk):  # bound the memory of the index tensors
            if prefix_bins is None:
                ones = torch.ones(k.numel(), dtype=torch.int64, device=k.device)
                hist.scatter_add_(0, (offs + (k >> 8)).flatten(), ones)
            else:
                in_bin = ((k >> 8) == prefix_bins).to(torch.int64)
                hist.scatter_add_(0, (offs + (k & 0xFF)).flatten(), in_bin.flatten())
    if hist is None:
        hist = torch.zeros(num_experts * 256, dtype=torch.int64, device=device)
    return hist.view(num_experts, 256)


def _select_bin(hist, rank):
    """
    Per expert, the bin holding the (rank + 1)th largest entry and its rank within that bin.

    Args:
        hist: counts [num_experts, 256], bins in increasing order.
        rank: number of larger entries [num_experts] or scalar.
    """
    above_incl = hist.flip(-1).cumsum(-1)  # entries in bins >= 255 - j
    j = (above_incl <= rank.unsqueeze(-1)).sum(-1).clamp_max(255)
    bin_idx = 255 - j
    above = above_incl.gather(-1, j.unsqueeze(-1)).squeeze(-1) - hist.gather(
        -1, bin_idx.unsqueeze(-1)
    ).squeeze(-1)
    return bin_idx, rank - above


@torch.no_grad()
def _eqb_update(layers):
    """
    Exact Quantile Balancing of the expert biases (Neitemeier et al. 2026, as in Kolibri).

    With adjusted logits Z_te + a_t (a_t = -(top_k + 1)th largest of Z_t + b, computed when
    routing), sets b_e = -(r + 1)th largest of Z_:e + a over the global batch with
    r = T top_k / E, then centres b (per head for multi-head layers, whose heads route
    independently). The quantile is exact for the bf16 values: two-pass radix selection over 16
    bit keys with 256-bin histograms summed over ranks, so communication is independent of T.
    """
    device = layers[0].routing_bias.device
    cols = [m.num_heads * m.num_experts for m in layers]
    keys = [[_bf16_to_key(z) for z in m.adjusted_logits] for m in layers]
    for m in layers:
        m.adjusted_logits = []

    # pass 1: high byte
    hists = _all_reduce_sum(
        [_byte_histograms(k, c).to(device) for k, c in zip(keys, cols, strict=True)]
    )
    hists = [h.view(c, 256) for h, c in zip(hists, cols, strict=True)]
    num_tokens = [h[0].sum() for h in hists]
    ranks = [
        (t * m.top_k // m.num_experts).expand(c)
        for t, m, c in zip(num_tokens, layers, cols, strict=True)
    ]
    high, ranks = zip(*[_select_bin(h, r) for h, r in zip(hists, ranks, strict=True)], strict=True)

    # pass 2: low byte within the selected bin
    hists = _all_reduce_sum(
        [
            _byte_histograms(k, c, prefix_bins=b).to(device)
            for k, c, b in zip(keys, cols, high, strict=True)
        ]
    )
    for m, c, h, b, r, t in zip(layers, cols, hists, high, ranks, num_tokens, strict=True):
        low, _ = _select_bin(h.view(c, 256), r)
        bias = -_key_to_float(b * 256 + low).view(m.num_heads, m.num_experts)
        bias = (bias - bias.mean(dim=-1, keepdim=True)).flatten()
        current = m.routing_bias
        current = current.full_tensor() if isinstance(current, DTensor) else current
        # keep the bias if this layer saw no tokens on any rank
        delta = torch.where(t > 0, bias - current.float().flatten(), torch.zeros_like(bias))
        m.add_to_routing_bias(delta)


@torch.no_grad()
def update_moe_routing_biases(model: nn.Module, update_rate: float) -> dict[str, torch.Tensor]:
    """
    Update the routing bias of each MoE layer (MoEBase) so its experts are used evenly.

    Call after every optimizer step. Layers with bias_update "sign": experts above the mean token
    count (summed over ranks, per head) get their bias lowered by update_rate, the others raised.
    Layers with bias_update "eqb": Exact Quantile Balancing (see _eqb_update), no step size.

    Args:
        model: model with MoE layers.
        update_rate: step size of the "sign" bias update, 0 only returns the load.

    Returns:
        Per MoE layer, busiest expert load / mean load of its head (1.0 = even), maximum over
        heads; empty without MoE layers.
    """
    layers = [(name, m) for name, m in model.named_modules() if isinstance(m, MoEBase)]
    if len(layers) == 0:
        return {}

    # layers can have different numbers of experts, so reduce them flat
    counts = _all_reduce_sum([m.take_token_counts().float() for _, m in layers])

    stats = {}
    for (name, m), c in zip(layers, counts, strict=True):
        c = c.view(m.num_heads, m.num_experts)
        mean = c.mean(dim=-1, keepdim=True)
        if m.bias_update == "sign" and update_rate > 0.0:
            delta = update_rate * torch.sign(mean - c)
            # zero mean per head, so the biases don't drift
            m.add_to_routing_bias(delta - delta.mean(dim=-1, keepdim=True))
        stats[f"moe.{name}.max_load"] = (c / mean.clamp_min(1.0)).max()

    eqb_layers = [m for _, m in layers if m.bias_update == "eqb"]
    if len(eqb_layers) > 0:
        _eqb_update(eqb_layers)
    return stats
