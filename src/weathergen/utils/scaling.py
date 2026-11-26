# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""
Accounting for scaling-law studies: effective data under repetition and training FLOPs.

FLOPs are measured with torch.utils.flop_counter.FlopCounterMode, which counts aten matmuls,
convolutions and torch SDPA (forward and backward). It does not see the flash_attn package's
kernels (flash_attn_func, flash_attn_varlen_func: custom ops without a registered flop formula)
nor flex_attention compiled with torch.compile. Those calls are counted analytically here
(AttentionFlopCounter) as 2 * n_q * n_k * (d_qk + d_v) per head forward (= 4 n_q n_k d for
d_qk = d_v), and x3 for forward + backward (backward = 2x forward, ignoring flash attention's
recomputation of the scores in the backward pass).
"""

import contextlib
import math
from collections import Counter

import torch


def effective_data(unique: float, epochs: float, r_d: float) -> float:
    """
    Effective data U' = U * (1 + R_D * (1 - exp(-(e - 1) / R_D))) after e epochs over U unique
    samples (Muennighoff et al. 2023, "Scaling Data-Constrained Language Models", arXiv
    2305.16264). e = 1 gives U, e -> inf saturates at U * (1 + R_D).
    """
    return unique * (1.0 + r_d * (1.0 - math.exp(-(epochs - 1.0) / r_d)))


def naive_train_flops_per_sample(num_params: int, num_tokens: int) -> float:
    """6 * N * T: forward + backward of a dense model where each parameter touches each token
    once. Ignores attention scores (n^2 d), which dominate at small width for dense global
    attention over 12 * 4^healpix_level cells."""
    return 6.0 * num_params * num_tokens


def _in_backward() -> bool:
    task_id = getattr(torch._C, "_current_graph_task_id", None)
    return task_id is not None and task_id() != -1


def _attn_fwd_flops(n_q_times_n_k: int, num_heads: int, d_qk: int, d_v: int) -> int:
    # QK^T: 2 * n_q * n_k * d_qk, PV: 2 * n_q * n_k * d_v
    return 2 * n_q_times_n_k * num_heads * (d_qk + d_v)


def _attention_module_types():
    """(flex attention module types, flash attention module types), see AttentionFlopCounter."""
    # local import: weathergen.model.attention imports flash_attn
    from weathergen.model import attention as att

    flex = (att.MultiSelfAttentionHeadVarlenFlex, att.MultiSelfAttentionHeadLocal)
    flash = (
        att.MultiSelfAttentionHeadVarlen,
        att.MultiCrossAttentionHeadVarlen,
        att.MultiCrossAttentionHeadVarlenSlicedQ,
        att.MultiSelfAttentionHead,
    )
    return flex, flash


class AttentionFlopCounter:
    """
    Counts forward FLOPs of attention kernels that FlopCounterMode does not see, by temporarily
    wrapping them while the context is active:

      - weathergen.model.attention.flash_attn_func / flash_attn_varlen_func (module globals)
      - per-module compiled flex_attention attributes (MultiSelfAttentionHeadLocal,
        MultiSelfAttentionHeadVarlenFlex), scaled by the block-mask density.

    fwd_flops counts all forward FLOPs seen (including recomputation inside an
    activation-checkpointed backward); see train_flops for the forward + backward estimate.
    """

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.fwd_flops = 0
        self.fwd_flops_grad = 0  # calls made with grad enabled outside backward (have a backward)
        self.fwd_flops_recompute = 0  # activation-checkpoint recomputation inside backward
        self.num_calls = Counter()
        self.num_counted_modules = 0  # attention modules whose calls are counted here
        self._restore = []

    def _add(self, flops: int, kind: str):
        self.fwd_flops += flops
        if _in_backward():
            self.fwd_flops_recompute += flops
        elif torch.is_grad_enabled():
            self.fwd_flops_grad += flops
        self.num_calls[kind] += 1

    @property
    def train_flops(self) -> int:
        """forward + backward (backward = 2 x forward) for grad-enabled calls; forward only for
        no-grad calls (e.g. a teacher) and for recomputation inside backward (checkpointing)."""
        return 3 * self.fwd_flops_grad + (self.fwd_flops - self.fwd_flops_grad)

    def __enter__(self):
        from weathergen.model import attention as att_mod

        orig_func = att_mod.flash_attn_func
        orig_varlen = att_mod.flash_attn_varlen_func

        def flash_attn_func(q, k, v, *args, **kwargs):
            # q: [B, n_q, H, d], k/v: [B, n_k, H, d]
            b, n_q, h, d_qk = q.shape
            self._add(_attn_fwd_flops(b * n_q * k.shape[1], h, d_qk, v.shape[-1]), "flash")
            return orig_func(q, k, v, *args, **kwargs)

        def flash_attn_varlen_func(q, k, v, cu_q, cu_k, *args, **kwargs):
            # q: [total_q, H, d]; sequences given by cumulative lengths cu_q, cu_k
            lq = (cu_q[1:] - cu_q[:-1]).to(torch.int64)
            lk = (cu_k[1:] - cu_k[:-1]).to(torch.int64)
            nqk = int((lq * lk).sum().item())
            self._add(_attn_fwd_flops(nqk, q.shape[1], q.shape[2], v.shape[-1]), "flash_varlen")
            return orig_varlen(q, k, v, cu_q, cu_k, *args, **kwargs)

        att_mod.flash_attn_func = flash_attn_func
        att_mod.flash_attn_varlen_func = flash_attn_varlen_func
        self._restore.append(lambda: setattr(att_mod, "flash_attn_func", orig_func))
        self._restore.append(lambda: setattr(att_mod, "flash_attn_varlen_func", orig_varlen))

        flex_types, flash_types = _attention_module_types()
        num_flex = 0
        for module in self.model.modules():
            for attr in ("flex_attention", "compiled_flex_attention"):
                fn = module.__dict__.get(attr, None)
                if fn is None or not callable(fn):
                    continue
                block_mask = getattr(module, "block_mask", None)
                self._wrap_flex(module, attr, fn, block_mask)
                num_flex += 1
        # every flex attention module must have been found (a renamed attribute would otherwise
        # silently drop its FLOPs)
        num_flex_modules = sum(isinstance(m, flex_types) for m in self.model.modules())
        assert num_flex == num_flex_modules, (
            f"wrapped {num_flex} flex attention functions but the model has {num_flex_modules} "
            f"flex attention modules ({[t.__name__ for t in flex_types]})"
        )
        # modules whose calls are counted here (flash functions are patched globally)
        self.num_counted_modules = num_flex_modules + sum(
            isinstance(m, flash_types) for m in self.model.modules()
        )
        return self

    def _wrap_flex(self, module, attr, fn, block_mask):
        def wrapped(q, k, v, *args, **kwargs):
            # q: [B, H, n_q, d]
            b, h, n_q, d_qk = q.shape
            density = 1.0
            mask = kwargs.get("block_mask", block_mask)
            if mask is not None:
                # BlockMask.sparsity(): percentage (0-100) of the blocks that are not computed
                sparsity = float(mask.sparsity())
                assert 0.0 <= sparsity <= 100.0, f"unexpected BlockMask.sparsity() {sparsity}"
                density = 1.0 - sparsity / 100.0
            flops = _attn_fwd_flops(b * n_q * k.shape[2], h, d_qk, v.shape[-1]) * density
            self._add(int(flops), "flex")
            return fn(q, k, v, *args, **kwargs)

        object.__setattr__(module, attr, wrapped)
        self._restore.append(lambda: object.__setattr__(module, attr, fn))

    def __exit__(self, *exc):
        for restore in reversed(self._restore):
            restore()
        self._restore = []
        return False


@contextlib.contextmanager
def measure_train_flops_from_forward(model: torch.nn.Module):
    """
    Context for one forward pass of the model, run by the caller under torch.no_grad() (no
    activations are kept, so it fits wherever the training step fits; FlopCounterMode on a full
    training step ran out of memory). Training FLOPs = 3 x forward (backward = 2 x forward).
    Yields a dict filled on exit with
      measured:       3 x FlopCounterMode forward total (aten matmuls/SDPA)
      attn_uncounted: 3 x analytic forward FLOPs of flash_attn / flex attention calls
      corrected:      measured + attn_uncounted
      attn_calls:     number of wrapped attention calls by kind
    """
    from torch.utils.flop_counter import FlopCounterMode

    result = {}
    flop_mode = FlopCounterMode(display=False)
    attn = AttentionFlopCounter(model)
    with attn, flop_mode:
        yield result
    result["measured"] = 3.0 * float(flop_mode.get_total_flops())
    result["attn_uncounted"] = 3.0 * float(attn.fwd_flops)
    result["corrected"] = result["measured"] + result["attn_uncounted"]
    result["attn_calls"] = dict(attn.num_calls)
    # a model with flash/flex attention modules must have had calls counted
    assert attn.num_counted_modules == 0 or sum(attn.num_calls.values()) > 0, (
        f"{attn.num_counted_modules} flash/flex attention modules but no attention call was "
        "counted: the FLOP counter does not see them"
    )
