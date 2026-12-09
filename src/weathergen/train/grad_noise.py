# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""
Per-rank (pre-reduction) squared gradient norms, for the gradient noise scale / critical batch
size of McCandlish et al. 2018 (arXiv:1812.06162, appendix A.1).

With b samples per rank and B = world_size * b in the reduced gradient:

    |G|^2   ~ (B |G_B|^2 - b |G_b|^2) / (B - b)
    tr(S)   ~ (|G_b|^2 - |G_B|^2) / (1/b - 1/B)
    B_noise = tr(S) / |G|^2

|G_B|^2 is the reduced (global) gradient the optimizer sees. |G_b|^2 is each rank's own gradient
before the all-reduce / reduce-scatter, averaged over ranks. Both estimators are noisy per step,
so average |G|^2 and tr(S) separately over many steps before dividing (done offline).

The local gradient only exists transiently during backward, so it is captured with hooks:
  - DDP: a comm hook sees each bucket before the all-reduce (public API).
  - FSDP2: a post-accumulate-grad hook on each FSDPParam's unsharded parameter, which receives
    the full local gradient before FSDP2's post-backward reduce-scatter (torch internal API).
Hooks are no-ops unless the probe is armed, so steps that are not logged pay nothing extra.
"""

import logging

import torch
import torch.distributed as dist
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks

logger = logging.getLogger(__name__)

# Muon optimizes exactly the 2-D parameters (see train/optimizer/optimizer.py), so report these
# separately from the total.
GROUPS = ("all", "2d")


class LocalGradNormProbe:
    def __init__(self, model: torch.nn.Module, device):
        self.model = model
        self.device = device
        self.armed = False
        self._sq = torch.zeros(len(GROUPS), device=device, dtype=torch.float32)
        self._hooked: set[int] = set()
        self._handles = []
        self.is_ddp = isinstance(model, torch.nn.parallel.DistributedDataParallel)
        self.is_fsdp = not self.is_ddp and any(
            isinstance(m, torch.distributed.fsdp.FSDPModule) for m in model.modules()
        )
        self.enabled = dist.is_initialized() and dist.get_world_size() > 1
        if not self.enabled:
            logger.warning("grad noise probe: not distributed, local == global gradient; disabled")
        elif self.is_ddp:
            # must be registered before the first forward
            model.register_comm_hook(None, self._ddp_comm_hook)
        elif not self.is_fsdp:
            logger.warning("grad noise probe: model is neither DDP nor FSDP2; disabled")
            self.enabled = False

    def _add(self, grad: torch.Tensor, ndim: int):
        sq = torch.linalg.vector_norm(grad, dtype=torch.float32).square()
        self._sq[0] += sq
        if ndim == 2:
            self._sq[1] += sq

    # DDP: bucket.buffer() holds this rank's un-reduced gradients
    def _ddp_comm_hook(self, state, bucket: dist.GradBucket):
        if self.armed:
            for p, g in zip(bucket.parameters(), bucket.gradients(), strict=True):
                if g is not None and p.requires_grad:
                    self._add(g, p.ndim)
        return default_hooks.allreduce_hook(state, bucket)

    # FSDP2: unsharded params are created lazily at the first all-gather and then persist (eager
    # mode), so hooks are attached (idempotently) after a forward pass.
    def _attach_fsdp(self):
        for module in self.model.modules():
            if not isinstance(module, torch.distributed.fsdp.FSDPModule):
                continue
            group = module._get_fsdp_state()._fsdp_param_group
            if group is None:
                continue
            for fsdp_param in group.fsdp_params:
                p = getattr(fsdp_param, "_unsharded_param", None)
                if p is None or not p.requires_grad or id(p) in self._hooked:
                    continue
                self._hooked.add(id(p))
                self._handles.append(p.register_post_accumulate_grad_hook(self._fsdp_hook))

    def _fsdp_hook(self, p: torch.Tensor):
        if self.armed and p.grad is not None:
            self._add(p.grad, p.ndim)

    def arm(self):
        """Call after the forward and before backward of a step that should be measured."""
        if not self.enabled:
            return
        if self.is_fsdp:
            self._attach_fsdp()
        self._sq.zero_()
        self.armed = True

    def collect(self, grad_scale: float = 1.0) -> dict[str, float] | None:
        """Call after backward. Returns the rank-averaged local squared norms (unscaled)."""
        if not self.armed:
            return None
        self.armed = False
        sq = self._sq.clone()
        dist.all_reduce(sq)  # SUM: AVG is not supported by gloo
        sq /= dist.get_world_size() * grad_scale**2
        vals = sq.tolist()
        return {f"local_sq.{g}": v for g, v in zip(GROUPS, vals, strict=True)}


def global_sq_2d(model: torch.nn.Module) -> torch.Tensor | None:
    """Squared norm of the reduced gradient of the 2-D params (DTensor-aware). Call after
    unscaling and before clipping."""
    grads = [p.grad for p in model.parameters() if p.grad is not None and p.ndim == 2]
    if not grads:
        return None
    return torch.nn.utils.get_total_norm(grads, norm_type=2.0).square()
