"""Check LocalGradNormProbe against brute-force local/global grad norms, for DDP and FSDP2.

CPU + gloo, 2 ranks:
    torchrun --nproc-per-node 2 tests/test_grad_noise.py
"""

import os

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.fsdp import fully_shard

from weathergen.train.grad_noise import LocalGradNormProbe, global_sq_2d


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(nn.Sequential(nn.Linear(16, 16), nn.GELU()) for _ in range(3))
        self.head = nn.Linear(16, 1)

    def forward(self, x, steps=2):
        # re-use the blocks several times, like the forecast-engine rollout
        for _ in range(steps):
            for b in self.blocks:
                x = x + b(x)
        return self.head(x).square().mean()


def reference(seed_model, x, ranks):
    """Local grad sq-norms of each rank's batch and of the mean gradient, without any wrapper."""
    loc_all, loc_2d, grads = [], [], []
    for r in range(ranks):
        m = Net()
        m.load_state_dict(seed_model.state_dict())
        m(x[r]).backward()
        g = {n: p.grad.clone() for n, p in m.named_parameters()}
        grads.append(g)
        loc_all.append(sum(v.square().sum() for v in g.values()))
        loc_2d.append(sum(v.square().sum() for v in g.values() if v.ndim == 2))
    mean = {n: sum(g[n] for g in grads) / ranks for n in grads[0]}
    glob_all = sum(v.square().sum() for v in mean.values())
    glob_2d = sum(v.square().sum() for v in mean.values() if v.ndim == 2)
    return (
        (sum(loc_all) / ranks).item(),
        (sum(loc_2d) / ranks).item(),
        glob_all.item(),
        glob_2d.item(),
    )


def run(mode, rank, ws):
    torch.manual_seed(0)
    seed_model = Net()
    x = torch.randn(ws, 8, 16)
    ref = reference(seed_model, x, ws)

    model = Net()
    model.load_state_dict(seed_model.state_dict())
    if mode == "ddp":
        model = nn.parallel.DistributedDataParallel(model)
    else:
        for b in model.blocks:
            fully_shard(b)
        fully_shard(model)
    probe = LocalGradNormProbe(model, torch.device("cpu"))
    scale = 4.0
    for step in range(3):  # several steps: hooks must persist and only fire when armed
        model.zero_grad()
        loss = model(x[rank])
        armed = step != 1
        if armed:
            probe.arm()
        (loss * scale).backward()
        for p in model.parameters():
            p.grad /= scale
        got = probe.collect(scale)
        if not armed:
            assert got is None
            continue
        g2d = global_sq_2d(model)
        g2d = g2d.full_tensor().item() if hasattr(g2d, "full_tensor") else g2d.item()
        tot = torch.nn.utils.get_total_norm([p.grad for p in model.parameters()])
        tot = tot.full_tensor().item() if hasattr(tot, "full_tensor") else tot.item()
        vals = (got["local_sq.all"], got["local_sq.2d"], tot**2, g2d)
        for name, a, b in zip(("local_all", "local_2d", "global_all", "global_2d"), vals, ref):
            assert abs(a - b) <= 1e-4 * abs(b), (mode, step, name, a, b)
        if rank == 0:
            print(f"{mode} step {step}: ok", [f"{v:.5g}" for v in vals])
    # local > global unless the two ranks' gradients coincide
    assert ref[0] > ref[2]


if __name__ == "__main__":
    dist.init_process_group("gloo")
    rank, ws = dist.get_rank(), dist.get_world_size()
    for mode in ("ddp", "fsdp"):
        run(mode, rank, ws)
    dist.destroy_process_group()
    if rank == 0:
        print("PASS", os.path.basename(__file__))
