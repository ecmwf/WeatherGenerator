# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

# ruff: noqa: T201

"""
Forward + backward time and peak memory of one MLP block: dense MLP 2x, MoEMLP (8 x top-2),
and MultiHeadLatentMoEMLP (4 heads x 8 experts, top-2, shared) with grouped_mm and flex experts,
plus the share of the router in the multi-head layer (decides whether a fused router kernel pays).

    python scripts/bench_mh_moe.py --dim 2048 --tokens 16384 65536 262144
"""

import argparse
import time

import torch

from weathergen.model.layers import MLP
from weathergen.model.mh_moe import MultiHeadLatentMoEMLP
from weathergen.model.moe import MoEMLP


def bench(fn, x, iters=10):
    for _ in range(3):
        fn(x).float().sum().backward()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn(x).float().sum().backward()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / iters * 1e3
    return ms, (torch.cuda.max_memory_allocated() - base) / 2**30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=2048)
    ap.add_argument("--tokens", type=int, nargs="+", default=[16384, 65536, 262144])
    args = ap.parse_args()
    d = args.dim
    dt = torch.bfloat16

    layers = {
        "dense 2x": MLP(d, d, hidden_factor=2, with_residual=True),
        "moe 8x2": MoEMLP(d, d, num_experts=8, top_k=2, hidden_factor=1.0, with_residual=True),
    }
    for backend in ("grouped_mm", "flex"):
        layers[f"mhmoe {backend}"] = MultiHeadLatentMoEMLP(
            d, d, with_residual=True, expert_backend=backend
        )

    print(f"dim {d}, bf16 autocast, fwd+bwd per call")
    print(f"{'layer':<18}{'tokens':>9}{'ms':>10}{'peak GiB':>10}{'params M':>10}")
    for n in args.tokens:
        x = torch.randn(n, d, device="cuda", requires_grad=True)
        for name, layer in layers.items():
            layer = layer.cuda().train()

            def fn(x, layer=layer):
                with torch.autocast("cuda", dtype=dt):
                    return layer(x, None, None)

            try:
                ms, gib = bench(fn, x)
                params = sum(p.numel() for p in layer.parameters()) / 1e6
                print(f"{name:<18}{n:>9}{ms:>10.2f}{gib:>10.2f}{params:>10.1f}")
            except torch.OutOfMemoryError:
                print(f"{name:<18}{n:>9}{'OOM':>10}")
            torch.cuda.empty_cache()

        # router share of the multi-head layer
        m = layers["mhmoe flex"]
        z = torch.randn(n, m.num_heads, m.dim_head, device="cuda", requires_grad=True)

        def route(z, m=m):
            idx, gates = m.route(z)
            return gates

        ms, _ = bench(route, z)
        print(f"{'  router only':<18}{n:>9}{ms:>10.2f}")


if __name__ == "__main__":
    main()
