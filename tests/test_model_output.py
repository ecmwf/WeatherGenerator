# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""DDP must see the tensors in a ModelOutput, else find_unused_parameters=True fails."""

import datetime
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.utils._pytree as pytree
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.parallel.distributed import _find_tensors

# weathergen.model imports flash_attn thus skip where it is not installed
pytest.importorskip("flash_attn", reason="flash_attn required by weathergen.model")

from weathergen.model.engines import LatentState  # noqa: E402
from weathergen.model.model_output import ModelOutput  # noqa: E402


def _latent_state(x: torch.Tensor) -> LatentState:
    return LatentState(class_token=x[:1], register_tokens=x[1:2], patch_tokens=x, z_pre_norm=x)


def _make_output() -> ModelOutput:
    output = ModelOutput(forecast_steps=[0, 1], forecast_offset=0, source_samples="samples")
    output.add_physical_prediction(0, "ERA5", torch.ones(2))
    output.add_latent_prediction(1, "latent_state", _latent_state(torch.ones(3)))
    output.add_deep_latent_prediction(0, "JEPA", [torch.ones(4), torch.ones(5)])
    return output


def test_find_tensors_sees_all_tensors():
    sizes = sorted(t.numel() for t in _find_tensors(_make_output()))
    # ERA5 (2), latent state (1, 1, 3, 3), deep JEPA levels (4, 5)
    assert sizes == [1, 1, 2, 3, 3, 4, 5]


def test_pytree_round_trip_keeps_attributes():
    output = _make_output()
    leaves, spec = pytree.tree_flatten(output)
    assert sorted(t.numel() for t in leaves if torch.is_tensor(t)) == [1, 1, 2, 3, 3, 4, 5]

    rebuilt = pytree.tree_unflatten([x * 2 if torch.is_tensor(x) else x for x in leaves], spec)
    assert isinstance(rebuilt, ModelOutput)
    assert rebuilt.forecast_steps == output.forecast_steps
    assert rebuilt.forecast_offset == output.forecast_offset
    assert rebuilt.batch_samples == "samples"
    assert torch.equal(rebuilt.get_physical_prediction(0, "ERA5"), 2 * torch.ones(2))
    assert isinstance(rebuilt.latent[1]["latent_state"], LatentState)
    assert torch.equal(rebuilt.latent[1]["latent_state"].patch_tokens, 2 * torch.ones(3))


class _ToyModel(torch.nn.Module):
    """Two input streams and a module whose output the loss does not use."""

    def __init__(self):
        super().__init__()
        self.embeds = torch.nn.ModuleDict({s: torch.nn.Linear(4, 8) for s in ("A", "B")})
        self.head = torch.nn.Linear(8, 1)
        self.latent_head = torch.nn.Linear(8, 8)

    def forward(self, xs: dict[str, torch.Tensor]) -> ModelOutput:
        tokens = torch.cat([m(xs[s]) for s, m in self.embeds.items() if xs[s].numel() > 0])
        output = ModelOutput(forecast_steps=[0], forecast_offset=0, source_samples=None)
        output.add_physical_prediction(0, "ERA5", self.head(tokens))
        z = self.latent_head(tokens.detach())
        output.add_latent_prediction(0, "latent_state", _latent_state(z))
        return output


def _ddp_worker(rank: int, port: int, results):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, timeout=datetime.timedelta(seconds=30)
    )
    try:
        torch.manual_seed(0)
        model = DDP(_ToyModel(), find_unused_parameters=True)
        for _ in range(3):
            # stream B is empty on rank 1, latent_head is never used by the loss
            xs = {"A": torch.randn(3, 4), "B": torch.randn(3, 4) if rank == 0 else torch.empty(0, 4)}
            output = model(xs)
            output.get_physical_prediction(0, "ERA5").sum().backward()
        grad = model.module.embeds["B"].weight.grad
        results[rank] = grad.clone()
    finally:
        dist.destroy_process_group()


def test_ddp_find_unused_parameters_with_model_output():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    results = mp.Manager().dict()
    mp.spawn(_ddp_worker, args=(port, results), nprocs=2)
    # stream B's gradient is averaged over both ranks, rank 1 contributing zero
    assert torch.equal(results[0], results[1])
    assert results[0].abs().sum() > 0
