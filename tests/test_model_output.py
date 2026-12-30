# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""DDP with find_unused_parameters=True must see the tensors in a ModelOutput."""

import dataclasses
import datetime
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from weathergen.model.engines import LatentState
from weathergen.model.model_output import ModelOutput


def _latent_state(x: torch.Tensor) -> LatentState:
    return LatentState(class_token=x[:1], register_tokens=x[1:2], patch_tokens=x, z_pre_norm=x)


def test_empty_keeps_forecast_indexing():
    output = ModelOutput.empty(forecast_steps=[2, 3], forecast_offset=2, source_samples=None)
    assert output.forecast_steps == [0, 1, 2, 3]
    assert len(output.physical) == len(output.latent) == 4
    assert output.latent_deep is None

    copy = dataclasses.replace(output, forecast_offset=1)
    assert copy.forecast_steps == output.forecast_steps and copy.forecast_offset == 1


class _ToyModel(torch.nn.Module):
    """Two input streams and a latent head whose output the loss does not use."""

    def __init__(self):
        super().__init__()
        self.embeds = torch.nn.ModuleDict({s: torch.nn.Linear(4, 8) for s in ("A", "B")})
        self.head = torch.nn.Linear(8, 1)
        self.latent_head = torch.nn.Linear(8, 8)

    def forward(self, xs: dict[str, torch.Tensor]) -> ModelOutput:
        # skip the embedding of an empty stream, as the model does without spoofing
        tokens = torch.cat([m(xs[s]) for s, m in self.embeds.items() if xs[s].numel() > 0])
        output = ModelOutput.empty(forecast_steps=[0], forecast_offset=0, source_samples="samples")
        output.add_physical_prediction(0, "ERA5", self.head(tokens))
        output.add_latent_prediction(0, "latent_state", _latent_state(self.latent_head(tokens)))
        return output


def _ddp_worker(rank: int, port: int, no_targets_on_rank_1: bool, results):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=2, timeout=datetime.timedelta(seconds=30))
    try:
        torch.manual_seed(0)
        model = DDP(_ToyModel(), find_unused_parameters=True)
        for _ in range(3):
            # stream B is empty on rank 1, the latent head is never used by the loss
            xs = {
                "A": torch.randn(3, 4),
                "B": torch.randn(3, 4) if rank == 0 else torch.empty(0, 4),
            }
            output = model(xs)
            # DDP rebuilds the output from its fields: the non-tensor fields must survive
            assert isinstance(output, ModelOutput) and output.batch_samples == "samples"
            assert isinstance(output.latent[0]["latent_state"], LatentState)
            if no_targets_on_rank_1:
                # rank 1 has a constant loss, only the anchor makes it join the reduction
                loss = output.get_physical_prediction(0, "ERA5").sum() if rank == 0 else 0.0
                (loss + output.zero_anchor()).backward()
            else:
                output.get_physical_prediction(0, "ERA5").sum().backward()
        results[rank] = (
            model.module.embeds["B"].weight.grad.clone(),
            model.module.latent_head.weight.grad,
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("no_targets_on_rank_1", [False, True])
def test_ddp_find_unused_parameters_with_model_output(no_targets_on_rank_1):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    results = mp.Manager().dict()
    mp.spawn(_ddp_worker, args=(port, no_targets_on_rank_1, results), nprocs=2)
    (grad_b0, latent0), (grad_b1, latent1) = results[0], results[1]
    # stream B's gradient is averaged over both ranks, rank 1 contributing zero
    assert torch.equal(grad_b0, grad_b1)
    assert grad_b0.abs().sum() > 0
    if no_targets_on_rank_1:
        assert latent0.abs().sum() == 0 and latent1.abs().sum() == 0
    else:
        # unused on every rank, so DDP leaves its gradient unset
        assert latent0 is None and latent1 is None
