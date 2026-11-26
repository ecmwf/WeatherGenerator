# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""The muP init gives identical full weights on all ranks, after the DDP wrap and on FSDP2
DTensor shards, although every rank starts from a different RNG state. 2 gloo processes on CPU."""

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytest.importorskip("flash_attn")  # weathergen.model imports it at module level

WORLD_SIZE = 2


def _worker(rank, init_file, mode, out_file):
    from test_mup_scaling import DATASET_SIZES, _cfg, _infos

    from weathergen.model.model import Model
    from weathergen.train.optimizer.mup import apply_mup_init

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=2)
    cf = _cfg(2.0)
    infos = _infos(cf)
    torch.manual_seed(rank)  # different construction init and RNG state on every rank
    model = Model(cf, *DATASET_SIZES).create()
    if mode == "ddp":
        model = torch.nn.parallel.DistributedDataParallel(model)
    else:
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard

        mesh = init_device_mesh("cpu", (WORLD_SIZE,))
        for module in model.forecast_engine.fe_blocks:
            fully_shard(module, mesh=mesh)
        fully_shard(model, mesh=mesh)
    apply_mup_init(model, infos)

    from torch.distributed.tensor import DTensor

    num_dtensors, mismatched = 0, []
    for name, p in model.named_parameters():
        if isinstance(p, DTensor):
            num_dtensors += 1
            p = p.full_tensor()
        gathered = [torch.empty_like(p) for _ in range(WORLD_SIZE)]
        dist.all_gather(gathered, p.detach().contiguous())
        if not torch.equal(gathered[0], gathered[1]):
            mismatched.append(name)
    if rank == 0:
        torch.save({"mismatched": mismatched, "num_dtensors": num_dtensors}, out_file)
    dist.destroy_process_group()


@pytest.mark.parametrize("mode", ["ddp", "fsdp"])
def test_mup_init_identical_across_ranks(tmp_path, mode):
    out_file = tmp_path / "result.pt"
    mp.spawn(
        _worker, args=(str(tmp_path / "init"), mode, str(out_file)), nprocs=WORLD_SIZE, join=True
    )
    result = torch.load(out_file)
    assert result["mismatched"] == []
    if mode == "fsdp":
        assert result["num_dtensors"] > 0
