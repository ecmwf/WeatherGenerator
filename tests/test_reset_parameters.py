# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Model.reset_parameters, the init of fresh DDP + FSDP runs (meta -> to_empty -> reset_parameters),
matches plain construction. Tiny models on CPU."""

import math
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from omegaconf import OmegaConf

# weathergen.model imports flash_attn thus skip where it is not installed
pytest.importorskip("flash_attn", reason="flash_attn required by weathergen.model")

from weathergen.common.config import load_streams  # noqa: E402
from weathergen.model.model import Model  # noqa: E402

ROOT = Path(__file__).parents[1]
# fake dataset sizes: (sources_size, targets_num_channels, targets_coords_size)
DATASET_SIZES = ([16], [12], [12 + 5 * 3 * 5 + 3 * 8 + 6])
WORLD_SIZE = 2
# config overlays that build different modules
VARIANTS = {
    "default": [],
    "registers_swiglu_rmsnorm": [
        {"num_register_tokens": 4, "mlp_type": "swiglu", "norm_type": "RMSNorm"}
    ],
    "jepa": ["jepa_spatial.yml"],
    "diffusion": ["diffusion.yml"],
    "diffusion_registers_hidden_concat": [
        "diffusion_forecast_cond.yml",
        {"diffusion": {"num_register_tokens": 2, "conditioning_type": "concatenate_hiddendim"}},
    ],
}


def _cfg(variant="default", **overrides):
    cf = OmegaConf.load(ROOT / "config" / "default_config.yml")
    cf.streams = load_streams(ROOT / "config" / "streams" / "era5_1deg")
    # channel lists are normally set by the data sampler
    for stream in cf.streams.values():
        stream.train_source_channels = [f"c{i}" for i in range(DATASET_SIZES[0][0])]
        stream.train_target_channels = [f"c{i}" for i in range(DATASET_SIZES[1][0])]
    tiny = {
        "stage": "train",
        "healpix_level": 2,
        "ae_global_dim_embed": 128,
        "ae_local_dim_embed": 64,
        "ae_local_num_heads": 2,
        "ae_global_num_heads": 4,
        "ae_adapter_num_heads": 4,
        "ae_adapter_embed": 16,
        "ae_aggregation_num_heads": 4,
        "fe_num_heads": 4,
        "ae_local_num_blocks": 1,
        "ae_global_num_blocks": 2,
        "ae_aggregation_num_blocks": 1,
        "fe_num_blocks": 1,
    }
    overlays = [
        OmegaConf.load(ROOT / "integration_tests" / "numerics" / "configs" / o)
        if isinstance(o, str)
        else o
        for o in VARIANTS[variant]
    ]
    return OmegaConf.merge(cf, *overlays, tiny, overrides)


def _model(cf, seed=0):
    torch.manual_seed(seed)
    return Model(cf, *DATASET_SIZES).create()


def _params(model):
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def _fill_nan(model):
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(math.nan)


def _check_same_init(plain, reset):
    """Same constants, and the same mean and std for randomly initialised parameters."""
    assert plain.keys() == reset.keys()
    for name, p in plain.items():
        q = reset[name]
        assert not torch.isnan(q).any(), f"{name} not initialised by reset_parameters"
        if p.numel() == 1 or float(p.std()) == 0.0:
            assert torch.equal(p, q), name
        elif p.numel() >= 256:
            assert float(q.std()) == pytest.approx(float(p.std()), rel=0.25), name
            assert abs(float(q.mean() - p.mean())) < 0.25 * float(p.std()), name


@pytest.mark.parametrize("variant", VARIANTS)
def test_reset_parameters_matches_construction(variant):
    cf = _cfg(variant)
    plain = _params(_model(cf))
    with torch.device("meta"):
        model = Model(cf, *DATASET_SIZES).create()
    model.to_empty(device="cpu")
    _fill_nan(model)
    model.reset_parameters()
    _check_same_init(plain, _params(model))


def _fsdp_worker(rank, init_file, out_file):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor import DTensor

    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD_SIZE
    )
    # as init_model_and_shard: meta -> shard -> to_empty -> reset_parameters
    with torch.device("meta"):
        model = Model(_cfg("registers_swiglu_rmsnorm"), *DATASET_SIZES).create()
    mesh = init_device_mesh("cpu", (WORLD_SIZE,))
    for module in model.forecast_engine.fe_blocks:
        fully_shard(module, mesh=mesh)
    fully_shard(model, mesh=mesh)
    model.to_empty(device="cpu")
    _fill_nan(model)
    model.reset_parameters()

    assert all(isinstance(p, DTensor) for p in model.parameters())
    params = {n: p.full_tensor().detach().clone() for n, p in model.named_parameters()}
    if rank == 0:
        torch.save(params, out_file)
    dist.destroy_process_group()


def test_reset_parameters_fsdp(tmp_path):
    out_file = tmp_path / "params.pt"
    mp.spawn(
        _fsdp_worker, args=(str(tmp_path / "init"), str(out_file)), nprocs=WORLD_SIZE, join=True
    )
    _check_same_init(_params(_model(_cfg("registers_swiglu_rmsnorm"))), torch.load(out_file))
