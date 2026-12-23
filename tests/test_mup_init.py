# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""muP init (model/mup.py) and the reset_parameters path it builds on. Tiny models on CPU."""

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
from weathergen.model import mup  # noqa: E402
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


def _cfg(s=1, variant="default", **overrides):
    cf = OmegaConf.load(ROOT / "config" / "default_config.yml")
    cf.streams = load_streams(ROOT / "config" / "streams" / "era5_1deg")
    # channel lists are normally set by the data sampler
    for stream in cf.streams.values():
        stream.train_source_channels = [f"c{i}" for i in range(DATASET_SIZES[0][0])]
        stream.train_target_channels = [f"c{i}" for i in range(DATASET_SIZES[1][0])]
    tiny = {
        "stage": "train",
        "healpix_level": 2,
        "ae_global_dim_embed": 64 * s,
        "ae_local_dim_embed": 32 * s,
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
        "mup_init": {
            "enabled": True,
            "base_dims": {"ae_global_dim_embed": 64, "ae_local_dim_embed": 32},
        },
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


def _infos(cf):
    return mup.classify_model_params(cf, DATASET_SIZES, cf.mup_init)


def _params(model):
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def _fixed_dims(cf):
    return mup.shape_affecting_keys(cf, DATASET_SIZES, exclude=set(mup.width_keys(cf.mup_init)))


# reset_parameters path


@pytest.mark.parametrize("variant", VARIANTS)
def test_reset_parameters_matches_construction(variant):
    """meta -> to_empty -> reset_parameters (DDP + FSDP) gives the init of plain construction."""
    cf = _cfg(2, variant)
    plain = _params(_model(cf))
    with torch.device("meta"):
        model = Model(cf, *DATASET_SIZES).create()
    model.to_empty(device="cpu")
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(math.nan)
    model.reset_parameters()

    for name, q in _params(model).items():
        p = plain[name]
        assert not torch.isnan(q).any(), f"{name} not initialised by reset_parameters"
        if p.numel() == 1 or float(p.std()) == 0.0:
            assert torch.equal(p, q), name  # zeros and constants
        elif p.numel() >= 256:
            assert float(q.std()) == pytest.approx(float(p.std()), rel=0.25), name
            assert abs(float(q.mean() - p.mean())) < 0.25 * float(p.std()), name


# classification


def test_classification():
    infos1, infos2 = _infos(_cfg(1)), _infos(_cfg(2))
    by_class = {c: {n for n, i in infos1.items() if i.cls == c} for c in mup.MUP_CLASSES}
    assert any("ae_global_engine" in n and "proj_heads_q" in n for n in by_class["hidden"])
    assert any("forecast_engine" in n for n in by_class["hidden"])
    # stream embedding and decoder have a fixed width
    assert any("embed_engine" in n for n in by_class["input"])
    assert any("target_token_engines" in n for n in by_class["output"])
    assert "encoder.q_cells" in by_class["vector"]
    assert all(i.cls == "vector" for i in infos1.values() if i.is_bias or i.is_norm)

    # the class does not depend on the width, and the base fan_in is recovered from s = 2
    assert infos1.keys() == infos2.keys()
    for name, i2 in infos2.items():
        assert i2.cls == infos1[name].cls, name
        if i2.fan_in is not None:
            assert i2.base_fan_in == pytest.approx(infos1[name].fan_in), name


def test_derive_width_scale():
    assert [mup.derive_width_scale(_cfg(s), _cfg().mup_init) for s in (1, 2)] == [1.0, 2.0]
    with pytest.raises(ValueError, match="common factor"):
        mup.derive_width_scale(_cfg(2, ae_local_dim_embed=32), _cfg().mup_init)
    nested = {"base_dims": {"a": 1, "diffusion": {"d": 2}, "streams": {"*": {"e": 3}}}}
    assert mup.width_keys(nested) == {"a": 1, "diffusion.d": 2, "streams.*.e": 3}


def test_canonical_param_name():
    assert mup.canonical_param_name("module.encoder.q_cells") == "encoder.q_cells"
    assert mup.canonical_param_name("encoder.module.weight") == "encoder.module.weight"


def test_check_fixed_dims():
    cf = _cfg(1)
    before = OmegaConf.to_container(cf)
    state = torch.random.get_rng_state()
    found = _fixed_dims(cf)
    # neither the config nor the random stream is touched
    assert OmegaConf.to_container(cf) == before
    assert torch.equal(state, torch.random.get_rng_state())

    assert found["streams.ERA5.embed.dim_embed"] == cf.streams.ERA5.embed.dim_embed
    assert not {"ae_global_dim_embed", "ae_global_num_blocks", "fe_num_blocks"} & found.keys()

    with pytest.raises(ValueError, match="ae_global_mlp_hidden_factor=2 changes parameter shapes"):
        mup.check_fixed_dims(cf, DATASET_SIZES, cf.mup_init)
    for s in (1, 2):
        cf = _cfg(s, mup_init={"fixed_dims": found})
        assert mup.check_fixed_dims(cf, DATASET_SIZES, cf.mup_init) == found
    # changing a dimension that is declared fixed is caught
    cf = _cfg(
        2,
        mup_init={"fixed_dims": found},
        streams={"ERA5": {"embed": {"dim_embed": 512}}},
    )
    with pytest.raises(ValueError, match="streams.ERA5.embed.dim_embed=512 but .* declares 256"):
        mup.check_fixed_dims(cf, DATASET_SIZES, cf.mup_init)


def test_check_fixed_dims_covers_latent_heads():
    """The heads' dimensions are set in training_config.losses."""
    found = _fixed_dims(_cfg(1, "jepa"))
    head = "training_config.losses.student-teacher.loss_fcts.JEPA"
    assert found[f"{head}.out_dim"] == 128
    assert found[f"{head}.intermediate_dim"] == 64
    assert "training_config.deep_ssl.fusion_hidden_factor" in found


# init


def _check_init(model, infos, before, init_std, vector_init_std):
    """Values of each class, normalised by the target std and pooled, are N(0, 1)."""
    normalised = {}
    for name, p in _params(model).items():
        info, p0 = infos[name], before[name]
        if info.is_norm or info.cls == "finite" or not p0.any():
            assert torch.equal(p, p0), name
            continue
        if info.is_bias:
            assert not p.any(), name
            continue
        assert not torch.equal(p, p0), f"{name} not re-drawn"
        std = {
            "hidden": init_std / math.sqrt(info.fan_in or 1),
            "input": init_std / math.sqrt(info.fan_in or 1),
            "output": init_std * math.sqrt(info.base_fan_in or 1) / (info.fan_in or 1),
            "vector": vector_init_std,
        }[info.cls]
        normalised.setdefault(info.cls, []).append(p.flatten() / std)
    assert {"hidden", "input", "output", "vector"} <= normalised.keys()
    for cls, values in normalised.items():
        values = torch.cat(values)
        n = values.numel()  # 4-sigma sampling tolerances
        assert float(values.std()) == pytest.approx(1.0, abs=max(0.02, 4 / math.sqrt(2 * n))), cls
        assert abs(float(values.mean())) < 4 / math.sqrt(n), cls


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("s", [1, 2])
def test_mup_init(s, variant):
    cf = _cfg(s, variant)
    model, infos = _model(cf), _infos(cf)
    assert dict(model.named_parameters()).keys() == infos.keys()
    before = _params(model)
    mup.apply_mup_init(model, infos, init_std=0.5, vector_init_std=0.02)
    _check_init(model, infos, before, 0.5, 0.02)


def test_mup_init_seed_frozen_and_zero_output():
    cf = _cfg(2)
    infos, results = _infos(cf), []
    for _ in range(2):
        model = _model(cf)
        model.encoder.q_cells.requires_grad = False
        q_cells = model.encoder.q_cells.clone()
        torch.manual_seed(5)
        mup.apply_mup_init(model, infos, output_init="zero")
        assert torch.equal(model.encoder.q_cells, q_cells)
        results.append(_params(model))
    for name, p in results[0].items():
        assert torch.equal(p, results[1][name]), name
        if infos[name].cls == "output":
            assert not p.any(), name


def test_init_mup():
    cf = _cfg(2)
    cf.mup_init.fixed_dims = _fixed_dims(cf)
    model = _model(cf)
    before = _params(model)
    infos = mup.init_mup(model, cf, DATASET_SIZES)
    _check_init(model, infos, before, cf.mup_init.init_std, cf.mup_init.vector_init_std)
    with pytest.raises(ValueError, match="base_dims"):
        cf.mup_init.base_dims = None
        mup.init_mup(model, cf, DATASET_SIZES)


def _worker(rank, init_file, mode, out_file):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor import DTensor

    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD_SIZE
    )
    cf = _cfg(2, "registers_swiglu_rmsnorm")
    infos = _infos(cf)
    if mode == "ddp":
        model = torch.nn.parallel.DistributedDataParallel(_model(cf, seed=rank))
    else:
        # as init_model_and_shard: meta -> shard -> to_empty -> reset_parameters
        with torch.device("meta"):
            model = Model(cf, *DATASET_SIZES).create()
        mesh = init_device_mesh("cpu", (WORLD_SIZE,))
        for module in model.forecast_engine.fe_blocks:
            fully_shard(module, mesh=mesh)
        fully_shard(model, mesh=mesh)
        model.to_empty(device="cpu")
        with torch.no_grad():
            for p in model.parameters():
                p.fill_(math.nan)
        model.reset_parameters()
    torch.manual_seed(rank)  # every rank starts from a different random state
    mup.apply_mup_init(model, infos)

    num_dtensors, bad = 0, []
    for name, p in model.named_parameters():
        if isinstance(p, DTensor):
            num_dtensors += 1
            p = p.full_tensor()
        gathered = [torch.empty_like(p) for _ in range(WORLD_SIZE)]
        dist.all_gather(gathered, p.detach().contiguous())
        if not torch.equal(gathered[0], gathered[1]):  # also catches NaN
            bad.append(name)
    if rank == 0:
        torch.save({"bad": bad, "num_dtensors": num_dtensors}, out_file)
    dist.destroy_process_group()


@pytest.mark.parametrize("mode", ["ddp", "fsdp"])
def test_mup_init_identical_across_ranks(tmp_path, mode):
    out_file = tmp_path / "result.pt"
    mp.spawn(
        _worker, args=(str(tmp_path / "init"), mode, str(out_file)), nprocs=WORLD_SIZE, join=True
    )
    result = torch.load(out_file)
    assert result["bad"] == []
    assert (result["num_dtensors"] > 0) == (mode == "fsdp")
