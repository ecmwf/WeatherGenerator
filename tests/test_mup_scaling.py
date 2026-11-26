# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""muP parameter classification, grouped AdamW, weight decay modes and scaling accounting.

Builds a tiny WeatherGenerator model on CPU (healpix level 2, small widths).
"""

import math
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from weathergen.train.optimizer import AdamW, GroupedAdamW, build_optimizer
from weathergen.utils.scaling import effective_data

CONFIG_DIR = Path(__file__).parents[1] / "config"
# fake dataset sizes: (sources_size, targets_num_channels, targets_coords_size)
# (small source size so that the per-channel unembed, ae_local_dim_embed // channels, is non-empty)
DATASET_SIZES = ([16], [12], [12 + 5 * 3 * 5 + 3 * 8 + 6])
KAPPA = 4.0


def _cfg(s: float = 1.0, **overrides):
    from weathergen.common.config import load_streams

    cf = OmegaConf.load(CONFIG_DIR / "default_config.yml")
    cf.streams = load_streams(CONFIG_DIR / "streams" / "era5_1deg")
    # channel lists are normally set by the data sampler; the decoder is only built for streams
    # with target channels
    for stream in cf.streams.values():
        stream.train_source_channels = [f"c{i}" for i in range(DATASET_SIZES[0][0])]
        stream.train_target_channels = [f"c{i}" for i in range(DATASET_SIZES[1][0])]
    tiny = {
        "healpix_level": 2,
        # not in default_config.yml on this branch, but needed by transformer stream embeddings
        "embed_orientation": "channels",
        "ae_global_dim_embed": int(64 * s),
        "ae_local_dim_embed": int(32 * s),
        "ae_local_num_heads": None,
        "ae_local_head_dim": 16,
        "ae_global_num_heads": None,
        "ae_global_head_dim": 16,
        "fe_num_heads": None,
        "fe_head_dim": 16,
        "ae_adapter_num_heads": None,
        "ae_adapter_embed": 16,
        "ae_local_num_blocks": 1,
        "ae_global_num_blocks": 1,
        "fe_num_blocks": 1,
        "with_fsdp": False,
        "training_config": {
            "optimizer": {
                "parametrization": "mup",
                "mup": {"base_dims": {"ae_global_dim_embed": 64, "ae_local_dim_embed": 32}},
            }
        },
    }
    return OmegaConf.merge(cf, tiny, overrides)


def _model(cf):
    pytest.importorskip("flash_attn")  # weathergen.model imports it at module level
    from weathergen.model.model import Model

    torch.manual_seed(0)
    return Model(cf, *DATASET_SIZES).create()


def _infos(cf):
    from weathergen.train.optimizer.mup import classify_model_params

    return classify_model_params(cf, DATASET_SIZES, cf.training_config.optimizer.mup)


def _by_class(infos):
    out = {}
    for info in infos.values():
        out.setdefault(info.cls, []).append(info)
    return out


def _build(model, cf, infos):
    opt_cfg = cf.training_config.optimizer
    lr_cfg = cf.training_config.learning_rate_scheduling
    return build_optimizer(model, opt_cfg, lr_cfg, KAPPA, infos)


def test_effective_data():
    assert effective_data(1000, 1, 15.0) == pytest.approx(1000)
    assert effective_data(1000, 5, 15.0) == pytest.approx(1000 * (1 + 15 * (1 - math.exp(-4 / 15))))
    assert effective_data(1000, 1e6, 15.0) == pytest.approx(1000 * 16)
    # few repetitions are almost as good as new data
    assert effective_data(1000, 2, 15.0) == pytest.approx(2000, rel=0.04)


def test_sp_path_unchanged():
    cf = OmegaConf.load(CONFIG_DIR / "default_config.yml")
    opt_cfg = cf.training_config.optimizer
    lr_cfg = cf.training_config.learning_rate_scheduling
    model = torch.nn.Sequential(
        torch.nn.Linear(8, 16), torch.nn.LayerNorm(16), torch.nn.Linear(16, 4)
    )
    built = build_optimizer(model, opt_cfg, lr_cfg, KAPPA)
    assert type(built) is AdamW
    assert built.optimizer_names == ["adamw"] and built.lr_cfgs == [lr_cfg]
    (opt,) = built.optimizers
    (group,) = opt.param_groups
    assert group["params"] == list(model.parameters())
    # same hyperparameters as before (kappa-scaled betas / eps)
    assert group["lr"] == lr_cfg.lr_start
    assert group["weight_decay"] == opt_cfg.weight_decay
    assert group["betas"] == (1.0 - KAPPA * (1.0 - 0.975), max(0.9, 1.0 - KAPPA * (1.0 - 0.9875)))
    assert group["eps"] == pytest.approx(2e-08 / 2.0)
    assert group["fused"] is True


def test_muon_mup_not_implemented():
    cf = OmegaConf.load(CONFIG_DIR / "default_config.yml")
    opt_cfg = OmegaConf.merge(
        cf.training_config.optimizer, {"name": "muon", "parametrization": "mup"}
    )
    lr_cfg = cf.training_config.learning_rate_scheduling
    with pytest.raises(NotImplementedError):
        build_optimizer(torch.nn.Linear(2, 2), opt_cfg, lr_cfg, 1)


def test_resolve_num_heads():
    from weathergen.model.utils import resolve_num_heads

    cf = resolve_num_heads(_cfg(2.0))
    assert cf.ae_global_num_heads == 128 // 16
    assert cf.ae_local_num_heads == 64 // 16
    assert cf.fe_num_heads == 128 // 16
    assert cf.ae_adapter_num_heads == 128 // 16
    # explicit head counts are kept
    assert cf.ae_aggregation_num_heads == 32


def test_classification_at_base():
    infos = _infos(_cfg(1.0))
    classes = _by_class(infos)
    for c in ("hidden", "input", "output", "vector"):
        assert len(classes.get(c, [])) > 0, c
    # at s = base all multipliers are 1
    assert all(i.lr_mult == 1.0 for i in infos.values())
    # spot checks
    hidden = {i.name for i in classes["hidden"]}
    assert any("ae_global_engine" in n and "proj_heads_q" in n for n in hidden)
    assert any("forecast_engine" in n for n in hidden)
    assert infos["encoder.q_cells"].cls == "vector"
    # biases and norm parameters are never matrices
    assert all(i.cls == "vector" for i in infos.values() if i.is_bias or i.is_norm)
    # the decoder (fixed stream width) reads the global latent: fan_in scales, fan_out not
    assert any("target_token_engines" in i.name for i in classes["output"])
    # stream embedding (fixed width) projects into the local width
    assert any("embed_engine" in i.name for i in classes["input"])


def test_classification_at_2x():
    infos1, infos2 = _infos(_cfg(1.0)), _infos(_cfg(2.0))
    assert infos1.keys() == infos2.keys()
    for name, i2 in infos2.items():
        assert i2.cls == infos1[name].cls, name
        if i2.cls in ("hidden", "output"):
            assert i2.lr_mult == pytest.approx(0.5), name
            assert i2.base_fan_in == pytest.approx(infos1[name].fan_in), name
        else:
            assert i2.lr_mult == 1.0, name


def test_grouped_adamw_groups():
    for s_ in (1.0, 2.0):
        cf = _cfg(s_)
        model = _model(cf)
        built = _build(model, cf, _infos(cf))
        assert type(built) is GroupedAdamW
        # every parameter exactly once
        grouped = [p for opt in built.optimizers for g in opt.param_groups for p in g["params"]]
        assert sorted(map(id, grouped)) == sorted(map(id, model.parameters()))
        # base lr group first, peak lrs = lr_max * multiplier
        assert built.group_meta[0]["lr_mult"] == 1.0
        lr_max = cf.training_config.learning_rate_scheduling.lr_max
        for meta, lr_cfg in zip(built.group_meta, built.lr_cfgs, strict=True):
            assert lr_cfg.lr_max == pytest.approx(lr_max * meta["lr_mult"])
        if s_ == 2.0:
            assert sorted({m["lr_mult"] for m in built.group_meta}) == [0.5, 1.0]


def test_coupled_wd_mup_lrs():
    cf = _cfg(2.0, training_config={"optimizer": {"weight_decay_mode": "coupled"}})
    built = _build(_model(cf), cf, _infos(cf))
    assert {opt.param_groups[0]["weight_decay"] for opt in built.optimizers} == {0.1}


def test_exclude_vectors_norm_and_bias_wd_zero():
    cf = _cfg(
        2.0, training_config={"optimizer": {"weight_decay_exclude": ["norm", "bias", "vector"]}}
    )
    infos = _infos(cf)
    assert any(i.is_norm for i in infos.values())  # norm_affine default True: norms have gains
    model = _model(cf)
    built = _build(model, cf, infos)
    wd_of = {
        id(p): opt.param_groups[0]["weight_decay"]
        for opt in built.optimizers
        for p in opt.param_groups[0]["params"]
    }
    for name, p in model.named_parameters():
        info = infos[name]
        if info.is_norm or info.is_bias or info.cls == "vector":
            assert wd_of[id(p)] == 0.0, name
        else:
            assert wd_of[id(p)] > 0.0, name


def test_norm_affine_false_no_norm_params():
    from weathergen.model.norms import RMSNorm

    cf = _cfg(1.0, norm_affine=False)
    model = _model(cf)
    norm_types = (torch.nn.LayerNorm, RMSNorm)
    norms = [m for m in model.modules() if isinstance(m, norm_types)]
    assert norms
    assert all(len(list(m.parameters(recurse=False))) == 0 for m in norms)
    assert not any(i.is_norm for i in _infos(cf).values())


def test_derive_width_scale():
    from weathergen.train.optimizer.mup import derive_width_scale

    mup = _cfg(1.0).training_config.optimizer.mup
    assert derive_width_scale(_cfg(1.0), mup) == 1.0
    assert derive_width_scale(_cfg(2.0), mup) == 2.0
    assert derive_width_scale(_cfg(0.5), mup) == 0.5
    # width dims not scaled together
    with pytest.raises(ValueError, match="common factor"):
        derive_width_scale(_cfg(2.0, ae_local_dim_embed=32), mup)
    # without base_dims the config is the base
    assert derive_width_scale(_cfg(2.0), {}) == 1.0
    # a set width key without base value
    with pytest.raises(ValueError, match="no base value"):
        derive_width_scale(_cfg(2.0), {"base_dims": {"ae_global_dim_embed": 64}})


def test_lr_independent_weight_decay():
    from weathergen.train.lr_scheduler import LearningRateScheduler, parallel_lr_scale

    per_step, batch_size, world_size = 1e-5, 1, 4
    shrinks = []
    for lr_max in (5e-5, 2e-4):
        for s in (1.0, 2.0):
            cf = _cfg(
                s,
                training_config={
                    "learning_rate_scheduling": {"lr_max": lr_max},
                    "optimizer": {
                        "weight_decay_mode": "lr_independent",
                        "weight_decay_per_step": per_step,
                        "weight_decay_exclude": ["norm", "bias", "vector"],
                    },
                },
            )
            infos = _infos(cf)
            model = _model(cf)
            lr_cfg = cf.training_config.learning_rate_scheduling
            scale = parallel_lr_scale(lr_cfg.parallel_scaling_policy, batch_size, world_size)
            built = build_optimizer(
                model, cf.training_config.optimizer, lr_cfg, 4.0, infos, lr_peak_scale=scale
            )
            for opt, g_lr_cfg in zip(built.optimizers, built.lr_cfgs, strict=True):
                sched = LearningRateScheduler(opt, batch_size, world_size, 0, 10_000, g_lr_cfg)
                wd = opt.param_groups[0]["weight_decay"]
                ids = {id(q) for q in opt.param_groups[0]["params"]}
                members = [infos[n] for n, p in model.named_parameters() if id(p) in ids]
                if wd == 0.0:
                    assert all(i.cls == "vector" or i.is_norm or i.is_bias for i in members)
                else:
                    # torch AdamW shrink per step at peak lr: lr_peak * wd
                    shrinks.append(sched.lr_max_scaled * wd)
    assert len(shrinks) >= 4
    assert shrinks == pytest.approx([per_step] * len(shrinks), rel=1e-12)


def _check_mup_init(model, infos, before, zeroed, init_std, vector_init_std):
    """
    Per-class muP init, with each class's values normalised by its target std and pooled.
    Returns the pooled raw values of the input class.
    """
    normalised, raw_input = {}, []
    for name, p in model.named_parameters():
        info, p, p0 = infos[name], p.detach(), before[name]
        if info.is_norm or info.cls == "finite":
            assert torch.equal(p, p0), name  # model's own init kept
        elif name in zeroed or info.is_bias:
            assert not p.any(), name
        else:
            assert not torch.equal(p, p0), f"{name} not re-drawn"
            if info.cls in ("hidden", "input"):
                target = init_std / math.sqrt(info.fan_in)
            elif info.cls == "output":
                target = init_std * math.sqrt(info.base_fan_in) / info.fan_in
            else:
                target = vector_init_std
            normalised.setdefault(info.cls, []).append(p.flatten() / target)
            if info.cls == "input":
                raw_input.append(p.flatten())
    for cls, values in normalised.items():
        values = torch.cat(values)
        n = values.numel()  # 4-sigma sampling tolerances
        assert float(values.std()) == pytest.approx(1.0, abs=max(0.02, 4 / math.sqrt(2 * n))), cls
        assert abs(float(values.mean())) < 4 / math.sqrt(n), cls
    return torch.cat(raw_input)


def test_mup_init():
    from weathergen.train.optimizer.mup import apply_mup_init

    input_values = {}
    for s in (1.0, 2.0):
        cf = _cfg(s)
        infos = _infos(cf)
        model = _model(cf)
        # an all-zero init (like AdaLN-zero modulation) stays zero
        zeroed = next(n for n, i in infos.items() if i.cls == "hidden" and not i.is_bias)
        with torch.no_grad():
            dict(model.named_parameters())[zeroed].zero_()
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        counts = apply_mup_init(model, infos, init_std=0.5, vector_init_std=0.02)
        assert counts[("hidden", "kept_zero")] == 1
        assert counts[("vector", "normal")] > 0 and counts[("vector", "zero")] > 0  # q_cells, bias
        input_values[s] = _check_mup_init(model, infos, before, {zeroed}, 0.5, 0.02)
    # input init does not change with width (fan_in is fixed)
    std_1, std_2 = float(input_values[1.0].std()), float(input_values[2.0].std())
    assert std_2 == pytest.approx(std_1, rel=0.1)

    # same seed -> same init; zero output init
    cf = _cfg(2.0)
    infos = _infos(cf)
    models = []
    for _ in range(2):
        model = _model(cf)
        torch.manual_seed(5)
        apply_mup_init(model, infos, output_init="zero")
        models.append(model)
    for (name, p), q in zip(models[0].named_parameters(), models[1].parameters(), strict=True):
        assert torch.equal(p, q), name
        if infos[name].cls == "output":
            assert not p.any(), name


def _sp_model():
    return torch.nn.Sequential(
        torch.nn.Linear(8, 16), torch.nn.LayerNorm(16), torch.nn.Linear(16, 4)
    )


def _sp_cfg(**optimizer):
    cf = OmegaConf.load(CONFIG_DIR / "default_config.yml")
    return OmegaConf.merge(cf.training_config, {"optimizer": optimizer})


def _wd_by_name(built, model):
    wd_of = {
        id(p): opt.param_groups[0]["weight_decay"]
        for opt in built.optimizers
        for p in opt.param_groups[0]["params"]
    }
    return {name: wd_of[id(p)] for name, p in model.named_parameters()}


def test_weight_decay_exclude_sp_without_classification():
    model = _sp_model()
    for exclude, zero in (
        (["norm", "bias"], {"0.bias", "1.weight", "1.bias", "2.bias"}),
        (["norm"], {"1.weight", "1.bias"}),
        (["bias"], {"0.bias", "1.bias", "2.bias"}),
    ):
        cfg = _sp_cfg(weight_decay_exclude=exclude)
        built = build_optimizer(model, cfg.optimizer, cfg.learning_rate_scheduling, KAPPA)
        assert type(built) is GroupedAdamW and built.group_meta[0]["classes"] == {}
        wds = _wd_by_name(built, model)
        assert {n for n, wd in wds.items() if wd == 0.0} == zero, exclude
        assert {wd for n, wd in wds.items() if n not in zero} == {0.1}


def test_weight_decay_exclude_validation():
    lr = _sp_cfg().learning_rate_scheduling
    with pytest.raises(AssertionError, match="vector"):
        build_optimizer(_sp_model(), _sp_cfg(weight_decay_exclude=["vector"]).optimizer, lr, KAPPA)
    with pytest.raises(AssertionError, match="subset"):
        build_optimizer(_sp_model(), _sp_cfg(weight_decay_exclude=["foo"]).optimizer, lr, KAPPA)
    with pytest.raises(AssertionError, match="weight_decay_mode"):
        build_optimizer(_sp_model(), _sp_cfg(weight_decay_mode="independent").optimizer, lr, KAPPA)


def test_batch_size_scaling_off():
    from weathergen.train.lr_scheduler import LearningRateScheduler

    per_step = 1e-5
    cf = _cfg(
        2.0,
        training_config={
            "learning_rate_scheduling": {"lr_max": 1e-4},
            "optimizer": {
                "batch_size_scaling": False,
                "weight_decay_mode": "lr_independent",
                "weight_decay_per_step": per_step,
                "adamw": {"beta1": 0.9, "beta2": 0.8, "eps": 1e-6},
            },
        },
    )
    infos, model = _infos(cf), _model(cf)
    lr_cfg = cf.training_config.learning_rate_scheduling
    # what the trainer passes for batch_size_scaling False: kappa None, lr scale 1
    built = build_optimizer(
        model, cf.training_config.optimizer, lr_cfg, None, infos, lr_peak_scale=1.0
    )
    for opt, g_lr_cfg, meta in zip(built.optimizers, built.lr_cfgs, built.group_meta, strict=True):
        group = opt.param_groups[0]
        assert group["betas"] == (0.9, 0.8) and group["eps"] == 1e-6  # as configured, no clamping
        sched = LearningRateScheduler(opt, 1, 4, 0, 10_000, g_lr_cfg, lr_scale=1.0)
        peak = lr_cfg.lr_max * meta["lr_mult"]
        assert sched.lr_max_scaled == pytest.approx(peak)
        assert group["weight_decay"] == pytest.approx(per_step / peak)
    assert {m["lr_mult"] for m in built.group_meta} == {0.5, 1.0}


def test_attention_flop_counter(monkeypatch):
    pytest.importorskip("flash_attn")
    from weathergen.model import attention as att_mod
    from weathergen.utils.scaling import AttentionFlopCounter

    monkeypatch.setattr(att_mod, "flash_attn_func", lambda q, k, v, **kw: q)
    monkeypatch.setattr(att_mod, "flash_attn_varlen_func", lambda q, k, v, *a, **kw: q)
    b, n, h, d = 2, 10, 4, 8
    q = torch.zeros(b, n, h, d, requires_grad=True)
    with AttentionFlopCounter(torch.nn.Module()) as c:
        att_mod.flash_attn_func(q, q, q)
        lens = torch.tensor([0, 3, 8])  # sequences of 3 and 5 tokens
        qv = torch.zeros(8, h, d)
        with torch.no_grad():
            att_mod.flash_attn_varlen_func(qv, qv, qv, lens, lens, 5, 5)
    fwd_dense = 4 * b * n * n * h * d
    fwd_varlen = 4 * (3 * 3 + 5 * 5) * h * d
    assert c.fwd_flops == fwd_dense + fwd_varlen
    assert c.train_flops == 3 * fwd_dense + fwd_varlen
    # originals restored
    assert att_mod.flash_attn_func(q, q, q) is q
