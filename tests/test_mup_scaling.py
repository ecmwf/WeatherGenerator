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
from collections import Counter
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
                "weight_decay_mode": "independent",
                "mup": {
                    "base_dims": {"ae_global_dim_embed": 64, "ae_local_dim_embed": 32},
                    "base_width_scale": 1.0,
                },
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
    # sp + independent wd is identical too (all lr multipliers are 1)
    opt_cfg.weight_decay_mode = "independent"
    assert type(build_optimizer(model, opt_cfg, lr_cfg, KAPPA)) is AdamW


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


def _wd_lr_products(built):
    return [
        lr_cfg.lr_max * opt.param_groups[0]["weight_decay"]
        for opt, lr_cfg in zip(built.optimizers, built.lr_cfgs, strict=True)
    ]


def test_grouped_adamw_and_independent_wd():
    products = []
    for s in (1.0, 2.0):
        cf = _cfg(s)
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
        if s == 2.0:
            assert sorted({m["lr_mult"] for m in built.group_meta}) == [0.5, 1.0]
        products += _wd_lr_products(built)
    # lr * wd equal across groups and widths
    wd = 0.1
    assert products == pytest.approx([lr_max * wd] * len(products))


def test_coupled_wd_mup_lrs():
    cf = _cfg(2.0, training_config={"optimizer": {"weight_decay_mode": "coupled"}})
    built = _build(_model(cf), cf, _infos(cf))
    assert {opt.param_groups[0]["weight_decay"] for opt in built.optimizers} == {0.1}


def test_exclude_vectors_norm_and_bias_wd_zero():
    cf = _cfg(2.0, training_config={"optimizer": {"weight_decay_exclude_vectors": True}})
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
    # explicit width_scale must match
    assert derive_width_scale(_cfg(2.0), OmegaConf.merge(mup, {"width_scale": 2.0})) == 2.0
    with pytest.raises(ValueError, match="does not match"):
        derive_width_scale(_cfg(2.0), OmegaConf.merge(mup, {"width_scale": 1.0}))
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
                        "weight_decay_exclude_vectors": True,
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


def _std_ratio_ok(a, b, expected, tol=0.15):
    return abs(float(a.float().std()) / float(b.float().std()) / expected - 1.0) < tol


def test_mup_init():
    from weathergen.train.optimizer.mup import MUP_INIT_CLASSES, apply_mup_init, mup_init_factor

    # inits are recorded from the model code; with mup the forecast engine has the standard
    # Linear init, with sp N(0, 0.001)
    infos1 = _infos(_cfg(1.0))
    fe = [i for n, i in infos1.items() if n.startswith("forecast_engine") and i.cls == "hidden"]
    assert fe and all(i.init_fn == "kaiming_uniform_" for i in fe)
    sp_infos = _infos(_cfg(1.0, training_config={"optimizer": {"parametrization": "sp"}}))
    assert all(sp_infos[i.name].init_fn == "normal_" for i in fe)
    assert infos1["encoder.q_cells"].init_fn == "uniform_div_"
    assert all(i.init_fn is not None for i in infos1.values())

    # bit-identical to sp at the base width
    model1 = _model(_cfg(1.0))
    ref1 = {n: p.detach().clone() for n, p in model1.named_parameters()}
    counts = apply_mup_init(model1, infos1, "mup", "mup")
    assert not any(action == "rescaled" for (_, _, action) in counts)
    for name, p in model1.named_parameters():
        assert torch.equal(p, ref1[name]), name

    # 2x width: the factor is applied to every parameter, and the init scale relative to the base
    # model follows the class rule (analytically for all, empirically for large tensors)
    cf2 = _cfg(2.0)
    infos2 = _infos(cf2)
    model2 = _model(cf2)
    before2 = {n: p.detach().clone() for n, p in model2.named_parameters()}
    counts = apply_mup_init(model2, infos2, "mup", "mup")
    assert counts[("vector", "uniform_div_", "rescaled")] == 1  # q_cells
    assert counts[("vector", "uniform_", "rescaled")] > 0  # Linear biases
    checked = Counter()
    for name, p in model2.named_parameters():
        info, info1 = infos2[name], infos1[name]
        factor = mup_init_factor(info)
        torch.testing.assert_close(p.detach(), before2[name] * (factor or 1.0))
        if info.cls not in MUP_INIT_CLASSES or not info.init_scale:
            continue
        expected = {
            "input": 1.0,
            "vector": 1.0,
            "hidden": math.sqrt(info1.fan_in / info.fan_in) if info.fan_in else None,
            "output": info1.fan_in / info.fan_in if info.fan_in else None,
        }[info.cls]
        assert info.init_scale * factor / info1.init_scale == pytest.approx(expected), name
        checked[info.cls] += 1
        p1 = ref1[name]
        if p.numel() >= 256 and float(p1.float().std()) > 0.0:
            assert _std_ratio_ok(p.detach(), p1, expected), (name, info.init_fn)
    assert all(checked[c] > 0 for c in MUP_INIT_CLASSES)

    # init "sp" leaves everything alone
    model2 = _model(cf2)
    counts = apply_mup_init(model2, infos2, "sp", "sp")
    assert sum(counts.values()) == 0


def test_mup_init_guard():
    import dataclasses

    from weathergen.train.optimizer.mup import apply_mup_init

    cf2 = _cfg(2.0)
    infos = _infos(cf2)
    infos["encoder.q_cells"] = dataclasses.replace(
        infos["encoder.q_cells"], init_fn=None, init_scale=None, init_scale_base=None
    )
    with pytest.raises(ValueError, match="encoder.q_cells"):
        apply_mup_init(_model(cf2), infos)
    counts = apply_mup_init(_model(cf2), infos, allowlist=(r"^encoder\.q_cells$",))
    assert counts[("vector", "unknown", "allowlisted")] == 1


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
