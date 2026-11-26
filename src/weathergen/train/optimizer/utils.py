# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import torch

from weathergen.train.optimizer.optimizer import AdamW, GroupedAdamW, Muon

_OPTIMIZER_CLASSES = {"adamw": AdamW, "muon": Muon}


PARAMETRIZATIONS = ("sp", "mup")
WEIGHT_DECAY_MODES = ("coupled", "lr_independent")
WEIGHT_DECAY_EXCLUDE = ("norm", "bias", "vector")


def needs_param_groups(optimizer_cfg) -> bool:
    """
    True if the optimizer needs per-group lr / weight decay (GroupedAdamW): muP, weight decay
    exclusions or weight_decay_mode "lr_independent". Also validates the related options.
    """
    parametrization = optimizer_cfg.get("parametrization", "sp")
    wd_mode = optimizer_cfg.get("weight_decay_mode", "coupled")
    exclude = list(optimizer_cfg.get("weight_decay_exclude", None) or [])
    assert parametrization in PARAMETRIZATIONS, f"unknown parametrization {parametrization}"
    assert wd_mode in WEIGHT_DECAY_MODES, f"unknown weight_decay_mode {wd_mode}"
    assert all(k in WEIGHT_DECAY_EXCLUDE for k in exclude), (
        f"weight_decay_exclude {exclude} must be a subset of {WEIGHT_DECAY_EXCLUDE}"
    )
    assert "vector" not in exclude or parametrization == "mup", (
        'weight_decay_exclude "vector" needs parametrization "mup"'
    )
    return parametrization == "mup" or wd_mode == "lr_independent" or bool(exclude)


def build_optimizer(
    model: torch.nn.Module,
    optimizer_cfg,
    shared_lr_cfg,
    kappa: float | None,
    param_infos=None,
    lr_peak_scale: float | None = None,
):
    """
    Builds the optimizer(s) for a model, according to optimizer_cfg.name ("adamw" or "muon").
    Returns an AdamW, Muon or GroupedAdamW instance, exposing .optimizers, .optimizer_names,
    .lr_cfgs and .muon_effective_lr_factor.

    kappa scales adamw betas/eps with the batch size (None: as configured, see the
    batch_size_scaling option). With parametrization "mup", weight_decay_mode "lr_independent" or
    weight_decay_exclude, a GroupedAdamW (one AdamW per (lr multiplier, weight decay)) is built;
    param_infos (from mup.setup_mup) is required for muP. lr_peak_scale (the scheduler's lr scale)
    is required for "lr_independent". Otherwise the optimizer is the single AdamW / Muon.
    """
    optimizer_name = optimizer_cfg.get("name", "adamw").lower()
    assert optimizer_name in _OPTIMIZER_CLASSES, (
        f"Unsupported optimizer '{optimizer_name}', expected one of {list(_OPTIMIZER_CLASSES)}"
    )
    if needs_param_groups(optimizer_cfg):
        if optimizer_name != "adamw":
            raise NotImplementedError(
                "parametrization mup, weight_decay_exclude and weight_decay_mode lr_independent "
                f"are only implemented for adamw, not {optimizer_name}"
            )
        if optimizer_cfg.get("parametrization", "sp") == "mup":
            assert param_infos is not None, "parametrization mup needs param_infos"
        return GroupedAdamW(
            model, optimizer_cfg, shared_lr_cfg, kappa, param_infos, lr_peak_scale=lr_peak_scale
        )
    return _OPTIMIZER_CLASSES[optimizer_name](model, optimizer_cfg, shared_lr_cfg, kappa)
