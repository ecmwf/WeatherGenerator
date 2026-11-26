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
WEIGHT_DECAY_MODES = ("coupled", "independent", "lr_independent")


def needs_param_groups(optimizer_cfg) -> bool:
    """
    True if the optimizer needs per-parameter classification (mup.classify_model_params).

    sp with weight_decay_mode "independent" needs none: all lr multipliers are 1, so wd / 1 == wd.
    "lr_independent" always needs groups (wd 0 for excluded params, and wd depends on the peak lr).
    """
    parametrization = optimizer_cfg.get("parametrization", "sp")
    wd_mode = optimizer_cfg.get("weight_decay_mode", "coupled")
    assert parametrization in PARAMETRIZATIONS, f"unknown parametrization {parametrization}"
    assert wd_mode in WEIGHT_DECAY_MODES, f"unknown weight_decay_mode {wd_mode}"
    return (
        parametrization == "mup"
        or wd_mode == "lr_independent"
        or bool(optimizer_cfg.get("weight_decay_exclude_vectors", False))
    )


def build_optimizer(
    model: torch.nn.Module,
    optimizer_cfg,
    shared_lr_cfg,
    kappa: float,
    param_infos=None,
    lr_peak_scale: float | None = None,
):
    """
    Builds the optimizer(s) for a model, according to optimizer_cfg.name ("adamw" or "muon").
    Returns an AdamW, Muon or GroupedAdamW instance, exposing .optimizers, .optimizer_names,
    .lr_cfgs and .muon_effective_lr_factor.

    With parametrization "mup", weight_decay_mode "lr_independent" or weight_decay_exclude_vectors,
    param_infos (from mup.classify_model_params) is required and a GroupedAdamW (one AdamW per
    (lr multiplier, weight decay)) is built; otherwise the optimizer is exactly the previous single
    one. lr_peak_scale (the scheduler's parallel lr scale) is required for "lr_independent".
    """
    optimizer_name = optimizer_cfg.get("name", "adamw").lower()
    assert optimizer_name in _OPTIMIZER_CLASSES, (
        f"Unsupported optimizer '{optimizer_name}', expected one of {list(_OPTIMIZER_CLASSES)}"
    )
    if needs_param_groups(optimizer_cfg):
        if optimizer_name != "adamw":
            raise NotImplementedError(
                f"parametrization={optimizer_cfg.get('parametrization', 'sp')} / "
                "weight_decay_exclude_vectors are only implemented for adamw, "
                f"not {optimizer_name}"
            )
        assert param_infos is not None, "mup / weight_decay_exclude_vectors need param_infos"
        return GroupedAdamW(
            model, optimizer_cfg, shared_lr_cfg, kappa, param_infos, lr_peak_scale=lr_peak_scale
        )
    return _OPTIMIZER_CLASSES[optimizer_name](model, optimizer_cfg, shared_lr_cfg, kappa)
