# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import logging
from collections import Counter

import numpy as np
import torch
from omegaconf import OmegaConf

from weathergen.utils.distributed import is_root

logger = logging.getLogger(__name__)


def _adamw_betas_eps(optimizer_cfg, kappa: float | None) -> dict:
    """
    DDP-scaled adamw betas/eps, shared by AdamW and Muon (muon falls back to adamw for
    non-2D parameters). kappa None: no batch-size scaling, betas/eps as configured.

    https://www.cs.princeton.edu/~smalladi/blog/2024/01/22/SDEs-ScalingRules/
    aiming for beta1=0.9 and beta2=0.95 following the MAE paper https://arxiv.org/pdf/2111.06377
    """
    if kappa is None:
        return {
            "betas": (optimizer_cfg.adamw.beta1, optimizer_cfg.adamw.beta2),
            "eps": optimizer_cfg.adamw.get("eps", 2e-08),
        }
    # aiming for beta1 = 0.9 at one node, ie kappa=B=4
    beta1 = max(0.5, 1.0 - kappa * (1.0 - optimizer_cfg.adamw.beta1))
    # aiming for beta2 = 0.95 at one node, ie B=4
    beta2 = max(0.9, 1.0 - kappa * (1.0 - optimizer_cfg.adamw.beta2))
    eps = optimizer_cfg.adamw.get("eps", 2e-08) / np.sqrt(kappa)
    return {"betas": (beta1, beta2), "eps": eps}


def _scale_lr_cfg(lr_cfg, lr_max_override: float | None):
    """
    Rescale a learning_rate_scheduling config to a different peak lr, keeping the
    warmup/decay/cooldown timing and relative shape identical.
    """
    if lr_max_override is None:
        return lr_cfg
    scale = lr_max_override / lr_cfg.lr_max
    return OmegaConf.merge(
        lr_cfg,
        {
            "lr_start": lr_cfg.lr_start * scale,
            "lr_max": lr_max_override,
            "lr_final_decay": lr_cfg.lr_final_decay * scale,
            "lr_final": lr_cfg.lr_final * scale,
        },
    )


def _muon_adjust_lr_factor(shape, adjust_lr_fn: str) -> float:
    """
    Mirrors torch.optim.Muon's internal per-parameter lr-adjustment factor
    (torch/optim/_muon.py::_adjust_lr), so a representative effective lr can be logged.
    """
    a, b = shape[0], shape[1]
    if adjust_lr_fn == "match_rms_adamw":
        return 0.2 * max(a, b) ** 0.5
    return max(1.0, a / b) ** 0.5


class AdamW:
    """
    Single torch.optim.AdamW optimizer over all of the model's parameters.
    """

    def __init__(self, model: torch.nn.Module, optimizer_cfg, shared_lr_cfg, kappa: float):
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=shared_lr_cfg.lr_start,
            weight_decay=optimizer_cfg.weight_decay,
            fused=True,
            **_adamw_betas_eps(optimizer_cfg, kappa),
        )

        self.optimizers: list[torch.optim.Optimizer] = [optimizer]
        self.optimizer_names: list[str] = ["adamw"]
        self.lr_cfgs: list = [shared_lr_cfg]
        self.muon_effective_lr_factor: float | None = None


class Muon:
    """
    Muon optimizer for the model's 2D weight matrices (hidden layers), paired with a separate
    AdamW optimizer for all other (non-2D) parameters -- biases, norms, ... -- as recommended by
    https://kellerjordan.github.io/posts/muon/ (torch.optim.Muon also hard-requires exactly 2D
    tensors and raises ValueError otherwise, e.g. for a [1, 1, 2048] param).
    """

    def __init__(self, model: torch.nn.Module, optimizer_cfg, shared_lr_cfg, kappa: float):
        muon_cfg = optimizer_cfg.muon
        muon_params = [p for p in model.parameters() if p.requires_grad and p.ndim == 2]
        adamw_params = [p for p in model.parameters() if p.requires_grad and p.ndim != 2]

        muon_lr_cfg = _scale_lr_cfg(shared_lr_cfg, muon_cfg.get("lr_max", None))
        adjust_lr_fn = muon_cfg.get("adjust_lr_fn", None) or "original"
        self.muon_effective_lr_factor: float = float(
            np.median([_muon_adjust_lr_factor(p.shape, adjust_lr_fn) for p in muon_params])
        )

        if is_root():
            logger.info(
                f"Using muon optimizer: {len(muon_params)} params (ndim == 2) via muon, "
                f"{len(adamw_params)} params (ndim != 2) via adamw, "
                f"muon lr_max={muon_lr_cfg.lr_max:.3g} "
                f"(adamw lr_max={shared_lr_cfg.lr_max:.3g}), "
                f"median {adjust_lr_fn} factor={self.muon_effective_lr_factor:.3g}"
            )

        muon_optimizer = torch.optim.Muon(
            muon_params,
            lr=muon_lr_cfg.lr_start,
            weight_decay=optimizer_cfg.weight_decay,
            momentum=muon_cfg.get("momentum", 0.95),
            nesterov=muon_cfg.get("nesterov", True),
            ns_steps=muon_cfg.get("ns_steps", 5),
            eps=muon_cfg.get("eps", 1e-7),
            adjust_lr_fn=muon_cfg.get("adjust_lr_fn", None),
        )
        adamw_optimizer = torch.optim.AdamW(
            adamw_params,
            lr=shared_lr_cfg.lr_start,
            weight_decay=optimizer_cfg.weight_decay,
            fused=True,
            **_adamw_betas_eps(optimizer_cfg, kappa),
        )

        self.optimizers: list[torch.optim.Optimizer] = [muon_optimizer, adamw_optimizer]
        self.optimizer_names: list[str] = ["muon", "adamw"]
        self.lr_cfgs: list = [muon_lr_cfg, shared_lr_cfg]


class GroupedAdamW:
    """
    One torch.optim.AdamW per (lr multiplier, weight decay) group, for muP and/or per-group
    weight decay. Each group's lr config is the shared one rescaled by its multiplier
    (_scale_lr_cfg), so the scheduler (which applies the batch-size scale) keeps the schedule shape
    and only the peak differs. kappa-scaled betas/eps are the same as for AdamW.

    infos: canonical parameter name -> mup.ParamInfo (see mup.setup_mup), None without muP: all lr
    multipliers are then 1.

    weight_decay_mode (torch AdamW shrinks a weight by lr_t * wd per step):
      coupled:        wd = weight_decay for every group
      lr_independent: wd = weight_decay_per_step / peak_lr of the group, where
                      peak_lr = lr_peak_scale * lr_max * lr_mult as the scheduler applies it; the
                      shrink per step is weight_decay_per_step * lr_t / peak_lr for every group,
                      width and lr_max (Wang & Aitchison 2024, Kosson et al. 2025).
    weight_decay_exclude: wd = 0 for these kinds of parameters: "norm" (owned by a norm module),
      "bias" (name ends with bias), "vector" (muP vector class, needs infos).
    lr_peak_scale: the scheduler's lr scale (the trainer's lr_scale).
    """

    def __init__(
        self,
        model,
        optimizer_cfg,
        shared_lr_cfg,
        kappa: float | None,
        infos: dict | None,
        lr_peak_scale: float | None = None,
    ):
        from weathergen.train.optimizer.mup import canonical_param_name, norm_types

        base_wd = float(optimizer_cfg.weight_decay)
        wd_mode = optimizer_cfg.get("weight_decay_mode", "coupled")
        if wd_mode == "lr_independent":
            wd_per_step = optimizer_cfg.get("weight_decay_per_step", None)
            assert wd_per_step is not None, "lr_independent needs weight_decay_per_step"
            assert lr_peak_scale is not None, "lr_independent needs lr_peak_scale"
        exclude = set(optimizer_cfg.get("weight_decay_exclude", None) or [])
        norm_ids = {
            id(p)
            for m in model.modules()
            if isinstance(m, norm_types())
            for p in m.parameters(recurse=False)
        }

        groups: dict[tuple[float, float], list] = {}
        for name, p in model.named_parameters():
            info = None if infos is None else infos[canonical_param_name(name)]
            lr_mult = 1.0 if info is None else info.lr_mult
            if (
                ("norm" in exclude and id(p) in norm_ids)
                or ("bias" in exclude and name.endswith("bias"))
                or ("vector" in exclude and info.cls == "vector")
            ):
                wd = 0.0
            elif wd_mode == "lr_independent":
                # same expression as the group's lr_cfg.lr_max (_scale_lr_cfg) times the
                # scheduler's scale, so that peak_lr * wd == weight_decay_per_step
                wd = float(wd_per_step) / (lr_peak_scale * (shared_lr_cfg.lr_max * lr_mult))
            else:
                wd = base_wd
            groups.setdefault((lr_mult, wd), []).append((p, info))

        # base-lr group(s) first, so that lr_schedulers[0] (terminal / "learning_rate" logging)
        # keeps reporting the base lr
        keys = sorted(groups, key=lambda k: (k[0] != 1.0, -k[0], -k[1]))

        self.optimizers: list[torch.optim.Optimizer] = []
        self.optimizer_names: list[str] = []
        self.lr_cfgs: list = []
        self.group_meta: list[dict] = []
        self.muon_effective_lr_factor: float | None = None
        for lr_mult, wd in keys:
            members = groups[(lr_mult, wd)]
            lr_cfg = (
                shared_lr_cfg
                if lr_mult == 1.0
                else _scale_lr_cfg(shared_lr_cfg, shared_lr_cfg.lr_max * lr_mult)
            )
            self.optimizers.append(
                torch.optim.AdamW(
                    [p for p, _ in members],
                    lr=lr_cfg.lr_start,
                    weight_decay=wd,
                    fused=True,
                    **_adamw_betas_eps(optimizer_cfg, kappa),
                )
            )
            self.optimizer_names.append(f"adamw_lrx{lr_mult:.4g}_wd{wd:.3g}")
            self.lr_cfgs.append(lr_cfg)
            self.group_meta.append(
                {
                    "lr_mult": lr_mult,
                    "weight_decay": wd,
                    "num_tensors": len(members),
                    "num_params": sum(p.numel() for p, _ in members),
                    "classes": dict(Counter(i.cls for _, i in members if i is not None)),
                }
            )
