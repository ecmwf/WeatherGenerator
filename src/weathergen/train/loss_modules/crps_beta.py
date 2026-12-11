# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""
Spread scale beta of the kernel CRPS per channel and output step (`forecast.crps_beta` in the
training config).

kernel_crps with beta computes E|X-y| - beta/2 E|X-X'|: beta = 1 is the fair CRPS, beta > 1 is
not a proper score and inflates the ensemble spread by kappa(beta) = beta / sqrt(2 - beta^2)
(Gaussian members). With the spread-skill ratio SSR_test of a model trained with beta = 1,
beta = sqrt(2 / (1 + SSR_test^2)) gives SSR_test = 1 (weathergen-research crps-underdispersion
note v7). SSR differs by channel and lead time, so beta is a table like the lead balance growth:

    training_config:
      forecast:
        crps_beta:
          first_step: 1     # output step of the first entry of each list
          default: 1.0      # beta of streams without an entry (optional, default 1.0)
          scale: 1.0        # multiplies every beta, the table and default (optional, default 1.0)
          clip: [0.9, 1.1]  # range of beta after scaling (optional, default no clipping)
          beta:
            ERA5:
              z_500: [1.03, 1.03, ...]

The beta used is clip(scale * beta, *clip): the table can hold the raw calibrating values and a run
backs off from them with e.g. scale 0.98 and bounds them with clip. Only training uses it;
validation reports the proper CRPS (beta = 1). A step outside the table or a channel of a listed
stream without an entry is an error.
"""

import logging
import math

import torch

_logger = logging.getLogger(__name__)


class CrpsBetaTable:
    """Per output step kernel CRPS beta of each channel."""

    def __init__(
        self,
        beta: dict,
        first_step: int = 1,
        default: float = 1.0,
        scale: float = 1.0,
        clip: tuple[float, float] | None = None,
    ):
        assert isinstance(first_step, int) and first_step >= 0, (
            f"crps_beta.first_step must be a non-negative integer, got {first_step}."
        )
        assert math.isfinite(scale) and scale > 0.0, (
            f"crps_beta.scale must be finite and positive, got {scale}."
        )
        if clip is not None:
            clip = (float(clip[0]), float(clip[1]))
            assert 0.0 < clip[0] <= clip[1] < math.sqrt(2.0), (
                f"crps_beta.clip must be [lo, hi] with 0 < lo <= hi < sqrt 2, got {clip}."
            )
        self.scale = float(scale)
        self.clip = clip
        self.default = self._modify(float(default))
        # beta >= sqrt 2 makes the score unbounded below (infinite spread)
        assert math.isfinite(self.default) and 0.0 < self.default < math.sqrt(2.0), (
            f"crps_beta.default after scale and clip must be in (0, sqrt 2), got {self.default}."
        )
        assert len(beta) > 0, "crps_beta.beta is empty."
        self.first_step = first_step
        self.beta = {}
        for stream_name, channels in beta.items():
            assert len(channels) > 0, f"crps_beta.beta.{stream_name} is empty."
            self.beta[stream_name] = {}
            for ch, values in channels.items():
                values = [float(v) for v in values]
                assert len(values) > 0, f"crps_beta.beta.{stream_name}.{ch} is empty."
                assert all(math.isfinite(v) and v > 0.0 for v in values), (
                    f"crps_beta.beta.{stream_name}.{ch} must be finite and positive."
                )
                values = [self._modify(v) for v in values]
                assert all(v < math.sqrt(2.0) for v in values), (
                    f"crps_beta.beta.{stream_name}.{ch} after scale and clip must be < sqrt 2."
                )
                self.beta[stream_name][ch] = values
        # per (stream, channels, device): tensor [num_steps, num_channels]
        self._cache = {}

    def _modify(self, v: float) -> float:
        """clip(scale * v)"""
        v = v * self.scale
        return min(max(v, self.clip[0]), self.clip[1]) if self.clip is not None else v

    def values(self, stream_name: str, channels: list[str], step: int, device) -> torch.Tensor:
        """beta of the given channels (in this order) at the output step, shape [num_channels]."""
        if stream_name not in self.beta:
            return torch.full((len(channels),), self.default, device=device)
        key = (stream_name, tuple(channels), str(device))
        if key not in self._cache:
            self._cache[key] = self._table(stream_name, channels).to(device)
        table = self._cache[key]
        idx = step - self.first_step
        assert 0 <= idx < table.shape[0], (
            f"crps_beta has no entry for output step {step} of stream {stream_name} "
            f"(steps {self.first_step} to {self.first_step + table.shape[0] - 1})."
        )
        return table[idx]

    def _table(self, stream_name: str, channels: list[str]) -> torch.Tensor:
        table = self.beta[stream_name]
        missing = [ch for ch in channels if ch not in table]
        assert len(missing) == 0, f"crps_beta.beta.{stream_name} has no entry for {missing}."
        num_steps = {len(table[ch]) for ch in channels}
        assert len(num_steps) == 1, (
            f"crps_beta.beta.{stream_name}: all channels need the same number of steps."
        )
        unused = sorted(set(table) - set(channels))
        if len(unused) > 0:
            _logger.info(f"crps_beta.beta.{stream_name}: unused channels {unused}.")
        # [num_steps, num_channels]
        return torch.tensor([table[ch] for ch in channels], dtype=torch.float32).T


def get_crps_beta(forecast_cfg) -> CrpsBetaTable | None:
    """The kernel CRPS beta table of a forecast config, or None if it is not configured."""
    cfg = forecast_cfg.get("crps_beta", None) if forecast_cfg else None
    if cfg is None:
        return None
    assert "beta" in cfg, "crps_beta needs a beta table."
    return CrpsBetaTable(
        beta=cfg["beta"],
        first_step=cfg.get("first_step", 1),
        default=cfg.get("default", 1.0),
        scale=cfg.get("scale", 1.0),
        clip=cfg.get("clip", None),
    )
