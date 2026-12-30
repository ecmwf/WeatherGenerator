# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import dataclasses

import torch
import torch.export
import torch.utils._pytree as pytree

from weathergen.datasets.batch import BatchSamples
from weathergen.model.engines import LatentState

type StreamName = str


@dataclasses.dataclass(eq=False)
class ModelOutput:
    """
    Representation of model output

    A dataclass registered as a pytree node so that torch can find the tensors it holds. DDP
    with find_unused_parameters=True needs this: it searches the forward output for tensors to
    tell which parameters were used, and it routes them through its backward hook via pytree.
    Construct with ModelOutput.empty(); pytree rebuilds instances by passing all fields.
    """

    forecast_steps: list[int]
    forecast_offset: int
    batch_samples: BatchSamples
    physical: list[dict[StreamName, torch.Tensor]]
    latent: list[dict[str, torch.Tensor | LatentState]]
    latent_deep: list[dict[str, list[torch.Tensor]]] | None = None
    # decoded ODE steps of the diffusion forecast engine, for inference analytics only
    diffusion_steps_output: "ModelOutput | None" = None

    @classmethod
    def empty(
        cls,
        forecast_steps: list[int],
        forecast_offset: int,
        source_samples: BatchSamples,
    ) -> "ModelOutput":
        # the first chunk keeps its leading forecast_offset steps as empty slots, so that
        # concatenating the chunks of a rollout stays indexed by global forecast step
        base = 0 if forecast_steps[0] == forecast_offset else forecast_steps[0]
        steps = list(range(base, forecast_steps[-1] + 1))
        return cls(
            forecast_steps=steps,
            forecast_offset=forecast_offset,
            batch_samples=source_samples,
            physical=[{} for _ in steps],
            latent=[{} for _ in steps],
        )

    def chunk_idx(self, fstep: int) -> int:
        """Index of forecast step fstep into chunk-local data, e.g. predictions."""
        return fstep - self.forecast_steps[0]

    def fstep_idx(self, fstep: int) -> int:
        """Index of forecast step fstep into batch-global data, e.g. target coordinates."""
        return fstep

    def add_physical_prediction(
        self, fstep: int, stream_name: StreamName, pred: torch.Tensor
    ) -> None:
        self.physical[fstep][stream_name] = pred

    def add_latent_prediction(self, fstep: int, latent_name: str, pred: torch.Tensor) -> None:
        self.latent[fstep][latent_name] = pred

    def add_deep_latent_prediction(
        self, fstep: int, name: str, level_preds: list[torch.Tensor]
    ) -> None:
        if self.latent_deep is None:
            self.latent_deep = [{} for _ in range(len(self.physical))]
        self.latent_deep[fstep][name] = level_preds

    def get_physical_prediction(
        self, fstep: int, stream_name: StreamName | None = None, sample_idx: int | None = None
    ):
        pred = self.physical[fstep]
        if stream_name is not None:
            pred = pred.get(stream_name, None)
            if sample_idx is not None:
                assert sample_idx < len(pred), "Invalid sample index."
                pred = pred[sample_idx]
        return pred

    def get_latent_prediction(self, fstep: int):
        return self.latent[fstep]

    def zero_anchor(self) -> torch.Tensor:
        """
        A zero that depends on all output tensors. Added to the loss, it makes the backward pass
        go through the whole model without changing any gradient, even if no output has a target.
        """
        tensors = [
            t for t in pytree.tree_leaves(self) if isinstance(t, torch.Tensor) and t.requires_grad
        ]
        return sum(0.0 * t.float().sum() for t in tensors)


torch.export.register_dataclass(ModelOutput)
