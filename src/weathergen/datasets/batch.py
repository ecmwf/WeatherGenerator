"""
Data structures for student-teacher multi-view training.

Provides clean separation between:
  - Model data (StreamData objects containing tensors)
  - View metadata (spatial masks, strategies, relationships)
"""

import copy
import typing
from dataclasses import dataclass

import numpy as np
import torch

from weathergen.common.config import Config
from weathergen.datasets.stream_data import StreamData


@dataclass
class SampleMetaData:
    # sample parameters (masking)
    params: Config | dict

    mask: torch.Tensor | None = None

    global_params: dict | None = None

    def add_global_params(self, params: dict) -> None:
        if self.global_params is None:
            self.global_params = {}
        self.global_params.update(params)

    def add_params(self, params: dict) -> None:
        if self.params is None:
            self.params = {}
        self.params.update(params)


class Sample:
    # keys: stream name, values: SampleMetaData
    meta_info: dict[str | SampleMetaData]

    # stream-independent meta information of sample
    sample_meta_info: dict

    # data for all streams
    # keys: stream_name, values: StreamData
    streams_data: dict[str, StreamData | None]

    def pin_memory(self):
        """
        Pin all tensors in this Sample to CPU pinned memory
        """

        # Pin StreamData objects in streams_data dict
        if hasattr(self, "streams_data") and isinstance(self.streams_data, dict):
            for _stream_name, stream_data in self.streams_data.items():
                if stream_data is not None and hasattr(stream_data, "pin_memory"):
                    stream_data.pin_memory()

        # Pin tensors in meta_info
        if hasattr(self, "meta_info") and isinstance(self.meta_info, dict):
            for _key, meta_data in self.meta_info.items():
                if isinstance(meta_data, SampleMetaData):
                    # Pin mask tensor
                    if meta_data.mask is not None and isinstance(meta_data.mask, torch.Tensor):
                        meta_data.mask = meta_data.mask.pin_memory()

        return self

    def __init__(self, stream_names: list[str]) -> None:
<<<<<<< HEAD
=======
        """
        Initialize a sample with the given stream names.
        """
>>>>>>> origin/develop
        self.meta_info = {}
        self.sample_meta_info = {}

        self.streams_data = {}
        for stream_name in stream_names:
            self.streams_data[stream_name] = None

    def to_device(
        self,
        device,
        target_steps: list[int] | None = None,
        include_source: bool = True,
        include_target_coords: bool = True,
        include_target_tokens: bool = True,
    ) -> None:
<<<<<<< HEAD
=======
        """
        Move all tensors of the sample to the specified device.
        """
>>>>>>> origin/develop
        for key in self.meta_info.keys():
            self.meta_info[key].mask = (
                self.meta_info[key].mask.to(device, non_blocking=True)
                if self.meta_info[key].mask is not None
                else None
            )

        for key, val in self.streams_data.items():
            if val is not None:
                self.streams_data[key] = val.to_device(
                    device,
                    target_steps,
                    include_source,
                    include_target_coords,
                    include_target_tokens,
                )

<<<<<<< HEAD
    def clear_target_coordinates(self, target_steps: list[int]) -> None:
        for stream_data in self.streams_data.values():
            if stream_data is not None:
                stream_data.clear_target_coordinates(target_steps)
=======
    def del_target_coordinates(self, target_steps: list[int]) -> None:
        """
        Delete target coordinates for steps
        """
        for stream_data in self.streams_data.values():
            if stream_data is not None:
                stream_data.del_target_coordinates(target_steps)
>>>>>>> origin/develop

    def is_empty(self) -> bool:
        """
        Check if sample is empty
        """
        empty = [s.empty() if s is not None else True for _, s in self.streams_data.items()]
        return np.array(empty).all()

    def is_nan(self) -> bool:
        """
        Check if sample is all NaN
        """
        is_nan = [s.nan() if s is not None else False for _, s in self.streams_data.items()]
        return np.array(is_nan).all()

    def sources_empty(self) -> bool:
        """
        Check if sources for sample are empty
        """
        empty = [s.source_empty() if s is not None else True for _, s in self.streams_data.items()]
        return np.array(empty).all()

    def sources_nan(self) -> bool:
        """
        Check if sources for sample are all NaN
        """
        is_nan = [s.source_nan() if s is not None else False for _, s in self.streams_data.items()]
        return np.array(is_nan).all()

    def targets_empty(self) -> bool:
        """
        Check if targets for sample are empty
        """
        empty = [s.target_empty() if s is not None else True for _, s in self.streams_data.items()]
        return np.array(empty).all()

    def targets_nan(self) -> bool:
        """
        Check if targets for sample are all NaN
        """
        is_nan = [s.target_nan() if s is not None else False for _, s in self.streams_data.items()]
        return np.array(is_nan).all()

    def add_stream_data(self, stream_name: str, stream_data: StreamData) -> None:
        """
        Add data for stream @stream_name to sample
        """
        assert self.streams_data.get(stream_name, -1) != -1, "stream name does not exist"
        self.streams_data[stream_name] = stream_data

    def add_meta_info(self, stream_name: str, meta_info: SampleMetaData) -> None:
        """
        Add metadata for stream @stream_name to sample
        """

        self.meta_info[stream_name] = meta_info

    def update_sample_meta_info(self, params: dict) -> None:
        """
        Update stream-independent meta information of sample (existing keys are overwritten)
        """
        self.sample_meta_info.update(params)

    def get_stream_data(self, stream_name: str) -> StreamData:
        """
        Get data for stream @stream_name from sample
        """
        assert self.streams_data.get(stream_name, -1) != -1, "stream name does not exist"
        return self.streams_data[stream_name]

    def get_num_source_steps(self) -> int:
        """
        Get number of source steps from smallest of all available streams
        """
        lens = [
            stream.get_num_source_steps()
            for _, stream in self.streams_data.items()
            if stream is not None
        ]
        return min(lens) if len(lens) > 0 else 0

    def get_num_target_steps(self) -> int:
        """
        Get number of target steps from smallest of all available streams
        """
        lens = [
            stream.get_num_target_steps()
            for _, stream in self.streams_data.items()
            if stream is not None
        ]
        return min(lens) if len(lens) > 0 else 0


class BatchSamples:
    """
    Container for source or target samples
    """

    samples: list[Sample]
    tokens_lens: torch.Tensor | None
    output_steps: int
    output_idxs: list[int]
    device: str | None
    step_offset: int
    latent: list[dict] | None

    def __init__(
        self, stream_names: list[str], num_samples: int, output_steps, output_idxs
    ) -> None:
        self.samples = [Sample(stream_names) for _ in range(num_samples)]
        self.tokens_lens = None
        self.output_steps = output_steps
        self.output_idxs = output_idxs
        self.device = None
<<<<<<< HEAD
        self.latent = []

    @property
    def batch_samples(self) -> typing.Self:
        return self
=======
        self.step_offset = 0
        self.latent = []
>>>>>>> origin/develop

    def __len__(self) -> int:
        return len(self.samples)

    def to_device(
        self,
        device,
        target_steps: list[int] | None = None,
        include_source: bool = True,
        include_target_coords: bool = True,
        include_target_tokens: bool = True,
    ):
        for sample in self.samples:
            sample.to_device(
                device,
                target_steps,
                include_source,
                include_target_coords,
                include_target_tokens,
            )

        if include_source:
            self.tokens_lens = (
                self.tokens_lens.to(device, non_blocking=True)
                if self.tokens_lens is not None
                else None
            )

        self.device = device

        return self

<<<<<<< HEAD
    def clear_target_coordinates(self, target_steps: list[int]) -> None:
        for sample in self.samples:
            sample.clear_target_coordinates(target_steps)
=======
    def del_target_coordinates(self, target_steps: list[int]) -> None:
        for sample in self.samples:
            sample.del_target_coordinates(target_steps)
>>>>>>> origin/develop

    def get_samples(self) -> list[Sample]:
        return self.samples

    def stack_sample_meta_info(self) -> dict[str, np.typing.NDArray]:
        """
        Stack the stream-independent meta information (e.g. diffusion noise level, timestamp) 
        of all samples along the sample dim.
        Returns one array of length num_samples per key; empty if there are no samples.
        """
        if len(self.samples) == 0:
            return {}

        keys = set(self.samples[0].sample_meta_info)
        assert all(set(s.sample_meta_info) == keys for s in self.samples), (
            "all samples have to provide the same sample meta info keys, got "
            f"{[sorted(s.sample_meta_info) for s in self.samples]}"
        )

        stacked = {}
        for key in sorted(keys):
            values = [s.sample_meta_info[key] for s in self.samples]
            assert all(np.ndim(v) == 0 for v in values), (
                f"sample meta info '{key}' has to be a scalar per sample, "
                f"got shapes {[np.shape(v) for v in values]}"
            )
            stacked[key] = np.array(values)
        return stacked

    def get_subset(self, subset: list | None = None):
        if subset is None:
            return self
        else:
            assert len(list(set(subset))) == len(subset), "subset contains duplicates"
            # create copy and then select subset for samples and tokens_lens
            bs = copy.deepcopy(self)
            bs.samples = [bs.samples[i] for i in subset]
            torch_idxs = torch.tensor(subset, dtype=torch.long, device=bs.tokens_lens.device)
            bs.tokens_lens = torch.index_select(bs.tokens_lens, 1, torch_idxs)
            return bs

    def get_num_source_steps(self) -> int:
        """
        Get number of input/source steps from smallest of all available streams
        """
        return self.samples[0].get_num_source_steps()

    def get_num_target_steps(self) -> int:
        """
        Get number of target steps from smallest of all available streams
        """
        return self.samples[0].get_num_target_steps()

    def get_output_idxs(self) -> int:
        """
        Get forecast indices
        """
        return self.output_idxs

    def get_output_len(self) -> int:
        """
        Get length of output
        """
        return self.output_steps

    def get_device(self) -> str | torch.device:
        """
        Get device of tensors in the batch
        """
        return self.device

    def sources_empty(self) -> bool:
        """
        Check if sources for all samples are empty
        """
        return np.array([s.sources_empty() if s is not None else True for s in self.samples]).all()

    def targets_empty(self) -> bool:
        """
        Check if targets for all samples are empty
        """
        return np.array([s.targets_empty() if s is not None else True for s in self.samples]).all()

    def sources_nan(self) -> bool:
        """
        Check if sources for all samples are all NaN
        """
        return np.array([s.sources_nan() if s is not None else False for s in self.samples]).all()

    def targets_nan(self) -> bool:
        """
        Check if targets for all samples are all NaN
        """
        return np.array([s.targets_nan() if s is not None else False for s in self.samples]).all()

    def pin_memory(self):
        """Pin all tensors in this batch to CPU pinned memory"""

        # pin all samples
        for sample in self.samples:
            sample.pin_memory()

        # pin source_tokens_lens
        if isinstance(self.tokens_lens, torch.Tensor):
            self.tokens_lens = self.tokens_lens.pin_memory()

        return self


class ModelBatch:
    """
    Container for all data and metadata for one training batch.
    """

    # source samples (for model)
    source_samples: BatchSamples

    # target samples (for TargetAuxCalculator)
    target_samples: BatchSamples

    # index of corresponding target (for source samples) or source (for target samples)
    # these are in 1-to-1 corresponding for classical training modes (e.g. MTM, forecasting) but
    # can be more complex for strategies like student-teacher training
    source2target_matching_idxs: np.typing.NDArray[np.int32]
    target2source_matching_idxs: np.typing.NDArray[np.int32]

    # indices of valid outputs
    output_idxs: list[int]

    # device of the tensors in the batch
    device: str | torch.device

    def __init__(
        self,
        stream_names: list[str],
        num_source_samples: int,
        num_target_samples: int,
        output_offset,
        output_steps,
    ) -> None:
        """ """

        # define forecast indices
        self.output_offset = output_offset
        self.output_steps = output_steps
        self.output_idxs = list(range(output_offset, output_steps))

        self.source_samples = BatchSamples(
            stream_names, num_source_samples, output_steps, self.output_idxs
        )
        self.target_samples = BatchSamples(
            stream_names, num_target_samples, output_steps, self.output_idxs
        )

        self.source2target_matching_idxs = np.full(num_source_samples, -1, dtype=np.int32)
        self.target2source_matching_idxs = [[] for _ in range(num_target_samples)]

    def set_source_target_matching(self, source_to_target: np.typing.NDArray) -> None:
        """
        Set the correspondence between source and target samples (identical for all streams)

        source_to_target: index of the corresponding target sample for each source sample
        """
        source_to_target = np.asarray(source_to_target, dtype=np.int32)
        assert len(source_to_target) == len(self.source_samples), (
            "source_to_target has to provide a target index for each source sample"
        )
        assert ((source_to_target >= 0) & (source_to_target < len(self.target_samples))).all(), (
            "invalid target sample index in source_to_target"
        )
        self.source2target_matching_idxs = source_to_target.copy()
        self.target2source_matching_idxs = [
            [sidx for sidx, t in enumerate(source_to_target) if t == tidx]
            for tidx in range(len(self.target_samples))
        ]

    def update_sample_meta_info(self, source_params: list[dict], target_params: list[dict]) -> None:
        """
        Update stream-independent meta information of all source and target samples
        """
        for sample, params in zip(self.source_samples.samples, source_params, strict=True):
            sample.update_sample_meta_info(params)
        for sample, params in zip(self.target_samples.samples, target_params, strict=True):
            sample.update_sample_meta_info(params)

    def pin_memory(self):
        """Pin all tensors in this batch to CPU pinned memory"""

        # pin source samples
        self.source_samples.pin_memory()

        # pin target samples
        self.target_samples.pin_memory()

        return self

    def set_device(self, device):
        """Set a device to be used by to_device() and related functions."""
        self.device = device
        return self

    def to_device(self, device=None):
        """
        Move batch to device
        """

        device = device if device is not None else self.device
        self.source_samples.to_device(device)
        self.target_samples.to_device(device)

        self.device = device

        return self

<<<<<<< HEAD
    def to_device_for_chunked_inference(self, device, loss_steps: list[int]):
        """Move source inputs and the targets required for the final chunk loss."""
=======
    def to_device_input_chunk(self, device=None):
        """Move source inputs and the targets for one chunk."""

        device = device if device is not None else self.device
>>>>>>> origin/develop
        self.source_samples.to_device(
            device,
            target_steps=[],
            include_target_coords=False,
            include_target_tokens=False,
        )
<<<<<<< HEAD
        self.target_samples.to_device(
            device,
            target_steps=loss_steps,
            include_source=False,
            include_target_coords=False,
        )
        self.device = device

        return self

    def to_device_for_output_chunk(self, device, target_steps: list[int]):
        """Move decoder coordinates for the active forecast chunk."""
=======

        return self

    def to_device_output_chunk(self, target_steps: list[int], device=None):
        """Move decoder coordinates for the active forecast chunk."""
        device = device if device is not None else self.device
>>>>>>> origin/develop
        self.source_samples.to_device(
            device,
            target_steps=target_steps,
            include_source=False,
            include_target_tokens=False,
        )

        return self

<<<<<<< HEAD
    def clear_output_chunk_coordinates(self, target_steps: list[int]) -> None:
        """Release decoder coordinates after output for a forecast chunk was written."""
        self.source_samples.clear_target_coordinates(target_steps)
=======
    def del_output_chunk_coordinates(self, target_steps: list[int]) -> None:
        """Release decoder coordinates after output for a forecast chunk was written."""
        self.source_samples.del_target_coordinates(target_steps)
>>>>>>> origin/develop

    def add_source_stream(
        self,
        source_sample_idx: int,
        stream_name: str,
        stream_data: StreamData,
        source_meta_info: SampleMetaData,
    ) -> None:
        """
        Add data for one stream to sample @source_sample_idx
        """

        self.source_samples.samples[source_sample_idx].add_stream_data(stream_name, stream_data)

        # add the meta_info
        self.source_samples.samples[source_sample_idx].add_meta_info(stream_name, source_meta_info)

    def add_target_stream(
        self,
        target_sample_idx: int,
        stream_name: str,
        stream_data: StreamData,
        target_meta_info: SampleMetaData,
    ) -> None:
        """
        Add data for one stream to sample @target_sample_idx
        """
        self.target_samples.samples[target_sample_idx].add_stream_data(stream_name, stream_data)

        # add the meta_info -- for target we have different
        self.target_samples.samples[target_sample_idx].add_meta_info(stream_name, target_meta_info)

    def is_empty(self):
        """
        Check if batch is empty
        """
        return self.source_samples.sources_empty() or self.target_samples.targets_empty()

    def is_nan(self):
        """
        Check if batch is all NaN
        """
        return self.source_samples.sources_nan() or self.target_samples.targets_nan()

    def sources_empty(self):
        """
        Check if batch sources are empty
        """
        return self.source_samples.sources_empty()

    def sources_nan(self):
        """
        Check if batch sources are all NaN
        """
        return self.source_samples.sources_nan()

    def targets_empty(self):
        """
        Check if batch targets are empty
        """
        return self.target_samples.targets_empty()

    def targets_nan(self):
        """
        Check if batch targets are all NaN
        """
        return self.target_samples.targets_nan()

    def len_sources(self) -> int:
        """
        Number of source samples
        """
        return len(self.source_samples)

    def len_targets(self) -> int:
        """
        Number of target samples
        """
        return len(self.target_samples)

    def get_source_sample(self, idx: int) -> Sample:
        """
        Get a source sample
        """
        return self.source_samples.samples[idx]

    def get_source_samples(self, subset: list | None = None) -> BatchSamples:
        """
        Get source samples
        """
        return self.source_samples.get_subset(subset)

    def get_target_sample(self, idx: int) -> Sample:
        """
        Get a target sample
        """
        return self.target_samples.samples[idx]

    def get_target_samples(self, subset: list | None = None) -> BatchSamples:
        """
        Get target samples
        """
        return self.target_samples.get_subset(subset)

    def get_source_idx_for_target(self, target_idx: int) -> int:
        """
        Get index of source sample for a given target sample index
        """
        return int(self.target2source_matching_idxs[target_idx])

    def get_target_idx_for_source(self, source_idx: int) -> int:
        """
        Get index of target sample for a given source sample index
        """
        return int(self.source2target_matching_idxs[source_idx])

    def get_output_idxs(self) -> int:
        """
        Get valid output steps
        """
        return self.output_idxs

    def get_output_len(self) -> int:
        """
        Get length of output
        """
        return self.output_steps

    def get_device(self) -> str | torch.device:
        """
        Get device of tensors in the batch
        """
        return self.device

    def get_num_source_steps(self) -> int:
        """
        Get number of input/source steps from smallest of all available streams
        """
        return self.source_samples.get_num_source_steps()

    def get_num_target_steps(self) -> int:
        """
        Get number of target steps from smallest of all available streams
        """
        return self.target_samples.get_num_target_steps()
