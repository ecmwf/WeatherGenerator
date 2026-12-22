# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""The inverse order of the target points is computed for validation and inference only."""

import types

import numpy as np
import pytest
import torch

from weathergen.common.io import IOReaderData
from weathergen.datasets.tokenizer_masking import TokenizerMasking
from weathergen.train.utils import TEST, TRAIN, VAL

HL = 1
START = np.datetime64("2021-03-01", "ns")


@pytest.mark.parametrize("stage", [TRAIN, VAL, TEST])
def test_inverse_order_of_target_points(stage):
    num_points = 200
    rng = np.random.default_rng(0)
    lats, lons = rng.uniform(-90, 90, num_points), rng.uniform(-180, 180, num_points)
    rdata = IOReaderData(
        coords=np.stack([lats, lons], axis=1).astype(np.float32),
        geoinfos=np.zeros((num_points, 0), dtype=np.float32),
        data=np.arange(num_points, dtype=np.float32)[:, None],
        datetimes=np.full(num_points, START),
    )
    coords_in = torch.tensor(rdata.coords)
    stream_info = {"token_size": 8, "stream_id": 0}
    time_win = (START, START + np.timedelta64(6, "h"))
    mask = np.ones(12 * 4**HL, dtype=bool)

    tokenizer = TokenizerMasking(HL, types.SimpleNamespace(stage=stage))
    (token_data,) = tokenizer.get_tokens_windows(stream_info, [rdata], False)
    _, coords, _, _, idxs_inv = tokenizer.get_target_coords(
        stream_info, rdata, token_data, time_win, mask
    )

    if stage == TRAIN:
        assert idxs_inv is None
    else:
        assert torch.equal(coords[idxs_inv], coords_in)
