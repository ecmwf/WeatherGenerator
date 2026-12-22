# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Reader data is only copied on its way to the tokenizer where it has to be."""

import numpy as np
import pytest
import torch

from weathergen.common.io import IOReaderData
from weathergen.datasets.data_reader_base import ReaderData
from weathergen.datasets.tokenizer_masking import readerdata_to_torch

NAMES = ("coords", "geoinfos", "data", "datetimes")


def _reader_data(num_points, dtype=np.float32, cls=ReaderData):
    rng = np.random.default_rng(num_points)
    return cls(
        coords=rng.uniform(-90, 90, (num_points, 2)).astype(dtype),
        geoinfos=rng.standard_normal((num_points, 3)).astype(dtype),
        data=rng.standard_normal((num_points, 5)).astype(dtype),
        datetimes=np.datetime64("2021-03-01", "ns") + np.arange(num_points),
    )


def _assert_equal(rdata, expected):
    for name in NAMES:
        array, array_expected = getattr(rdata, name), getattr(expected, name)
        assert array.dtype == array_expected.dtype
        np.testing.assert_array_equal(array, array_expected)


def _shares_memory(a, b):
    return [np.shares_memory(getattr(a, name), getattr(b, name)) for name in NAMES]


def test_nan_filter_keeps_arrays_without_nan():
    rdata = _reader_data(10)
    rdata.data[3, 1] = np.nan  # NaN in the data is allowed
    filtered = rdata.remove_nan_coords_and_geoinfos()

    _assert_equal(filtered, rdata)
    assert all(_shares_memory(filtered, rdata))


@pytest.mark.parametrize("name", ["coords", "geoinfos"])
def test_nan_filter_removes_points(name):
    rdata = _reader_data(10)
    getattr(rdata, name)[4, 1] = np.nan
    filtered = rdata.remove_nan_coords_and_geoinfos()

    keep = np.arange(10) != 4
    _assert_equal(filtered, ReaderData(*(getattr(rdata, n)[keep] for n in NAMES)))
    assert not any(_shares_memory(filtered, rdata))


def test_nan_filter_copies_read_only_arrays():
    rdata = _reader_data(10)
    rdata.data.flags.writeable = False
    filtered = rdata.remove_nan_coords_and_geoinfos()

    _assert_equal(filtered, rdata)
    assert filtered.data.flags.writeable


@pytest.mark.parametrize("position", [0, 1, 2])
def test_combine_single_reader_with_data(position):
    rdata = _reader_data(10, cls=IOReaderData)
    others = [_reader_data(0, cls=IOReaderData) for _ in range(3)]
    others[position] = rdata
    combined = IOReaderData.combine(others)

    _assert_equal(combined, rdata)
    assert all(_shares_memory(combined, rdata))


def test_combine_several_readers():
    others = [_reader_data(num_points, cls=IOReaderData) for num_points in (4, 0, 7)]
    combined = IOReaderData.combine(others)

    _assert_equal(
        combined,
        IOReaderData(*(np.concatenate([getattr(o, name) for o in others]) for name in NAMES)),
    )
    assert not any(_shares_memory(combined, others[0]))


def test_combine_promotes_dtype_of_empty_first_reader():
    others = [_reader_data(0, np.float64, IOReaderData), _reader_data(4, cls=IOReaderData)]

    assert IOReaderData.combine(others).data.dtype == np.float64


@pytest.mark.parametrize("layout", ["contiguous", "read_only", "reversed", "fortran"])
def test_readerdata_to_torch(layout):
    rdata = _reader_data(10, cls=IOReaderData)
    if layout == "read_only":
        rdata.data.flags.writeable = False
    elif layout == "reversed":
        rdata.data = rdata.data[::-1]
    elif layout == "fortran":
        rdata.data = np.asfortranarray(rdata.data)
    data = rdata.data
    tensor = readerdata_to_torch(rdata).data

    assert isinstance(tensor, torch.Tensor)
    np.testing.assert_array_equal(tensor.numpy(), data)
    assert np.shares_memory(tensor.numpy(), data) == (layout == "contiguous")
