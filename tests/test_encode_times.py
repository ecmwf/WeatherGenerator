# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""encode_times_source encodes each run of equal times once, with the same result as one by one."""

import numpy as np
import pytest

from weathergen.datasets import tokenizer_utils
from weathergen.datasets.tokenizer_utils import _encode_times_source, encode_times_source

START = np.datetime64("2020-12-31T21:00", "ns")
TIME_WIN = (START, START + np.timedelta64(6, "h"))
HOUR = np.timedelta64(1, "h")

RNG = np.random.default_rng(0)
PER_POINT = START + np.sort(RNG.integers(0, 6 * 3600 * 10**9, 2000)) * np.timedelta64(1, "ns")
TIMES = {
    "hourly": START + np.sort(RNG.integers(0, 6, 2000)) * HOUR,
    "unsorted_runs": np.repeat(START + RNG.integers(0, 6, 100) * HOUR, RNG.integers(1, 40, 100)),
    "before_window": START - np.sort(RNG.integers(0, 6, 2000)) * HOUR,
    "seconds_unit": (START + np.sort(RNG.integers(0, 6, 2000)) * HOUR).astype("datetime64[s]"),
    "few_points_per_time": np.repeat(PER_POINT, RNG.integers(1, 4, len(PER_POINT))),
    "time_per_point": PER_POINT,
    "nat": np.array([START, START, START, "NaT", "NaT", START, START], dtype="datetime64[ns]"),
    "two_points": np.array([START, START]),
    "one_point": np.array([START]),
}


@pytest.mark.parametrize("name", TIMES)
def test_same_as_encoding_every_time(name):
    expected = _encode_times_source(TIMES[name], TIME_WIN).numpy()
    encoded = encode_times_source(TIMES[name], TIME_WIN).numpy()

    assert encoded.dtype == expected.dtype
    assert encoded.shape == expected.shape == (len(TIMES[name]), 5)
    assert encoded.tobytes() == expected.tobytes()


@pytest.mark.parametrize(("name", "num_encoded"), [("hourly", 6), ("time_per_point", 2000)])
def test_number_of_encoded_times(monkeypatch, name, num_encoded):
    calls = []

    def encode(times, time_win):
        calls.append(len(times))
        return _encode_times_source(times, time_win)

    monkeypatch.setattr(tokenizer_utils, "_encode_times_source", encode)
    encode_times_source(TIMES[name], TIME_WIN)

    assert calls == [num_encoded]
