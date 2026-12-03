import numpy as np
import pytest
import zarr

from weathergen.datasets.data_reader_base import TimeWindowHandler
from weathergen.datasets.data_reader_obs import DataReaderObs


@pytest.mark.parametrize(
    ("include", "exclude", "expected"),
    [
        (["obsvalue"], ["humidity"], ["obsvalue_temperature"]),
        (None, ["humidity"], ["obsvalue_temperature"]),
        ([], [], []),
        (["humidity"], None, ["obsvalue_humidity"]),
        (None, None, ["obsvalue_humidity", "obsvalue_temperature"]),
    ],
)
def test_observation_channel_filters(tmp_path, include, exclude, expected):
    store = zarr.open_group(tmp_path, mode="w")
    columns = ["lat", "lon", "obsvalue_humidity", "obsvalue_temperature"]
    data = store.create_array("data", data=np.zeros((1, len(columns))))
    data.attrs.update({"colnames": columns, "means": [0] * 4, "vars": [1] * 4})
    store.create_array("dates", data=np.array([0]))
    store.create_array("idx_197001010000_1", data=np.array([0, 1, 1]))
    window = TimeWindowHandler(
        np.datetime64("1970-01-01T00"),
        np.datetime64("1970-01-01T01"),
        np.timedelta64(1, "h"),
        np.timedelta64(1, "h"),
    )
    config = {
        "name": "obs",
        "geoinfo_channels": [],
        "source": include,
        "source_exclude": exclude,
        "target": include,
        "target_exclude": exclude,
    }

    reader = DataReaderObs(window, tmp_path, config, "train")

    assert reader.source_channels == expected
    assert reader.target_channels == expected
    np.testing.assert_array_equal(reader.source_idx, [columns.index(c) for c in expected])
    np.testing.assert_array_equal(reader.target_idx, reader.source_idx)
