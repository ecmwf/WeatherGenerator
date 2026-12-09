import pathlib

import pytest

from weathergen.datasets.data_reader_base import is_remote_path, select_multiprocessing_method


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("https://example.com/data.zarr", True),
        ("s3://bucket/data.zarr", True),
        ("/data/data.zarr", False),
        (pathlib.Path("/data/data.zarr"), False),
    ],
)
def test_is_remote_path(path, expected):
    assert is_remote_path(path) == expected


URL = "https://example.com/datasets/v1"


@pytest.mark.parametrize(
    ("configured", "data_paths", "expected"),
    [
        (None, ["/data"], "fork"),
        (None, [], "fork"),
        (None, None, "fork"),
        (None, ["/data", URL], "spawn"),
        (None, [pathlib.Path("/data")], "fork"),
        ("spawn", ["/data"], "spawn"),
        ("spawn", [URL], "spawn"),
        ("fork", ["/data"], "fork"),
    ],
)
def test_select_multiprocessing_method(configured, data_paths, expected):
    assert select_multiprocessing_method(configured, data_paths) == expected


def test_select_multiprocessing_method_fork_with_url_fails():
    with pytest.raises(ValueError, match="'spawn'"):
        select_multiprocessing_method("fork", ["/data", URL])
