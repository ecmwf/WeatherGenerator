from weathergen.datasets.utils import resolve_data_path

URL = "https://example.com/datasets/v1"


def test_resolve_data_path_existing_filename(tmp_path):
    fname = tmp_path / "data.zarr"
    fname.mkdir()
    assert resolve_data_path(fname, [], URL) == fname


def test_resolve_data_path_first_data_path_with_dataset(tmp_path):
    paths = [tmp_path / name for name in ("a", "b", "c")]
    for path in paths[1:]:
        (path / "data.zarr").mkdir(parents=True)

    assert resolve_data_path("data.zarr", paths, URL) == paths[1] / "data.zarr"


def test_resolve_data_path_data_url(tmp_path):
    assert resolve_data_path("data.zarr", [tmp_path], URL) == f"{URL}/data.zarr"
    assert resolve_data_path("data.zarr", [tmp_path], URL + "/") == f"{URL}/data.zarr"


def test_resolve_data_path_not_found(tmp_path):
    assert resolve_data_path("data.zarr", [tmp_path]) is None
    assert resolve_data_path("data.zarr", []) is None
