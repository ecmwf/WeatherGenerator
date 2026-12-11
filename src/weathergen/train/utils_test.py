import pytest
from omegaconf import OmegaConf

from weathergen.train.utils import get_multiprocessing_method

URL = "https://example.com/datasets/v1"


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({"general": {}}, "fork"),
        ({"general": {"multiprocessing_method": "spawn"}}, "spawn"),
        ({"general": {"multiprocessing_method": "spawn"}, "data_url": URL}, "spawn"),
    ],
)
def test_get_multiprocessing_method(config, expected):
    assert get_multiprocessing_method(OmegaConf.create(config)) == expected


@pytest.mark.parametrize("general", [{}, {"multiprocessing_method": "fork"}])
def test_get_multiprocessing_method_fork_with_data_url_fails(general):
    config = OmegaConf.create({"general": general, "data_url": URL})
    with pytest.raises(ValueError, match="spawn"):
        get_multiprocessing_method(config)
