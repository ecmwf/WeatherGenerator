import numpy as np
import pytest
import xarray as xr

from weathergen.evaluate.scores.score import VerifiedData, get_score


@pytest.mark.parametrize(("metric", "expected"), [("mse", 4), ("rmse", 2), ("mae", 2), ("bias", 2)])
def test_latitude_weighting_uses_valid_points_per_channel(metric, expected):
    pred = xr.DataArray(
        [[2.0, np.nan], [3.0, 4.0]],
        dims=("channel", "ipoint"),
        coords={"lat": ("ipoint", [0, 60])},
    )
    truth = xr.DataArray([[0.0, 0.0], [np.nan, np.nan]], dims=pred.dims)
    data = VerifiedData(pred, truth, None, None, None)

    result = get_score(data, metric, agg_dims="ipoint", parameters={"latitude_weighting": True})

    np.testing.assert_allclose(result.values, [expected, np.nan])


@pytest.mark.parametrize("supply_weights", [False, True])
def test_grouped_latitude_weighting_follows_sample_positions(supply_weights):
    # Different samples reuse point labels. Their positions and latitude weights differ.
    pred = xr.DataArray(
        [0.0, 4.0, 6.0, np.nan, 10.0],
        dims="ipoint",
        coords={
            "sample": ("ipoint", [0, 1, 0, 1, 1]),
            "ipoint": [0, 0, 1, 1, 2],
            "lat": ("ipoint", [0, 60, 60, 0, 0]),
        },
    )
    data = VerifiedData(pred, xr.zeros_like(pred), None, None, None)
    if supply_weights:
        result = get_score(
            data, "mae", "ipoint", group_by_coord="sample", latitude_weights=data.latitude_weights
        )
    else:
        result = get_score(
            data, "mae", "ipoint", group_by_coord="sample", parameters={"latitude_weighting": True}
        )

    weights = data.latitude_weights.values
    expected = [
        np.average([0, 6], weights=weights[[0, 2]]),
        np.average([4, 10], weights=weights[[1, 4]]),
    ]
    xr.testing.assert_allclose(
        result, xr.DataArray(expected, dims="sample", coords={"sample": [0, 1]})
    )


def test_grouped_latitude_weighting_preserves_shared_spatial_weights():
    pred = xr.DataArray(
        [[2.0, 4.0], [1.0, 8.0]],
        dims=("time", "ipoint"),
        coords={"sample": ("time", [0, 1]), "lat": ("ipoint", [0, 60])},
    )
    data = VerifiedData(pred, xr.zeros_like(pred), None, None, None)
    result = get_score(
        data,
        "mae",
        agg_dims=["time", "ipoint"],
        group_by_coord="sample",
        parameters={"latitude_weighting": True},
    )
    expected = np.average(pred.values, axis=1, weights=data.latitude_weights.values)
    xr.testing.assert_allclose(
        result, xr.DataArray(expected, dims="sample", coords={"sample": [0, 1]})
    )
