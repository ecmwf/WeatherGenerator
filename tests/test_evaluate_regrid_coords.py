"""Test the output coordinates that FastEval attaches to regridded data."""

import numpy as np

from weathergen.evaluate.io.data.dataarray_builders import Regridder


def test_regular_grid_coords_run_north_to_south() -> None:
    """Regridded values are ordered north to south, so the latitudes must be too."""
    regridder = Regridder({"target_grid": [1.5, 1.5]})

    lat, lon = regridder._get_output_coords([1.5, 1.5], (121, 240))

    np.testing.assert_allclose(lat.reshape(121, 240)[:, 0], np.arange(90.0, -90.1, -1.5))
    np.testing.assert_allclose(lon.reshape(121, 240)[0, :], np.arange(0.0, 360.0, 1.5))
