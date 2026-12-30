"""Tests for TargetCoords, the features of the target coordinates.

Without normalization the features are compared against the frozen implementation that was used
before TargetCoords. There is no such reference with normalization, so this is tested by its
properties.
"""

import numpy as np
import pytest
import torch
from astropy_healpix.healpy import ang2pix
from omegaconf import OmegaConf

from weathergen.datasets.target_coords import TargetCoords, _rotate_points_per_cell
from weathergen.datasets.tokenizer_utils import theta_phi_to_standard_coords
from weathergen.datasets.utils import healpix_verts_rots, s2tor3, vecs_to_rots

HEALPIX_LEVEL = 2
NUM_CELLS = 12 * 4**HEALPIX_LEVEL
# position of the cell points within the healpix cell
CELL_POINTS = {
    "south_vertex": (0.0, 0.0),
    "east_vertex": (1.0, 0.0),
    "north_vertex": (1.0, 1.0),
    "west_vertex": (0.0, 1.0),
    "center": (0.5, 0.5),
}


def _locs_to_cell_coords_ctrs(healpix_centers_rots: torch.Tensor, locs: list[torch.Tensor]):
    """Frozen pre-rewrite helper. Removed from dataset utils; only used here."""
    all_points = torch.cat(locs, dim=0)
    lengths = torch.tensor([len(s) for s in locs], device=all_points.device)
    batch_indices = torch.repeat_interleave(
        torch.arange(len(locs), device=all_points.device), lengths
    )
    rotations_selected = healpix_centers_rots[batch_indices]
    return torch.bmm(rotations_selected, all_points.unsqueeze(-1)).squeeze(-1)


def _locs_to_ctr_coords(ctrs_r3, locs: list[torch.Tensor]) -> list:
    """Frozen pre-rewrite helper. Removed from dataset utils; only used here."""
    ctrs_rots = vecs_to_rots(ctrs_r3).to(torch.float32)
    all_points = torch.cat(locs, dim=0)
    lengths = torch.tensor([len(s) for s in locs], device=all_points.device)
    batch_indices = torch.repeat_interleave(
        torch.arange(len(locs), device=all_points.device), lengths
    )
    rotated_points = torch.bmm(ctrs_rots[batch_indices], all_points.unsqueeze(-1)).squeeze(-1)
    return list(torch.split(rotated_points, lengths.tolist()))


def _get_target_coords_local_original(
    stream_id,
    hlc,
    masked_points_per_cell,
    coords,
    target_geoinfos,
    target_times,
    verts_rots,
    verts_local,
    nctrs,
):
    """Pre-rewrite get_target_coords_local: split per cell, then locs_to_* helpers."""
    del hlc
    target_coords = s2tor3(*theta_phi_to_standard_coords(coords))
    tcs = torch.split(target_coords, masked_points_per_cell.tolist())

    if target_coords.shape[0] == 0:
        return torch.tensor([])

    verts00_rots, verts10_rots, verts11_rots, verts01_rots, vertsmm_rots = verts_rots

    a = torch.zeros(
        [
            *target_coords.shape[:-1],
            1 + target_geoinfos.shape[1] + target_times.shape[1] + 5 * (3 * 5) + 3 * 8,
        ]
    )
    a[0] = stream_id
    geoinfo_offset = 1
    a[..., geoinfo_offset : geoinfo_offset + target_times.shape[1]] = target_times
    geoinfo_offset += target_times.shape[1]
    a[..., geoinfo_offset : geoinfo_offset + target_geoinfos.shape[1]] = target_geoinfos
    geoinfo_offset += target_geoinfos.shape[1]

    ref = torch.tensor([1.0, 0.0, 0.0])

    tcs_lens = torch.tensor([tt.shape[0] for tt in tcs], dtype=torch.int32)
    tcs_lens_mask = tcs_lens > 0
    tcs_lens = tcs_lens[tcs_lens_mask]

    vls = torch.cat(
        [
            vl.repeat([tt, 1, 1])
            for tt, vl in zip(tcs_lens, verts_local[tcs_lens_mask], strict=False)
        ],
        0,
    )
    vls = vls.transpose(0, 1)

    zi = 0
    a[..., (geoinfo_offset + zi) : (geoinfo_offset + zi + 3)] = ref - _locs_to_cell_coords_ctrs(
        verts00_rots, tcs
    )

    zi = 3
    a[..., (geoinfo_offset + zi) : (geoinfo_offset + zi + vls.shape[-1])] = vls[0]

    zi = 15
    a[..., (geoinfo_offset + zi) : (geoinfo_offset + zi + 3)] = ref - _locs_to_cell_coords_ctrs(
        verts10_rots, tcs
    )

    zi = 18
    a[..., (geoinfo_offset + zi) : (geoinfo_offset + zi + vls.shape[-1])] = vls[1]

    zi = 30
    a[..., (geoinfo_offset + zi) : (geoinfo_offset + zi + 3)] = ref - _locs_to_cell_coords_ctrs(
        verts11_rots, tcs
    )

    zi = 33
    a[..., (geoinfo_offset + zi) : (geoinfo_offset + zi + vls.shape[-1])] = vls[2]

    zi = 45
    a[..., (geoinfo_offset + zi) : (geoinfo_offset + zi + 3)] = ref - _locs_to_cell_coords_ctrs(
        verts01_rots, tcs
    )

    zi = 48
    a[..., (geoinfo_offset + zi) : (geoinfo_offset + zi + vls.shape[-1])] = vls[3]

    zi = 60
    a[..., (geoinfo_offset + zi) : (geoinfo_offset + zi + 3)] = ref - _locs_to_cell_coords_ctrs(
        vertsmm_rots, tcs
    )

    zi = 63
    a[..., (geoinfo_offset + zi) : (geoinfo_offset + zi + vls.shape[-1])] = vls[4]

    tcs_ctrs = torch.cat([ref - torch.cat(_locs_to_ctr_coords(c, tcs)) for c in nctrs], -1)
    zi = 75
    a[..., (geoinfo_offset + zi) : (geoinfo_offset + zi + (3 * 8))] = tcs_ctrs

    zi = 99
    a[..., (geoinfo_offset + zi) :] = target_coords[..., (geoinfo_offset + 2) :]

    a[..., 98] = np.sin(coords[:, 0])
    a[..., 97] = np.cos(coords[:, 0])
    a[..., 96] = np.sin(coords[:, 1])
    a[..., 95] = np.cos(coords[:, 1])

    return a


def _encode_original(target_coords, stream_id, points_per_cell, coords, geoinfos, times):
    """Old implementation with the healpix geometry of TargetCoords.

    Two differences to TargetCoords are intended: the old implementation writes the stream id only
    to the first point, and it overwrites columns 95-98 with sin/cos of lat/lon. The stream id is
    set for all points here, and the overwritten columns are set to NaN and not compared.
    """
    original = _get_target_coords_local_original(
        stream_id,
        HEALPIX_LEVEL,
        points_per_cell,
        coords,
        geoinfos,
        times,
        [target_coords.cell_points_rots[p] for p in CELL_POINTS],
        target_coords.hpy_verts_local_target.flatten(2, 3),
        target_coords.hpy_nctrs_target,
    )
    original[:, 0] = stream_id
    original[:, 95:99] = torch.nan
    return original


def _assert_identical(features, original):
    """Identical values in all columns that are not NaN in the old implementation"""
    assert features.shape == original.shape
    columns = ~original.isnan().any(dim=0)
    assert torch.equal(features[:, columns], original[:, columns])


def _stream_info(num_geoinfos=0, abs_coords=False, **local_coords):
    return OmegaConf.create(
        {
            "stream_id": 3,
            "geoinfo_channels": [f"geoinfo_{i}" for i in range(num_geoinfos)],
            "target_coords": {"abs_coords": abs_coords, "local_coords": local_coords},
        }
    )


def _random_points(num_points, num_geoinfos=0, seed=0):
    """Random target points ordered by healpix cell: points per cell, lat/lon, geoinfos, times"""
    rng = np.random.default_rng(seed)
    lats, lons = rng.uniform(-89.0, 89.0, num_points), rng.uniform(-180.0, 180.0, num_points)
    coords = torch.tensor(np.stack([lats, lons], axis=1), dtype=torch.float32)

    thetas, phis = theta_phi_to_standard_coords(coords)
    cells = ang2pix(2**HEALPIX_LEVEL, thetas.numpy(), phis.numpy(), nest=True)
    points_per_cell = torch.from_numpy(np.bincount(cells, minlength=NUM_CELLS).astype(np.int32))

    geoinfos = torch.tensor(rng.normal(size=(num_points, num_geoinfos)), dtype=torch.float32)
    times = torch.tensor(rng.normal(size=(num_points, 5)), dtype=torch.float32)
    return points_per_cell, coords[np.argsort(cells, kind="stable")], geoinfos, times


def _points_at_cell_points(cell_point):
    """One target point per cell, at the given cell point, without geoinfos and with zero times"""
    points, _ = healpix_verts_rots(HEALPIX_LEVEL, *CELL_POINTS[cell_point])
    lats = torch.rad2deg(torch.asin(points[:, 2]))
    lons = torch.rad2deg(torch.atan2(points[:, 1], points[:, 0])) - 180.0
    return (
        torch.ones(NUM_CELLS, dtype=torch.int32),
        torch.stack([lats, lons], dim=1).to(torch.float32),
        torch.zeros((NUM_CELLS, 0)),
        torch.zeros((NUM_CELLS, 5)),
    )


@pytest.fixture(scope="module")
def target_coords():
    return TargetCoords(HEALPIX_LEVEL)


def test_rotate_points_per_cell():
    """4 cells / 5 points: empty, two in cell 1, empty, three in cell 3."""
    r1 = torch.eye(3)
    r3 = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    cell_rots = torch.stack([torch.eye(3), r1, torch.eye(3), r3])
    points = torch.eye(3)[[0, 1, 0, 1, 2]]
    points_per_cell = torch.tensor([0, 2, 0, 3], dtype=torch.int32)

    rotated = _rotate_points_per_cell(cell_rots, points, points_per_cell)

    expected = [r1 @ points[0], r1 @ points[1], r3 @ points[2], r3 @ points[3], r3 @ points[4]]
    assert torch.equal(rotated, torch.stack(expected))


@pytest.mark.parametrize(
    "num_points, num_geoinfos",
    [
        pytest.param(1, 0, id="one_point"),
        pytest.param(7, 2, id="sparse"),
        pytest.param(200, 0, id="dense_no_geoinfos"),
        # with 5 geoinfos the columns that are not compared are other features than without
        pytest.param(200, 5, id="dense_with_geoinfos"),
    ],
)
def test_matches_original(target_coords, num_points, num_geoinfos):
    """All local coords without normalization are identical to the old implementation"""
    points = _random_points(num_points, num_geoinfos)
    stream_info = _stream_info(num_geoinfos, normalization=False)

    features = target_coords.encode(stream_info, *points)

    assert features.shape == (num_points, TargetCoords.get_size(stream_info))
    _assert_identical(features, _encode_original(target_coords, 3, *points))


@pytest.mark.parametrize("abs_coords", [False, True])
@pytest.mark.parametrize("relative_to_nbors", [False, True])
@pytest.mark.parametrize("cell_shape", [False, True])
@pytest.mark.parametrize("ref_points", [False, "all", ["south_vertex", "center"]])
def test_config_options_match_original(
    target_coords, ref_points, cell_shape, relative_to_nbors, abs_coords
):
    """Each config option selects the respective columns of the old implementation"""
    points = _random_points(200, num_geoinfos=2)
    stream_info = _stream_info(
        num_geoinfos=2,
        abs_coords=abs_coords,
        relative_to_reference_point=ref_points,
        cell_shape=cell_shape,
        relative_to_nbors=relative_to_nbors,
        normalization=False,
    )

    features = target_coords.encode(stream_info, *points)

    # stream id, times and geoinfos
    original = _encode_original(target_coords, 3, *points)
    original, original_local = original[:, :8], original[:, 8:]
    expected = [original]
    if abs_coords:
        lats, lons = torch.deg2rad(points[1]).split(1, dim=1)
        expected += [torch.sin(lats), torch.cos(lats), torch.sin(lons), torch.cos(lons)]
    for i, cell_point in enumerate(CELL_POINTS):
        if ref_points == "all" or (ref_points and cell_point in ref_points):
            expected.append(original_local[:, 15 * i : 15 * i + 3])
        if cell_shape:
            expected.append(original_local[:, 15 * i + 3 : 15 * i + 15])
    if relative_to_nbors:
        expected.append(original_local[:, 75:])

    assert features.shape == (200, TargetCoords.get_size(stream_info))
    _assert_identical(features, torch.cat(expected, dim=1))


@pytest.mark.parametrize("cell_point", CELL_POINTS)
def test_points_at_cell_points(target_coords, cell_point):
    """The offset of a target point at a cell point is zero to this cell point, and to the other
    ones it is the offset of this cell point in the cell shape. This does not use the old
    implementation and also checks the order of the cell points in the cell shape."""
    stream_info = _stream_info(normalization=False, relative_to_nbors=False)

    features = target_coords.encode(stream_info, *_points_at_cell_points(cell_point))

    # <cells, cell points, target point and the 4 other cell points, xyz>, after stream id and time
    local_coords = features[:, 6:].reshape(NUM_CELLS, 5, 5, 3)
    for i, ref_point in enumerate(CELL_POINTS):
        offset, cell_shape = local_coords[:, i, 0], local_coords[:, i, 1:]
        others = [p for p in CELL_POINTS if p != ref_point]
        if ref_point == cell_point:
            expected = torch.zeros(NUM_CELLS, 3)
        else:
            expected = cell_shape[:, others.index(cell_point)]
        torch.testing.assert_close(offset, expected, atol=1e-6, rtol=0)


def test_normalization_cell_shape(target_coords):
    """With one point per cell the normalized cell shape has mean 0 and standard deviation 1"""
    stream_info = _stream_info(relative_to_reference_point=False, relative_to_nbors=False)

    features = target_coords.encode(stream_info, *_points_at_cell_points("center"))

    cell_shape = features[:, 6:].reshape(-1, 3)
    torch.testing.assert_close(cell_shape.mean(dim=0), torch.zeros(3), atol=1e-5, rtol=0)
    torch.testing.assert_close(cell_shape.std(dim=0), torch.ones(3), atol=1e-5, rtol=0)


def test_normalization_undone(target_coords):
    """Undoing the normalization gives the features without normalization. It is on by default,
    and the offsets to the neighbors are normalized with twice the mean and spread."""
    points = _random_points(200, num_geoinfos=2)
    normalized = target_coords.encode(_stream_info(num_geoinfos=2), *points)
    original = target_coords.encode(_stream_info(num_geoinfos=2, normalization=False), *points)

    # stream id, times and geoinfos are not normalized
    assert torch.equal(normalized[:, :8], original[:, :8])

    mean, std = target_coords.hpy_verts_diff_mean, target_coords.hpy_verts_diff_std
    local_coords = normalized[:, 8:].reshape(200, -1, 3)
    undone = torch.cat(
        [local_coords[:, :25] * std + mean, local_coords[:, 25:] * 2 * std + 2 * mean], dim=1
    )
    torch.testing.assert_close(
        undone.flatten(1).to(torch.float32), original[:, 8:], atol=1e-6, rtol=0
    )


def test_no_points(target_coords):
    features = target_coords.encode(_stream_info(), *_random_points(0))
    assert features.numel() == 0
