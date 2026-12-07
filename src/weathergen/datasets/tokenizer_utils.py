import dataclasses

import numpy as np
import pandas as pd
import torch
from astropy_healpix.healpy import ang2pix
from torch import Tensor

from weathergen.common.io import IOReaderData
from weathergen.datasets.utils import (
    r3tos2,
    s2tor3,
    vecs_to_rots,
)

# on some clusters our numpy version is pinned to be 1.x.x where the np.argsort does not
# the stable=True argument
numpy_argsort_args = {"stable": True} if int(np.__version__.split(".")[0]) >= 2 else {}


# number of features of the target time encoding (see encode_times_target)
NUM_TARGET_TIME_FEATURES = 5

# reference points of a healpix cell, in the order of the cell rotations (Tokenizer.hpy_verts_*)
CELL_REFERENCE_POINTS = ("south_vertex", "east_vertex", "north_vertex", "west_vertex", "center")
# number of neighbouring cells of a healpix cell (1-ring)
NUM_CELL_NEIGHBORS = 8
ABS_COORDS_OPTIONS = (False, True, "sincos_deg", "geoinfo")
# geoinfo channels appended for abs_coords: geoinfo (the dataset has to provide them)
ABS_COORDS_GEOINFO_CHANNELS = ("cos_latitude", "sin_latitude", "cos_longitude", "sin_longitude")


@dataclasses.dataclass(frozen=True)
class TargetCoordsConfig:
    """Which features describe a target point for the decoder queries.

    Parsed from the optional ``target_coords`` entry of a stream config; the defaults give the
    full set of local coordinates, normalized, without absolute coordinates:

        target_coords:
          abs_coords: False   # False | True | sincos_deg | geoinfo
          local_coords:
            relative_to_reference_point: all  # False | all | list of CELL_REFERENCE_POINTS
            cell_shape: True
            relative_to_nbors: True
            normalization: True

    abs_coords: True appends sin/cos of latitude and longitude in radians, sincos_deg the same of
    the values in degrees (kept to reproduce earlier runs), geoinfo reads the channels in
    ABS_COORDS_GEOINFO_CHANNELS from the dataset as geoinfos.
    relative_to_reference_point: position of the point relative to these points of its cell.
    cell_shape: positions of the reference points of the cell relative to each other.
    relative_to_nbors: position of the point relative to the centers of the neighbouring cells.
    normalization: z-score the local coordinates with statistics of the healpix grid.
    """

    abs_coords: bool | str = False
    reference_points: tuple[str, ...] = CELL_REFERENCE_POINTS
    cell_shape: bool = True
    relative_to_nbors: bool = True
    normalization: bool = True

    def __post_init__(self):
        assert self.abs_coords in ABS_COORDS_OPTIONS, (
            f"target_coords.abs_coords must be one of {ABS_COORDS_OPTIONS}, got {self.abs_coords}"
        )
        unknown = set(self.reference_points) - set(CELL_REFERENCE_POINTS)
        assert not unknown, f"Unknown reference points {unknown}, valid: {CELL_REFERENCE_POINTS}"

    @classmethod
    def from_stream_info(cls, stream_info) -> "TargetCoordsConfig":
        cfg = stream_info.get("target_coords", None) or {}
        local_cfg = cfg.get("local_coords", None) or {}
        ref_points = local_cfg.get("relative_to_reference_point", "all")
        if ref_points is False:
            ref_points = ()
        elif ref_points == "all":
            ref_points = CELL_REFERENCE_POINTS
        else:
            ref_points = tuple(ref_points)
        return cls(
            abs_coords=cfg.get("abs_coords", False),
            reference_points=ref_points,
            cell_shape=local_cfg.get("cell_shape", True),
            relative_to_nbors=local_cfg.get("relative_to_nbors", True),
            normalization=local_cfg.get("normalization", True),
        )

    def num_features(self, num_geoinfos: int) -> int:
        """Size of the target coords feature vector built by get_target_coords_local."""
        num_points = len(CELL_REFERENCE_POINTS)
        return (
            1  # stream id
            + NUM_TARGET_TIME_FEATURES
            + num_geoinfos
            + (4 if self.abs_coords in (True, "sincos_deg") else 0)
            + 3 * len(self.reference_points)
            # each reference point relative to the other ones
            + (num_points * (num_points - 1) * 3 if self.cell_shape else 0)
            + (NUM_CELL_NEIGHBORS * 3 if self.relative_to_nbors else 0)
        )


def theta_phi_to_standard_coords(coords):
    thetas = ((90.0 - coords[:, 0]) / 180.0) * np.pi
    phis = ((coords[:, 1] + 180.0) / 360.0) * 2.0 * np.pi

    return thetas, phis


def precompute_cell_ids(
    input_data: list,
    healpix_level: int,
) -> list[np.typing.NDArray | None]:
    """Precompute HEALPix cell IDs for each rdata's coordinates.

    Returns a list parallel to ``input_data``, with ``None`` for empty entries.
    """
    nside = 2**healpix_level
    cell_ids_list = []
    for rdata in input_data:
        if rdata.is_empty():
            cell_ids_list.append(None)
        else:
            coords_np = (
                rdata.coords.numpy() if isinstance(rdata.coords, torch.Tensor) else rdata.coords
            )
            thetas, phis = theta_phi_to_standard_coords(coords_np)
            cell_ids_list.append(ang2pix(nside, thetas, phis, nest=True))
    return cell_ids_list


def encode_times_source(times, time_win) -> torch.tensor:
    """Encode times in the format used for source

    Return:
        len(times) x 5
    """
    # assemble tensor as fed to the network, combining geoinfo and data
    fp32 = torch.float32
    dt = pd.to_datetime(times)
    dt_win = pd.to_datetime(time_win)
    dt_delta = dt - dt_win[0]
    year = np.atleast_1d(dt.year)
    dayofyear = np.atleast_1d(dt.dayofyear)
    minutes = np.atleast_1d(dt.hour * 60 + dt.minute)
    delta_seconds = np.atleast_1d(dt_delta.seconds)
    time_tensor = torch.cat(
        (
            torch.tensor(year, dtype=fp32).unsqueeze(1),
            torch.tensor(dayofyear, dtype=fp32).unsqueeze(1),
            torch.tensor(minutes, dtype=fp32).unsqueeze(1),
            torch.tensor(delta_seconds, dtype=fp32).unsqueeze(1),
            torch.tensor(delta_seconds, dtype=fp32).unsqueeze(1),
        ),
        1,
    )

    # normalize
    time_tensor[..., 0] /= 2100.0
    time_tensor[..., 1] = time_tensor[..., 1] / 365.0
    time_tensor[..., 2] = time_tensor[..., 2] / 1440.0
    time_tensor[..., 3] = np.sin(time_tensor[..., 3] / (12.0 * 3600.0) * 2.0 * np.pi)
    time_tensor[..., 4] = np.cos(time_tensor[..., 4] / (12.0 * 3600.0) * 2.0 * np.pi)

    return time_tensor


def encode_times_target(times, time_win) -> torch.tensor:
    """Encode times in the format used for target (relative time in window)

    Return:
        len(times) x NUM_TARGET_TIME_FEATURES
    """
    dt = pd.to_datetime(times)
    dt_win = pd.to_datetime(time_win)
    # for target only provide local time
    dt_delta = torch.tensor(np.atleast_1d((dt - dt_win[0]).seconds), dtype=torch.float32).unsqueeze(
        1
    )
    time_tensor = torch.cat(
        (
            dt_delta,
            dt_delta,
            dt_delta,
            dt_delta,
            dt_delta,
        ),
        1,
    )

    # normalize
    time_tensor[..., 0] = np.sin(time_tensor[..., 0] / (12.0 * 3600.0) * 2.0 * np.pi)
    time_tensor[..., 1] = np.cos(time_tensor[..., 1] / (12.0 * 3600.0) * 2.0 * np.pi)
    time_tensor[..., 2] = np.sin(time_tensor[..., 2] / (12.0 * 3600.0) * 2.0 * np.pi)
    time_tensor[..., 3] = np.cos(time_tensor[..., 3] / (12.0 * 3600.0) * 2.0 * np.pi)
    time_tensor[..., 4] = np.sin(time_tensor[..., 4] / (12.0 * 3600.0) * 2.0 * np.pi)

    # We add + 0.5 as for datasets with regular time steps we otherwise very often get 0 as the
    # first time and to prevent too many zeros in the input
    return time_tensor + 0.5


def hpy_cell_splits(coords: torch.tensor, hl: int):
    """Compute nest HEALPix cell ids and a packed point order for level ``hl``.

    One ``np.lexsort((theta, cell_id))`` groups points by cell and orders them
    by theta within each cell. That matches a stable sort by cell and then a
    stable sort by theta per cell, because ``lexsort`` is stable and uses the
    last key as the primary one.

    Returns
      idxs_ord : indices into thetas,phis,posr3, grouped by ascending healpix cell and
        ordered by theta within each cell
      counts : number of points in each of the 12 * 4**hl cells, so that
        np.split(idxs_ord, np.cumsum(counts)) recovers the per cell indices
    """
    thetas, phis = theta_phi_to_standard_coords(coords)
    hpy_idxs = ang2pix(2**hl, thetas, phis, nest=True)

    thetas_np = thetas.numpy() if isinstance(thetas, torch.Tensor) else np.asarray(thetas)
    idxs_ord = np.lexsort((thetas_np, hpy_idxs))
    counts = np.bincount(hpy_idxs, minlength=12 * 4**hl)

    return idxs_ord, counts


def hpy_splits(
    coords: torch.Tensor, hl: int, token_size: int, pad_tokens: bool, offset_step: int = 0
) -> tuple[list[list[torch.Tensor]], list[list[int]]]:
    """Group points into nest HEALPix cells and split each cell into tokens.

    Cells are the ``12 * 4**hl`` nest cells at level ``hl``. Points in a cell
    are ordered by increasing theta (north first). Occupied cells are cut into
    chunks of ``token_size``; empty cells stay ``[]``.

    If ``pad_tokens``, stored indices are ``index + 1 + offset_step`` (``0`` is
    the padding row the caller prepends) and every token has length
    ``token_size``. Otherwise indices are ``index + offset_step`` and the last
    token of a cell may be shorter. ``offset_step`` shifts later time steps onto
    the full stream.

    Returns:
        idxs_ord: per cell, a list of index tensors (one per token)
        idxs_ord_lens: per cell, the length of each token
    """

    # TODO: split by hierarchically traversing healpix scheme
    idxs_ord_flat, counts = hpy_cell_splits(coords, hl)

    num_cells = len(counts)
    if len(idxs_ord_flat) == 0:
        return [[] for _ in range(num_cells)], [[] for _ in range(num_cells)]

    offset = (1 if pad_tokens else 0) + offset_step

    tokens_per_cell = -(-counts // token_size)
    slots_per_cell = tokens_per_cell * token_size if pad_tokens else counts

    # Scatter the sorted indices into one flat buffer instead of concatenating and splitting
    # each cell separately: the destination of every point is its cell's slot offset plus its
    # rank within the cell.
    point_starts = np.cumsum(counts) - counts
    slot_starts = np.cumsum(slots_per_cell) - slots_per_cell
    dest = (
        np.arange(len(idxs_ord_flat))
        - np.repeat(point_starts, counts)
        + np.repeat(slot_starts, counts)
    )
    flat = np.zeros(int(slots_per_cell.sum()), dtype=np.int64)
    flat[dest] = idxs_ord_flat + offset

    # One split covers every token of every cell; the tokens of a cell are then a contiguous run
    if pad_tokens:
        tokens = torch.split(torch.from_numpy(flat), token_size)
    else:
        token_lens = np.full(int(tokens_per_cell.sum()), token_size, dtype=np.int64)
        filled = counts > 0
        token_starts_filled = (np.cumsum(tokens_per_cell) - tokens_per_cell)[filled]
        last = token_starts_filled + tokens_per_cell[filled] - 1
        token_lens[last] = counts[filled] - (tokens_per_cell[filled] - 1) * token_size
        tokens = torch.split(torch.from_numpy(flat), token_lens.tolist())

    token_starts = (np.cumsum(tokens_per_cell) - tokens_per_cell).tolist()
    idxs_ord = [
        list(tokens[start : start + num]) if num > 0 else []
        for start, num in zip(token_starts, tokens_per_cell.tolist(), strict=True)
    ]

    # extract length and flatten nested list
    idxs_ord_lens = [[len(a) for a in aa] for aa in idxs_ord]

    return idxs_ord, idxs_ord_lens


def tokenize_space(
    rdata,
    token_size,
    hl,
    pad_tokens=True,
    offset_step=0,
):
    """Process one window into tokens"""

    # idx_ord_lens is length is number of tokens per healpix cell
    idxs_ord, idxs_ord_lens = hpy_splits(rdata.coords, hl, token_size, pad_tokens, offset_step)

    return idxs_ord, idxs_ord_lens


def tokenize_spacetime(
    rdata,
    token_size,
    hl,
    pad_tokens=True,
):
    """Tokenize respecting an intrinsic time step in the data, i.e. each time step is tokenized
    separately
    """

    num_healpix_cells = 12 * 4**hl
    idxs_cells = [[] for _ in range(num_healpix_cells)]
    idxs_cells_lens = [[] for _ in range(num_healpix_cells)]

    offset_step = 0
    t_unique = np.unique(rdata.datetimes)
    for _, t in enumerate(t_unique):
        # data for current time step
        mask = t == rdata.datetimes
        rdata_cur = IOReaderData(
            rdata.coords[mask], rdata.geoinfos[mask], rdata.data[mask], rdata.datetimes[mask]
        )
        idxs_cur, idxs_cur_lens = tokenize_space(rdata_cur, token_size, hl, pad_tokens, offset_step)

        # collect data for all time steps
        idxs_cells = [t + tc for t, tc in zip(idxs_cells, idxs_cur, strict=True)]
        idxs_cells_lens = [t + tc_l for t, tc_l in zip(idxs_cells_lens, idxs_cur_lens, strict=True)]
        offset_step += mask.sum()

    return idxs_cells, idxs_cells_lens


def tokenize_apply_mask_source(
    idxs_cells,
    idxs_cells_lens,
    mask_tokens,
    mask_channels,
    stream_id,
    rdata,
    time_win,
    hpy_verts_rots,
    enc_time,
):
    """
    Apply masking to the data.

    Conceptually, the data is a matrix with the rows corresponding to data points / tokens and
    the cols the channels. Thereby mask_tokens acts on the rows, grouped according to the tokens as
    specified in idxs_cells and mask_channels acts on the columns.

    """

    def return_empty(rdata, idxs_cells_lens):
        tokens_cells = [torch.tensor([])]
        tokens_per_cell = torch.zeros(len(idxs_cells_lens), dtype=torch.int32)
        return tokens_cells, tokens_per_cell

    # convert to token level, forgetting about cells
    idxs_tokens = [i for t in idxs_cells for i in t]
    idxs_lens = [i for t in idxs_cells_lens for i in t]

    # apply spatial masking on a per token level
    if mask_tokens is None:
        return return_empty(rdata, idxs_cells_lens)

    # filter tokens using mask to obtain flat per data point index list
    idxs_data = [t for t, m in zip(idxs_tokens, mask_tokens, strict=True) if m]

    if len(idxs_data) == 0:
        return return_empty(rdata, idxs_cells_lens)

    idxs_data = torch.cat(idxs_data)
    # filter list of token lens using mask and obtain flat list for splitting
    idxs_data_lens = torch.tensor([t for t, m in zip(idxs_lens, mask_tokens, strict=True) if m])

    # pad with zero at the begining of the conceptual 2D data tensor:
    # idxs_cells -> idxs_tokens -> idxs_data has been prepared so
    # that the zero-index is used to add the padding to the tokens to ensure fixed size
    times_enc = enc_time(rdata.datetimes, time_win)
    zeros_like = torch.zeros_like
    datetimes_enc_padded = torch.cat([zeros_like(times_enc[0]).unsqueeze(0), times_enc])
    geoinfos_padded = torch.cat([zeros_like(rdata.geoinfos[0]).unsqueeze(0), rdata.geoinfos])
    coords_padded = torch.cat([zeros_like(rdata.coords[0]).unsqueeze(0), rdata.coords])
    data_padded = torch.cat([zeros_like(rdata.data[0]).unsqueeze(0), rdata.data])

    # apply mask
    datetimes = datetimes_enc_padded[idxs_data]
    geoinfos = geoinfos_padded[idxs_data]
    coords = coords_padded[idxs_data]
    data = data_padded[idxs_data]

    if mask_channels is not None:
        assert False, "to be implemented"
        # data = data_padded[ : channel_mask]

    # local coords
    num_tokens_per_cell = [len(idxs) for idxs in idxs_cells_lens]
    mask_tokens_per_cell = torch.split(torch.from_numpy(mask_tokens), num_tokens_per_cell)
    tokens_per_cell = torch.tensor([t.sum() for t in mask_tokens_per_cell])
    masked_points_per_cell = torch.tensor(
        [
            torch.tensor([len(t) for t, m in zip(tt, mm, strict=False) if m]).sum()
            for tt, mm in zip(idxs_cells, mask_tokens_per_cell, strict=False)
        ]
    ).to(dtype=torch.int32)
    coords_local = get_source_coords_local(coords, hpy_verts_rots, masked_points_per_cell)

    # create tensor that contains all data
    stream_ids = torch.full([len(datetimes), 1], stream_id, dtype=torch.float32)
    tokens = torch.cat((stream_ids, datetimes, coords_local, geoinfos, data), 1)

    # split up tensor into tokens
    # TODO: idxs_data_lens is currently only defined when mask_tokens is not None
    idxs_data_lens = idxs_data_lens.tolist()
    tokens_cells = torch.split(tokens, idxs_data_lens)

    return tokens_cells, tokens_per_cell


def tokenize_apply_mask_target(
    stream_id,
    coords_cfg: TargetCoordsConfig,
    hl,
    idxs_cells,
    idxs_cells_lens,
    mask_tokens,
    mask_channels,
    rdata,
    time_win,
    hpy_verts_rots,
    hpy_verts_local,
    hpy_nctrs,
    local_coords_stats,
    enc_time,
):
    """
    Apply masking to the data.

    Conceptually, the data is a matrix with the rows corresponding to data points / tokens and
    the cols the channels. Thereby mask_tokens acts on the rows, grouped according to the tokens as
    specified in idxs_cells and mask_channels acts on the columns.

    """

    def return_empty(rdata, idxs_cells_lens):
        do = torch.zeros([0, rdata.data.shape[-1]])
        coords = torch.zeros([0, rdata.coords.shape[-1]])
        dt = np.array([], dtype=np.datetime64)
        masked_points_per_cell = torch.zeros(len(idxs_cells_lens), dtype=torch.int32)
        # data, datetimes, coords, coords_local, masked_points_per_cell
        return do, dt, coords, coords, masked_points_per_cell

    # convert to token level, forgetting about cells
    idxs_tokens = [i for t in idxs_cells for i in t]
    idxs_lens = [i for t in idxs_cells_lens for i in t]

    # apply spatial masking on a per token level
    if mask_tokens is None:
        return return_empty(rdata, idxs_cells_lens)

    # filter tokens using mask to obtain flat per data point index list
    idxs_data = [t for t, m in zip(idxs_tokens, mask_tokens, strict=True) if m]

    if len(idxs_data) == 0:
        return return_empty(rdata, idxs_cells_lens)

    idxs_data = torch.cat(idxs_data)

    # apply mask
    datetimes = np.atleast_1d(rdata.datetimes[idxs_data])
    datetimes_enc = enc_time(datetimes, time_win)
    geoinfos = rdata.geoinfos[idxs_data]
    coords = rdata.coords[idxs_data]
    data = rdata.data[idxs_data]

    if mask_channels is not None:
        assert False, "to be implemented"
        # data = data_padded[ : channel_mask]

    num_tokens_per_cell = [len(idxs) for idxs in idxs_cells_lens]
    mask_tokens_per_cell = torch.split(torch.from_numpy(mask_tokens), num_tokens_per_cell)
    masked_points_per_cell = torch.tensor(
        [
            torch.tensor([len(t) for t, m in zip(tt, mm, strict=False) if m]).sum()
            for tt, mm in zip(idxs_cells, mask_tokens_per_cell, strict=False)
        ]
    ).to(dtype=torch.int32)

    # compute encoding of target coordinates used in prediction network
    if torch.tensor(idxs_lens).sum() > 0:
        coords_local = get_target_coords_local(
            stream_id,
            coords_cfg,
            masked_points_per_cell,
            coords,
            geoinfos,
            datetimes_enc,
            hpy_verts_rots,
            hpy_verts_local,
            hpy_nctrs,
            local_coords_stats,
        )
        coords_local.requires_grad = False
    else:
        coords_local = torch.tensor([])

    return data, datetimes, coords, coords_local, masked_points_per_cell


def get_source_coords_local(
    coords: Tensor,
    hpy_verts_rots: Tensor,
    masked_points_per_cell,
) -> list[Tensor]:
    """Compute simple local coordinates for a set of 3D positions on the unit sphere."""

    posr3 = s2tor3(*theta_phi_to_standard_coords(coords))

    rots = torch.repeat_interleave(hpy_verts_rots, masked_points_per_cell, dim=0)
    # BMM only works for b x n x m and b x m x 1
    # adding a dummy dimension to posr3
    vec_rot = torch.bmm(rots, posr3.unsqueeze(-1)).squeeze(-1)
    vec_scaled = r3tos2(vec_rot).to(torch.float32)

    # TODO: vec_scaled are small -> should they be normalized/rescaled?

    return vec_scaled


def _rotate_points_per_cell(cell_rots, points, points_per_cell):
    """Apply each healpix cell's 3x3 rotation to the points that belong to it.

    ``points`` is already concatenated; ``points_per_cell[i]`` is the number of rows
    that belong to cell ``i`` (zero for empty cells). Equivalent to concatenating a
    per-cell list and then ``locs_to_cell_coords_ctrs``, but without building that list.
    """
    cell_index = torch.repeat_interleave(
        torch.arange(points_per_cell.shape[0], device=points.device),
        points_per_cell.to(device=points.device, dtype=torch.int64),
    )
    return torch.bmm(cell_rots[cell_index], points.unsqueeze(-1)).squeeze(-1)


def get_target_coords_local(
    stream_id,
    coords_cfg: TargetCoordsConfig,
    masked_points_per_cell,
    coords,
    target_geoinfos,
    target_times,
    verts_rots,
    verts_local,
    nctrs,
    local_coords_stats: tuple[Tensor, Tensor] | None,
):
    """Features of the target points used as decoder queries, selected by coords_cfg.

    Layout (each block only if enabled): stream id, time encoding, geoinfos, absolute coords,
    position relative to the cell's reference points, cell shape, position relative to the
    neighbouring cell centers.

    verts_local: <cells, num reference points, (num reference points - 1) * 3>
    local_coords_stats: per-axis mean and std of the cell shape coordinates, used to normalize
        the local coordinates if coords_cfg.normalization
    """

    target_coords = s2tor3(*theta_phi_to_standard_coords(coords))

    if target_coords.shape[0] == 0:
        return torch.tensor([])

    num_points = target_coords.shape[0]
    features = [
        torch.full((num_points, 1), float(stream_id), dtype=torch.float32),
        target_times,
        target_geoinfos,
    ]

    if coords_cfg.abs_coords in (True, "sincos_deg"):
        lat_lon = torch.as_tensor(coords, dtype=torch.float32)
        if coords_cfg.abs_coords is True:
            lat_lon = torch.deg2rad(lat_lon)
        lat, lon = lat_lon[:, :1], lat_lon[:, 1:2]
        features += [torch.sin(lat), torch.cos(lat), torch.sin(lon), torch.cos(lon)]

    def normalize(xyz: Tensor, scale: float = 1.0) -> Tensor:
        """z-score <points, ..., 3> coordinates, whose typical size is scale times that of the
        cell shape coordinates; returns <points, -1>"""
        xyz = xyz.reshape(xyz.shape[0], -1, 3)
        if coords_cfg.normalization:
            mean, std = local_coords_stats
            xyz = (xyz - scale * mean) / (scale * std)
        return xyz.flatten(1)

    ref = torch.tensor([1.0, 0.0, 0.0])
    counts = masked_points_per_cell

    for name in coords_cfg.reference_points:
        rots = verts_rots[CELL_REFERENCE_POINTS.index(name)]
        features.append(normalize(ref - _rotate_points_per_cell(rots, target_coords, counts)))

    if coords_cfg.cell_shape:
        features.append(normalize(torch.repeat_interleave(verts_local, counts, dim=0)))

    if coords_cfg.relative_to_nbors:
        # Eight neighbor-center frames: one vecs_to_rots + batched matmul instead of
        # eight list-split round trips through locs_to_ctr_coords.
        n_nbors, n_cells, _ = nctrs.shape
        nbor_rots = (
            vecs_to_rots(nctrs.reshape(-1, 3)).to(torch.float32).reshape(n_nbors, n_cells, 3, 3)
        )
        cell_index = torch.repeat_interleave(
            torch.arange(n_cells, device=target_coords.device),
            counts.to(device=target_coords.device, dtype=torch.int64),
        )
        rotated_nbors = torch.matmul(
            nbor_rots[:, cell_index],
            target_coords.unsqueeze(0).unsqueeze(-1).expand(n_nbors, -1, -1, -1),
        ).squeeze(-1)
        tcs_ctrs = (ref - rotated_nbors).permute(1, 0, 2).reshape(num_points, -1)
        # neighbor centers are about twice as far away as the points of the own cell
        features.append(normalize(tcs_ctrs, scale=2.0))

    return torch.cat(features, -1).to(torch.float32)
