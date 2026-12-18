"""Tests for the vectorised tokenization (source and target).

Each vectorised function is compared with a frozen copy of the loop implementation it replaced
(``_ref_*`` below) on random inputs. Outputs have to be bitwise equal.
"""

import numpy as np
import pytest
import torch

import weathergen.datasets.tokenizer_masking as tokenizer_masking
from weathergen.common.io import IOReaderData
from weathergen.datasets.stream_data import StreamData
from weathergen.datasets.tokenizer import Tokenizer
from weathergen.datasets.tokenizer_masking import TokenizerMasking
from weathergen.datasets.tokenizer_utils import (
    _token_mask_info,
    encode_times_source,
    encode_times_target,
    get_source_coords_local,
    get_source_coords_local_padded,
    get_target_coords_local,
    hpy_cell_splits,
    theta_phi_to_standard_coords,
    tokenize_apply_mask_source,
    tokenize_apply_mask_target,
    tokenize_space,
    tokenize_spacetime,
)
from weathergen.train.utils import TRAIN

####################################################################################################
# frozen reference copies of the loop implementations


def _ref_hpy_cell_splits(coords, hl):
    from astropy_healpix.healpy import ang2pix

    thetas, phis = theta_phi_to_standard_coords(coords)
    hpy_idxs = ang2pix(2**hl, thetas, phis, nest=True)
    thetas_np = thetas.numpy() if isinstance(thetas, torch.Tensor) else np.asarray(thetas)
    idxs_ord = np.lexsort((thetas_np, hpy_idxs))
    counts = np.bincount(hpy_idxs, minlength=12 * 4**hl)
    return idxs_ord, counts


def _ref_cell_to_token_mask(idxs_cells, idxs_cells_lens, mask):
    mask_tokens, mask_channels = None, None
    num_tokens = torch.tensor([len(t) for t in idxs_cells_lens]).sum().item()
    if num_tokens == 0:
        return (mask_tokens, mask_channels)
    token_level_flags = []
    for km, lens_cell in zip(mask, idxs_cells_lens, strict=True):
        num_tokens_cell = len(lens_cell)
        if num_tokens_cell == 0:
            continue
        token_level_flags.append(
            np.ones(num_tokens_cell, dtype=bool) if km else np.zeros(num_tokens_cell, dtype=bool)
        )
    if token_level_flags:
        mask_tokens = np.concatenate(token_level_flags)
    else:
        mask_tokens = np.array([], dtype=bool)
    return (mask_tokens, mask_channels)


def _ref_tokenize_apply_mask_source(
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
    def return_empty(rdata, idxs_cells_lens):
        tokens_cells = [torch.tensor([])]
        tokens_per_cell = torch.zeros(len(idxs_cells_lens), dtype=torch.int32)
        return tokens_cells, tokens_per_cell

    idxs_tokens = [i for t in idxs_cells for i in t]
    idxs_lens = [i for t in idxs_cells_lens for i in t]
    if mask_tokens is None:
        return return_empty(rdata, idxs_cells_lens)
    idxs_data = [t for t, m in zip(idxs_tokens, mask_tokens, strict=True) if m]
    if len(idxs_data) == 0:
        return return_empty(rdata, idxs_cells_lens)
    idxs_data = torch.cat(idxs_data)
    idxs_data_lens = torch.tensor([t for t, m in zip(idxs_lens, mask_tokens, strict=True) if m])

    times_enc = enc_time(rdata.datetimes, time_win)
    zeros_like = torch.zeros_like
    datetimes_enc_padded = torch.cat([zeros_like(times_enc[0]).unsqueeze(0), times_enc])
    geoinfos_padded = torch.cat([zeros_like(rdata.geoinfos[0]).unsqueeze(0), rdata.geoinfos])
    coords_padded = torch.cat([zeros_like(rdata.coords[0]).unsqueeze(0), rdata.coords])
    data_padded = torch.cat([zeros_like(rdata.data[0]).unsqueeze(0), rdata.data])
    datetimes = datetimes_enc_padded[idxs_data]
    geoinfos = geoinfos_padded[idxs_data]
    coords = coords_padded[idxs_data]
    data = data_padded[idxs_data]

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

    stream_ids = torch.full([len(datetimes), 1], stream_id, dtype=torch.float32)
    tokens = torch.cat((stream_ids, datetimes, coords_local, geoinfos, data), 1)
    tokens_cells = torch.split(tokens, idxs_data_lens.tolist())
    return tokens_cells, tokens_per_cell


def _ref_tokenize_apply_mask_target(
    stream_id,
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
    enc_time,
    **kwargs,
):
    def return_empty(rdata, idxs_cells_lens):
        do = torch.zeros([0, rdata.data.shape[-1]])
        coords = torch.zeros([0, rdata.coords.shape[-1]])
        dt = np.array([], dtype=np.datetime64)
        masked_points_per_cell = torch.zeros(len(idxs_cells_lens), dtype=torch.int32)
        return do, dt, coords, coords, masked_points_per_cell

    idxs_tokens = [i for t in idxs_cells for i in t]
    idxs_lens = [i for t in idxs_cells_lens for i in t]
    if mask_tokens is None:
        return return_empty(rdata, idxs_cells_lens)
    idxs_data = [t for t, m in zip(idxs_tokens, mask_tokens, strict=True) if m]
    if len(idxs_data) == 0:
        return return_empty(rdata, idxs_cells_lens)
    idxs_data = torch.cat(idxs_data)

    datetimes = np.atleast_1d(rdata.datetimes[idxs_data])
    datetimes_enc = enc_time(datetimes, time_win)
    geoinfos = rdata.geoinfos[idxs_data]
    coords = rdata.coords[idxs_data]
    data = rdata.data[idxs_data] if len(rdata.data) > 0 else rdata.data

    num_tokens_per_cell = [len(idxs) for idxs in idxs_cells_lens]
    mask_tokens_per_cell = torch.split(torch.from_numpy(mask_tokens), num_tokens_per_cell)
    masked_points_per_cell = torch.tensor(
        [
            torch.tensor([len(t) for t, m in zip(tt, mm, strict=False) if m]).sum()
            for tt, mm in zip(idxs_cells, mask_tokens_per_cell, strict=False)
        ]
    ).to(dtype=torch.int32)

    if torch.tensor(idxs_lens).sum() > 0:
        coords_local = get_target_coords_local(
            stream_id,
            hl,
            masked_points_per_cell,
            coords,
            geoinfos,
            datetimes_enc,
            hpy_verts_rots,
            hpy_verts_local,
            hpy_nctrs,
        )
        coords_local.requires_grad = False
    else:
        coords_local = torch.tensor([])
    return data, datetimes, coords, coords_local, masked_points_per_cell


def _ref_add_source(stream_data, step, ss_raw, ss_lens, ss_cells, is_spoof):
    stream_data.source_raw[step] = None if stream_data.stage == TRAIN else ss_raw
    stream_data.source_tokens_lens[step] = ss_lens
    stream_data.source_tokens_cells[step] = torch.stack(ss_cells)
    idx = torch.isnan(stream_data.source_tokens_cells[step])
    stream_data.source_tokens_cells[step][idx] = stream_data.mask_value
    stream_data.source_is_spoof[step] = is_spoof


####################################################################################################
# helpers

TIME_WIN = (np.datetime64("2020-01-01T00:00"), np.datetime64("2020-01-01T06:00"))


def _random_rdata(num_points, num_channels, seed, nan_rows=0, grid=False, num_times=1):
    """Random points; grid=True gives repeated latitudes (many equal thetas within a cell)"""
    rng = np.random.default_rng(seed)
    if grid:
        lats = rng.choice(np.linspace(-89.5, 89.5, 37), num_points).astype(np.float32)
        lons = rng.choice(np.linspace(-180.0, 179.0, 72), num_points).astype(np.float32)
    else:
        lats = rng.uniform(-90.0, 90.0, num_points).astype(np.float32)
        lons = rng.uniform(-180.0, 180.0, num_points).astype(np.float32)
    coords = torch.from_numpy(np.stack([lats, lons], axis=1))
    geoinfos = torch.from_numpy(rng.standard_normal((num_points, 3)).astype(np.float32))
    data = torch.from_numpy(rng.standard_normal((num_points, num_channels)).astype(np.float32))
    if nan_rows > 0 and num_channels > 0:
        rows = rng.choice(num_points, nan_rows, replace=False)
        data[rows, 0] = torch.nan
        data[rows[: nan_rows // 2], -1] = torch.inf
    t0 = TIME_WIN[0]
    if num_times > 1:
        steps = rng.integers(0, num_times, num_points) * 3600
        datetimes = t0 + steps.astype("timedelta64[s]")
    else:
        datetimes = t0 + rng.integers(0, 6 * 3600, num_points).astype("timedelta64[s]")
    return IOReaderData(coords, geoinfos, data, datetimes)


def _bits(x):
    """bit pattern of a float32 tensor (NaN safe comparison)"""
    assert x.dtype == torch.float32
    return x.contiguous().view(torch.int32)


def _assert_same(a, b):
    """exact equality of tensors / arrays / lists of them, incl. dtype, shape and NaN"""
    if isinstance(a, list | tuple):
        assert isinstance(b, list | tuple) and len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            _assert_same(x, y)
        return
    if torch.is_tensor(a):
        assert torch.is_tensor(b)
        assert a.dtype == b.dtype and a.shape == b.shape, (a.dtype, b.dtype, a.shape, b.shape)
        if a.dtype == torch.float32:
            assert torch.equal(_bits(a), _bits(b))
        else:
            assert torch.equal(a, b)
        return
    a, b = np.asarray(a), np.asarray(b)
    assert a.dtype == b.dtype and a.shape == b.shape
    assert np.array_equal(a, b)


def _cell_mask(num_cells, keep, seed, as_tensor=False):
    mask = np.random.default_rng(seed).uniform(size=num_cells) < keep
    return torch.from_numpy(mask) if as_tensor else mask


# (num_points, num_channels, hl, token_size, keep, grid)
CASES = [
    (500, 2, 2, 8, 1.0, False),
    (3000, 4, 2, 16, 0.5, False),
    (40, 3, 3, 32, 0.7, False),  # mostly empty cells
    (5000, 5, 1, 4, 0.3, True),  # many equal thetas
    (2000, 3, 3, 8, 0.0, False),  # everything masked
    (7, 1, 2, 8, 0.5, False),  # very few points
]

####################################################################################################
# tests of the helpers


@pytest.mark.parametrize("num_points,hl,grid", [(1000, 1, False), (20000, 3, True), (50, 4, True)])
def test_hpy_cell_splits_matches_lexsort(num_points, hl, grid):
    rdata = _random_rdata(num_points, 1, seed=num_points, grid=grid)
    idxs, counts = hpy_cell_splits(rdata.coords, hl)
    ref_idxs, ref_counts = _ref_hpy_cell_splits(rdata.coords, hl)
    _assert_same(idxs, ref_idxs)
    _assert_same(counts, ref_counts)


@pytest.mark.parametrize("num_points,num_channels,hl,token_size,keep,grid", CASES)
def test_cell_to_token_mask(num_points, num_channels, hl, token_size, keep, grid):
    rdata = _random_rdata(num_points, num_channels, seed=1, grid=grid)
    idxs_cells, idxs_cells_lens = tokenize_space(rdata, token_size, hl, pad_tokens=True)
    for as_tensor in (False, True):
        mask = _cell_mask(12 * 4**hl, keep, seed=2, as_tensor=as_tensor)
        out = TokenizerMasking.cell_to_token_mask(None, idxs_cells, idxs_cells_lens, mask)
        ref = _ref_cell_to_token_mask(idxs_cells, idxs_cells_lens, mask)
        _assert_same(out[0], ref[0])
        assert out[1] is None and ref[1] is None


@pytest.mark.parametrize("num_points,num_channels,hl,token_size,keep,grid", CASES[:4])
def test_coords_local_padded_matches_per_row(num_points, num_channels, hl, token_size, keep, grid):
    """padding rows once per cell gives the same bits as get_source_coords_local on all rows"""
    rdata = _random_rdata(num_points, num_channels, seed=num_points, grid=grid)
    tok = Tokenizer(hl)
    idxs_cells, idxs_cells_lens = tokenize_space(rdata, token_size, hl, pad_tokens=True)
    num_tokens = sum(len(c) for c in idxs_cells_lens)
    mask = np.random.default_rng(1).uniform(size=num_tokens) < keep
    mask[0] = True
    _, _, _, points_per_cell, idxs_data = _token_mask_info(idxs_cells, idxs_cells_lens, mask)
    counts = torch.from_numpy(points_per_cell.astype(np.int32))
    coords_padded = torch.cat([torch.zeros_like(rdata.coords[0]).unsqueeze(0), rdata.coords])
    rots = tok.hpy_verts_rots_source[-1]

    ref = get_source_coords_local(coords_padded[idxs_data], rots, counts)
    out = get_source_coords_local_padded(coords_padded, idxs_data, rots, counts)

    assert (idxs_data == 0).any(), "test needs padding rows"
    _assert_same(out, ref)


####################################################################################################
# source


@pytest.mark.parametrize("pad_tokens", [True, False])
@pytest.mark.parametrize("spacetime", [False, True])
@pytest.mark.parametrize("num_points,num_channels,hl,token_size,keep,grid", CASES)
def test_tokenize_apply_mask_source_matches_loop(
    num_points, num_channels, hl, token_size, keep, grid, pad_tokens, spacetime
):
    stream_id = 7
    rdata = _random_rdata(
        num_points, num_channels, seed=3, nan_rows=min(5, num_points), grid=grid, num_times=3
    )
    tok = Tokenizer(hl)
    tokenize = tokenize_spacetime if spacetime else tokenize_space
    idxs_cells, idxs_cells_lens = tokenize(rdata, token_size, hl, pad_tokens)
    mask = _cell_mask(12 * 4**hl, keep, seed=4)
    mask_tokens, _ = _ref_cell_to_token_mask(idxs_cells, idxs_cells_lens, mask)
    args = (stream_id, rdata, TIME_WIN, tok.hpy_verts_rots_source[-1], encode_times_source)

    tokens_cells, tokens_per_cell = tokenize_apply_mask_source(
        idxs_cells, idxs_cells_lens, mask_tokens, None, *args
    )
    ref_cells, ref_per_cell = _ref_tokenize_apply_mask_source(
        idxs_cells, idxs_cells_lens, mask_tokens, None, *args
    )

    _assert_same(tokens_per_cell, ref_per_cell)
    # padded tokens come back as one stacked tensor; it indexes like the list of tokens
    assert len(tokens_cells) == len(ref_cells)
    _assert_same([t for t in tokens_cells], list(ref_cells))
    if pad_tokens and len(ref_cells[0]) > 0:
        assert torch.is_tensor(tokens_cells)

    # as stored in StreamData (stacked, NaN -> mask value, inf kept); only possible if all tokens
    # have the same length, which is always the case for padded tokens
    if len({len(t) for t in ref_cells}) == 1:
        sd, sd_ref = (StreamData(TRAIN, 0, 1, 1, 12 * 4**hl) for _ in range(2))
        sd.add_source(0, rdata, tokens_per_cell, tokens_cells, False)
        _ref_add_source(sd_ref, 0, rdata, ref_per_cell, ref_cells, False)
        _assert_same(sd.source_tokens_cells[0], sd_ref.source_tokens_cells[0])
        _assert_same(sd.source_tokens_lens[0], sd_ref.source_tokens_lens[0])


def test_tokenize_apply_mask_source_none_mask():
    rdata = _random_rdata(100, 2, seed=5)
    tok = Tokenizer(2)
    idxs_cells, idxs_cells_lens = tokenize_space(rdata, 8, 2, True)
    args = (None, None, 1, rdata, TIME_WIN, tok.hpy_verts_rots_source[-1], encode_times_source)
    out = tokenize_apply_mask_source(idxs_cells, idxs_cells_lens, *args)
    ref = _ref_tokenize_apply_mask_source(idxs_cells, idxs_cells_lens, *args)
    _assert_same(out[0], ref[0])
    _assert_same(out[1], ref[1])


####################################################################################################
# target


def _target_args(tok, hl):
    return (
        TIME_WIN,
        tok.hpy_verts_rots_target,
        tok.hpy_verts_local_target,
        tok.hpy_nctrs_target,
        encode_times_target,
    )


@pytest.mark.parametrize("empty_data", [False, True])
@pytest.mark.parametrize("spacetime", [False, True])
@pytest.mark.parametrize("num_points,num_channels,hl,token_size,keep,grid", CASES)
def test_tokenize_apply_mask_target_matches_loop(
    num_points, num_channels, hl, token_size, keep, grid, spacetime, empty_data
):
    """targets are tokenized without padding (padded indices are not valid for targets)"""
    stream_id = 3
    rdata = _random_rdata(
        num_points, num_channels, seed=6, nan_rows=min(4, num_points), grid=grid, num_times=3
    )
    tok = Tokenizer(hl)
    tokenize = tokenize_spacetime if spacetime else tokenize_space
    idxs_cells, idxs_cells_lens = tokenize(rdata, token_size, hl, False)
    if empty_data:
        # no target values, only coordinates (the `len(rdata.data) > 0` branch)
        rdata.data = torch.zeros((0, num_channels), dtype=torch.float32)
    mask = _cell_mask(12 * 4**hl, keep, seed=7)
    mask_tokens, _ = _ref_cell_to_token_mask(idxs_cells, idxs_cells_lens, mask)
    args = (stream_id, hl, idxs_cells, idxs_cells_lens, mask_tokens, None, rdata)

    ref = _ref_tokenize_apply_mask_target(*args, *_target_args(tok, hl))
    out = tokenize_apply_mask_target(*args, *_target_args(tok, hl))
    for x, y in zip(out, ref, strict=True):
        _assert_same(x, y)
    if ref[3].numel() > 0:
        # stream id fix: first column holds the stream id in every row
        assert (ref[3][:, 0] == stream_id).all()

    # without coords_local all other outputs stay the same
    out = tokenize_apply_mask_target(*args, *_target_args(tok, hl), compute_coords_local=False)
    for i in (0, 1, 2, 4):
        _assert_same(out[i], ref[i])
    assert out[3].numel() == 0


####################################################################################################
# whole TokenizerMasking path, vectorised vs reference functions patched in


class _FakeMasker:
    stage = TRAIN


def _tokenizer_outputs(hl, rdata_src, rdata_tgt, stream_info, mask, token_size):
    tok = TokenizerMasking(hl, _FakeMasker())
    info = {**stream_info, "token_size": token_size}
    tokens_src = tok.get_tokens_windows(info, [rdata_src], True)[0]
    tokens_tgt = tok.get_tokens_windows(info, [rdata_tgt], False)[0]
    src = tok.get_source(info, rdata_src, tokens_src, TIME_WIN, mask)
    tc = tok.get_target_coords(info, rdata_tgt, tokens_tgt, TIME_WIN, mask)
    tv = tok.get_target_values(info, rdata_tgt, tokens_tgt, TIME_WIN, mask)
    sd = StreamData(TRAIN, 0, 1, 1, 12 * 4**hl)
    sd.add_source(0, rdata_src, src[1], src[0], False)
    return sd.source_tokens_cells[0], sd.source_tokens_lens[0], tc, tv


@pytest.mark.parametrize(
    "stream_info",
    [
        {"stream_id": 2, "train_source_channels": ["a"]},
        # diagnostic: no source channels, cell mask is not forced to keep a cell
        {"stream_id": 4, "diagnostic": True},
        # forcing: source only (targets still built here to cover the code path)
        {"stream_id": 5, "forcing": True, "train_source_channels": ["a"]},
    ],
)
@pytest.mark.parametrize("keep", [0.0, 0.4, 1.0])
@pytest.mark.parametrize("as_tensor", [False, True])
def test_tokenizer_masking_matches_loop(monkeypatch, stream_info, keep, as_tensor):
    hl, token_size = 2, 8
    rdata_src = _random_rdata(1500, 3, seed=8, nan_rows=6)
    rdata_tgt = _random_rdata(1300, 3, seed=9, nan_rows=6)
    mask = _cell_mask(12 * 4**hl, keep, seed=10, as_tensor=as_tensor)

    out = _tokenizer_outputs(hl, rdata_src, rdata_tgt, stream_info, mask, token_size)

    with monkeypatch.context() as m:
        m.setattr(tokenizer_masking, "tokenize_apply_mask_source", _ref_tokenize_apply_mask_source)
        m.setattr(tokenizer_masking, "tokenize_apply_mask_target", _ref_tokenize_apply_mask_target)
        m.setattr(
            TokenizerMasking,
            "cell_to_token_mask",
            lambda self, *a: _ref_cell_to_token_mask(*a),
        )
        m.setattr(StreamData, "add_source", _ref_add_source)
        ref = _tokenizer_outputs(hl, rdata_src, rdata_tgt, stream_info, mask, token_size)

    _assert_same(out[0], ref[0])
    _assert_same(out[1], ref[1])
    for x, y in zip(out[2], ref[2], strict=True):
        if x is None or y is None:
            assert x is None and y is None
        else:
            _assert_same(x, y)
    for x, y in zip(out[3], ref[3], strict=True):
        _assert_same(x, y)
