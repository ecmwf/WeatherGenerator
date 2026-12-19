# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import warnings

import astropy_healpix as hp
import numpy as np
import torch
from omegaconf import OmegaConf

from weathergen.datasets.tokenizer_utils import theta_phi_to_standard_coords
from weathergen.datasets.utils import (
    healpix_verts_rots,
    s2tor3,
    vecs_to_rots,
)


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


class TargetCoords:
    """
    Features of the target coordinates (the input of embed_target_coords), as configured in the
    target_coords block of the stream config: healpix geometry, normalization, size and values.
    """

    def __init__(self, healpix_level: int):
        # reference point: the rotation of each cell point maps the cell point to it
        self.ref = torch.tensor([1.0, 0.0, 0.0])

        # healpix cell vertices and center with respective rotation matrices
        verts00, verts00_rots = healpix_verts_rots(healpix_level, 0.0, 0.0)
        verts10, verts10_rots = healpix_verts_rots(healpix_level, 1.0, 0.0)
        verts11, verts11_rots = healpix_verts_rots(healpix_level, 1.0, 1.0)
        verts01, verts01_rots = healpix_verts_rots(healpix_level, 0.0, 1.0)
        vertsmm, vertsmm_rots = healpix_verts_rots(healpix_level, 0.5, 0.5)
        self.cell_points_rots = {
            "south_vertex": verts00_rots.to(torch.float32),
            "east_vertex": verts10_rots.to(torch.float32),
            "north_vertex": verts11_rots.to(torch.float32),
            "west_vertex": verts01_rots.to(torch.float32),
            "center": vertsmm_rots.to(torch.float32),
        }

        # transformations to rotate and get relative cell positions to each reference point
        transforms = [
            ([verts10, verts11, verts01, vertsmm], verts00_rots),
            ([verts00, verts11, verts01, vertsmm], verts10_rots),
            ([verts00, verts10, verts01, vertsmm], verts11_rots),
            ([verts00, verts10, verts11, vertsmm], verts01_rots),
            ([verts00, verts10, verts11, verts01], vertsmm_rots),
        ]

        verts_local = []
        for _verts, rot in transforms:
            # Compute local coordinates
            verts = torch.stack(_verts)
            # shape: <4, healpix, 3>
            verts = verts.transpose(0, 1)
            # Batch multiplication by the 3x3 rotation matrices.
            # shape: <healpix, 3, 3> @ <healpix, 4, 3> -> <healpix, 4, 3>
            # Needs to transpose first to <healpix, 3, 4> then transpose back.
            t1 = torch.bmm(rot, verts.transpose(-1, -2)).transpose(-2, -1)
            t2 = self.ref - t1
            verts_local.append(t2)

        # positions of the other 4 cell points relative to each of the 5 cell points
        self.hpy_verts_local_target = torch.stack(verts_local).transpose(0, 1)
        # compute normalization factors
        self.hpy_verts_diff_mean = self.hpy_verts_local_target.mean(axis=(0, 1, 2))
        self.hpy_verts_diff_std = self.hpy_verts_local_target.std(axis=(0, 1, 2))

        # add local coords wrt to center of neighboring cells
        # (since the neighbors are used in the prediction)
        num_healpix_cells = 12 * 4**healpix_level
        with warnings.catch_warnings(action="ignore"):
            temp = hp.neighbours(
                np.arange(num_healpix_cells), 2**healpix_level, order="nested"
            ).transpose()
        # fix missing nbors with references to self
        for i, row in enumerate(temp):
            temp[i][row == -1] = i
        self.hpy_nctrs_target = (
            vertsmm[temp.flatten()]
            .reshape((num_healpix_cells, 8, 3))
            .transpose(1, 0)
            .to(torch.float32)
        )

    @staticmethod
    def get_size(stream_info) -> int:
        """Number of target coords features, based on the features specified in the stream config"""

        features_per_stream = 0
        # each flag enabled in the stream config adds its features
        target_coords_cfg = stream_info.get("target_coords", {})

        # stream id constant value
        features_per_stream += 1

        # sin and cos temporal encoding
        features_per_stream += 5

        # geoinfo channels
        features_per_stream += len(stream_info["geoinfo_channels"])

        # absolute coordinates
        abs_coords = target_coords_cfg.get("abs_coords", False)
        assert abs_coords in (False, True, "sincos_deg")
        if abs_coords in (True, "sincos_deg"):
            # hard-coded sin and cos absolute coordinate encoding
            features_per_stream += 4

        # local coords
        local_coords_cfg = target_coords_cfg.get("local_coords", {})

        # relative position wrt reference point
        ref_points = local_coords_cfg.get("relative_to_reference_point", "all")
        assert ref_points is False or ref_points == "all" or OmegaConf.is_list(ref_points), (
            "Valid values are False, 'all', or a list of reference points"
        )

        if ref_points is not False:
            if ref_points != "all":
                # position of target points wrt the specified reference points of healpix cell
                features_per_stream += 3 * len(ref_points)
            else:
                # position of target points wrt all reference points of healpix cell
                features_per_stream += 5 * 3

        cell_shape = local_coords_cfg.get("cell_shape", True)
        assert cell_shape in (False, True)
        if cell_shape is True:
            # positions of the points of healpix cell wrt each other
            features_per_stream += 5 * (4 * 3)

        rel_nbors = local_coords_cfg.get("relative_to_nbors", True)
        assert rel_nbors in (False, True)
        if rel_nbors is True:
            # position of target points wrt centers of neighboring healpix cells
            features_per_stream += 8 * 3

        return features_per_stream

    def encode(self, stream_info, masked_points_per_cell, coords, target_geoinfos, target_times):
        """Encode the target coords as configured in the stream config: stream id, time,
        geoinfo, absolute coords (if enabled) and local coords, in this order.
        """

        # target points from lat/lon to xyz on the unit sphere
        target_coords = s2tor3(*theta_phi_to_standard_coords(coords))

        if target_coords.shape[0] == 0:
            return torch.tensor([])

        # Building local coords features tensor for target points
        target_coords_cfg = stream_info.get("target_coords", {})
        tcoords_features = []

        # stream id constant value
        tcoords_features.append(
            torch.full(
                (target_coords.shape[0], 1),
                stream_info["stream_id"],
                dtype=torch.float32,
                device=target_times.device,
            )
        )

        # sin and cos temporal encoding
        tcoords_features.append(target_times)

        # geoinfo channels
        tcoords_features.append(target_geoinfos)

        # absolute coordinates
        abs_coords = target_coords_cfg.get("abs_coords", False)
        if abs_coords in (True, "sincos_deg"):
            # hard-coded sin and cos absolute coordinate encoding
            # ("sincos_deg": sin and cos of lat/lon in degrees, only kept as reference)
            lat_lon = coords if abs_coords == "sincos_deg" else torch.deg2rad(coords)
            tcoords_features.append(torch.sin(lat_lon[:, [0]]))
            tcoords_features.append(torch.cos(lat_lon[:, [0]]))
            tcoords_features.append(torch.sin(lat_lon[:, [1]]))
            tcoords_features.append(torch.cos(lat_lon[:, [1]]))

        # local coords: each flag enabled in the stream config adds its features
        tcoords_features.extend(
            self.compute_local_coords(
                target_coords_cfg.get("local_coords", {}), target_coords, masked_points_per_cell
            )
        )

        return torch.cat(tcoords_features, dim=-1).to(torch.float32)

    def compute_local_coords(self, local_coords_cfg, target_coords, points_per_cell):
        """Compute local coordinates for target coords.
        Each set enabled in local_coords_cfg adds its features.
        """

        # reference points selected in the stream config
        ref_points = local_coords_cfg.get("relative_to_reference_point", "all")
        if ref_points == "all":
            ref_points = list(self.cell_points_rots.keys())
        elif ref_points is False:
            ref_points = []
        assert all(p in self.cell_points_rots for p in ref_points), f"Invalid points: {ref_points}"

        # for each cell point: positions of the target points relative to it, then cell shape
        # (order for backward compatibility)
        local_coords = []
        for i, (point, rots) in enumerate(self.cell_points_rots.items()):
            if point in ref_points:
                # positions of the target points relative to this cell point
                local_coords.append(
                    self.ref - _rotate_points_per_cell(rots, target_coords, points_per_cell)
                )

            if local_coords_cfg.get("cell_shape", True) is True:
                # positions of the other 4 cell points relative to this cell point
                cell_shape = self.hpy_verts_local_target[:, i]
                local_coords.append(cell_shape.repeat_interleave(points_per_cell, dim=0))

        # positions of the target points relative to the centers of the 8 neighboring cells
        nbor_local_coords = []
        if local_coords_cfg.get("relative_to_nbors", True) is True:
            # Eight neighbor-center frames: one vecs_to_rots + batched matmul instead of
            # eight list-split round trips through locs_to_ctr_coords.
            n_nbors, n_cells, _ = self.hpy_nctrs_target.shape
            nbor_rots = (
                vecs_to_rots(self.hpy_nctrs_target.reshape(-1, 3))
                .to(torch.float32)
                .reshape(n_nbors, n_cells, 3, 3)
            )
            cell_index = torch.repeat_interleave(
                torch.arange(n_cells, device=target_coords.device),
                points_per_cell.to(device=target_coords.device, dtype=torch.int64),
            )
            rotated_nbors = torch.matmul(
                nbor_rots[:, cell_index],
                target_coords.unsqueeze(0).unsqueeze(-1).expand(n_nbors, -1, -1, -1),
            ).squeeze(-1)
            # one <points, 3> tensor per neighbor
            nbor_local_coords = list(self.ref - rotated_nbors)

        # normalization, neighbors with twice the spread
        if local_coords_cfg.get("normalization", True):
            mean, std = self.hpy_verts_diff_mean, self.hpy_verts_diff_std
            local_coords = [(coords - mean) / std for coords in local_coords]
            nbor_local_coords = [(coords - 2 * mean) / (2 * std) for coords in nbor_local_coords]

        # flatten xyz, e.g. cell shape <points, 4, 3> -> <points, 12>
        return [coords.flatten(1) for coords in local_coords + nbor_local_coords]
