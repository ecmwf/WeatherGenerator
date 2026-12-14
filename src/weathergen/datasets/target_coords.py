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
    locs_to_cell_coords_ctrs,
    locs_to_ctr_coords,
    s2tor3,
)


class TargetCoords:
    """
    Features of the target coordinates (the input of embed_target_coords), as configured in the
    target_coords block of the stream config: healpix geometry, normalization, size and values.
    """

    def __init__(self, healpix_level: int):
        ref = torch.tensor([1.0, 0.0, 0.0])

        verts00, verts00_rots = healpix_verts_rots(healpix_level, 0.0, 0.0)
        verts10, verts10_rots = healpix_verts_rots(healpix_level, 1.0, 0.0)
        verts11, verts11_rots = healpix_verts_rots(healpix_level, 1.0, 1.0)
        verts01, verts01_rots = healpix_verts_rots(healpix_level, 0.0, 1.0)
        vertsmm, vertsmm_rots = healpix_verts_rots(healpix_level, 0.5, 0.5)
        self.hpy_verts_rots_target = [
            verts00_rots.to(torch.float32),
            verts10_rots.to(torch.float32),
            verts11_rots.to(torch.float32),
            verts01_rots.to(torch.float32),
            vertsmm_rots.to(torch.float32),
        ]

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
            t2 = ref - t1
            verts_local.append(t2)

        self.hpy_verts_local_target = torch.stack(verts_local).transpose(0, 1)
        # compute normalization factors
        self.hpy_verts_diff_mean = self.hpy_verts_local_target.mean(axis=(0, 1, 2))
        self.hpy_verts_diff_std = self.hpy_verts_local_target.std(axis=(0, 1, 2))

        self.hpy_verts_local_target = self.hpy_verts_local_target.flatten(2, 3)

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
    def get_size(stream_info, geoinfo_size: int) -> int:
        """Number of target coords features, based on the features specified in the stream config"""

        features_per_stream = 0
        # each flag enabled in the stream config adds its features
        target_coords_cfg = stream_info.get("target_coords", {})

        # stream id constant value
        features_per_stream += 1

        # sin and cos temporal encoding
        features_per_stream += 5

        # geoinfo channels
        features_per_stream += geoinfo_size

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

        target_coords = s2tor3(*theta_phi_to_standard_coords(coords))
        tcs = torch.split(target_coords, masked_points_per_cell.tolist())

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
            self.compute_local_coords(target_coords_cfg.get("local_coords", {}), tcs)
        )

        return torch.cat(tcoords_features, dim=-1).to(torch.float32)

    def compute_local_coords(self, local_coords_cfg, tcs):
        """Compute local coordinates for target coords.
        Each set enabled in local_coords_cfg adds its features.
        """

        local_coords = []
        verts00_rots, verts10_rots, verts11_rots, verts01_rots, vertsmm_rots = (
            self.hpy_verts_rots_target
        )
        ref = torch.tensor([1.0, 0.0, 0.0])

        # points of healpix cell
        cell_points_rots = {
            "south_vertex": verts00_rots,
            "east_vertex": verts10_rots,
            "north_vertex": verts11_rots,
            "west_vertex": verts01_rots,
            "center": vertsmm_rots,
        }

        ref_points = local_coords_cfg.get("relative_to_reference_point", "all")
        if ref_points == "all":
            ref_points = list(cell_points_rots.keys())
        elif ref_points is False:
            ref_points = []
        assert all(p in cell_points_rots for p in ref_points), f"Invalid points: {ref_points}"

        vls = None
        if local_coords_cfg.get("cell_shape", True) is True:
            # positions of the points of healpix cell wrt each other
            tcs_lens = torch.tensor([tt.shape[0] for tt in tcs], dtype=torch.int32)
            tcs_lens_mask = tcs_lens > 0
            tcs_lens = tcs_lens[tcs_lens_mask]

            vls = torch.cat(
                [
                    vl.repeat([tt, 1, 1])
                    for tt, vl in zip(
                        tcs_lens, self.hpy_verts_local_target[tcs_lens_mask], strict=False
                    )
                ],
                0,
            )
            # Normalization
            if local_coords_cfg.get("normalization", True):
                vls = (
                    vls.reshape(*vls.shape[:2], 4, 3) - self.hpy_verts_diff_mean
                ) / self.hpy_verts_diff_std
                vls = vls.flatten(2, 3)

        # per cell point: position, then cell shape (order for backward compatibility)
        for i, (point, rots) in enumerate(cell_points_rots.items()):
            if point in ref_points:
                lcoord = ref - locs_to_cell_coords_ctrs(rots, tcs)

                # Normalization
                if local_coords_cfg.get("normalization", True):
                    lcoord = (lcoord - self.hpy_verts_diff_mean) / self.hpy_verts_diff_std

                local_coords.append(lcoord)

            if vls is not None:
                local_coords.append(vls[:, i])

        if local_coords_cfg.get("relative_to_nbors", True) is True:
            # position of target points wrt centers of neighboring healpix cells
            tcs_ctrs = torch.cat(
                [ref - torch.cat(locs_to_ctr_coords(c, tcs)) for c in self.hpy_nctrs_target], -1
            )

            # Normalization
            if local_coords_cfg.get("normalization", True):
                tcs_ctrs = (
                    tcs_ctrs.reshape(tcs_ctrs.shape[0], 8, 3) - (2 * self.hpy_verts_diff_mean)
                ) / (2 * self.hpy_verts_diff_std)
                tcs_ctrs = tcs_ctrs.flatten(1, 2)

            local_coords.append(tcs_ctrs)

        return local_coords
