"""Shared forward model used by belief update AND planners: which ground cells
could the camera see from a pose, and with what probability (visibility v)?
It depends only on the drone-side occupancy map -- never on ground truth."""
from __future__ import annotations

import numpy as np

from nbv_wildlife.camera_geometry import camera_basis_from_yaw_pitch, vertical_fov_rad
from nbv_wildlife.config import BeliefConfig, SensorConfig


class ObservationModel:
    def __init__(self, bcfg: BeliefConfig, scfg: SensorConfig):
        self.b = bcfg
        self.tan_h = np.tan(np.deg2rad(scfg.hfov_deg) / 2.0)
        self.tan_v = np.tan(vertical_fov_rad(scfg.image_width, scfg.image_height, scfg.hfov_deg) / 2.0)

    def frustum_indices(self, centers, pose):
        right, up, fwd = camera_basis_from_yaw_pitch(pose.yaw, pose.pitch)
        d = centers - np.asarray(pose.position, float)
        z, x, y = d @ fwd, d @ right, d @ up
        dist = np.linalg.norm(d, axis=1)
        ok = (z > 0.5) & (np.abs(x) <= self.tan_h * z) & (np.abs(y) <= self.tan_v * z) & (dist <= self.b.max_range_m)
        return np.flatnonzero(ok)

    def visibility(self, occ, centers, pose):
        """Return (idx, v): cells inside the frustum and their line-of-sight
        probability v in [0,1] (0 if a mapped obstacle blocks the ray,
        exp(-kappa * unmapped_path_length) otherwise)."""
        idx = self.frustum_indices(centers, pose)
        if len(idx) == 0:
            return idx, np.zeros(0)
        blocked, unk = occ.line_of_sight(pose.position, centers[idx])
        v = np.exp(-self.b.unknown_hazard_per_m * unk)
        v[blocked] = 0.0
        return idx, v

    def p_detect(self, v):
        return np.clip(self.b.p_detect * np.asarray(v), 0.0, 1.0)
