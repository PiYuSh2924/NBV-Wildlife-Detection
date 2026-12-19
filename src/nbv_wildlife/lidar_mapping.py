from __future__ import annotations
import numpy as np
from nbv_wildlife.camera_geometry import camera_basis_from_yaw_pitch


class LidarPointMap:
    """
    Accumulated point/voxel map built only from LiDAR returns.
    It stores occupied voxels and observed ground-return cells, not hidden
    environment geometry or animal coordinates.
    """
    def __init__(self, width=30.0, depth=30.0, cell_size=1.0,
                 voxel_size=0.5, occlusion_voxel_size=0.5,
                 occlusion_radius_voxels=0):
        self.width, self.depth = float(width), float(depth)
        self.cell_size = float(cell_size)
        self.xs = np.arange(-width/2 + cell_size/2, width/2, cell_size)
        self.ys = np.arange(-depth/2 + cell_size/2, depth/2, cell_size)
        xx, yy = np.meshgrid(self.xs, self.ys)
        self.ground_centers = np.column_stack([
            xx.ravel(), yy.ravel(), np.full(xx.size, 0.08)])
        self.voxel_size = float(voxel_size)
        self.occ_voxel = float(occlusion_voxel_size)
        self.occ_voxel_size = self.occ_voxel
        self._voxels = set()
        self._ground_xy = set()
        self.total_returns = 0
        self.last_new_voxels = 0
        self._nx, self._ny, self._nz = 401, 401, 241
        self._offset = np.array([200, 200, 20], dtype=int)
        self._occupied_ids = np.empty(0, dtype=np.int64)

    def _voxel_keys(self, points, size=None):
        size = self.voxel_size if size is None else float(size)
        return np.floor(np.asarray(points) / size).astype(np.int32)

    def _encode(self, keys):
        k = np.asarray(keys, dtype=np.int64) + self._offset
        valid = ((k[:, 0] >= 0) & (k[:, 0] < self._nx) &
                 (k[:, 1] >= 0) & (k[:, 1] < self._ny) &
                 (k[:, 2] >= 0) & (k[:, 2] < self._nz))
        ids = (k[valid, 0] * self._ny + k[valid, 1]) * self._nz + k[valid, 2]
        return ids, valid

    def update(self, points):
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        if len(points) == 0:
            self.last_new_voxels = 0
            return 0
        self.total_returns += len(points)
        keys = self._voxel_keys(points)
        unique_keys = np.unique(keys, axis=0)
        before = len(self._voxels)
        self._voxels.update(map(tuple, unique_keys.tolist()))
        self.last_new_voxels = len(self._voxels) - before
        # Ground returns establish cells where the LiDAR has measured clear floor.
        ground = points[np.abs(points[:, 2]) <= 0.22]
        if len(ground):
            gxy = np.floor(ground[:, :2] / self.cell_size).astype(int)
            self._ground_xy.update(map(tuple, gxy.tolist()))
        # Store occupied voxel IDs for fast ray/voxel occlusion tests.
        occupied = np.asarray([v for v in self._voxels
                               if (v[2] * self.voxel_size) > 0.25], dtype=np.int32)
        if len(occupied):
            ids, _ = self._encode(np.floor(occupied * self.voxel_size /
                                           self.occ_voxel_size).astype(np.int32))
            self._occupied_ids = np.unique(ids)
        return self.last_new_voxels

    @property
    def number_of_voxels(self):
        return len(self._voxels)

    def _ground_coverage_mask(self):
        if not self._ground_xy:
            return np.zeros(len(self.ground_centers), dtype=bool)
        # Ground returns are snapped to the nearest grid cell; include immediate neighbours.
        coverage = np.zeros(len(self.ground_centers), dtype=bool)
        ny = len(self.ys)
        for gx, gy in self._ground_xy:
            x = gx * self.cell_size + self.cell_size/2
            y = gy * self.cell_size + self.cell_size/2
            ix = int(np.argmin(np.abs(self.xs - x)))
            iy = int(np.argmin(np.abs(self.ys - y)))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    xx, yy = ix+dx, iy+dy
                    if 0 <= xx < len(self.xs) and 0 <= yy < len(self.ys):
                        coverage[yy*len(self.xs)+xx] = True
        return coverage

    def visible_ground_cells(self, pose, hfov_rad, vfov_rad,
                             require_ground_coverage=False, chunk_size=512):
        points = self.ground_centers.astype(np.float32)
        camera = np.asarray(pose.position, dtype=np.float32)
        offsets = points - camera
        distances = np.linalg.norm(offsets, axis=1)
        valid = distances > 1e-8
        directions = np.zeros_like(offsets)
        directions[valid] = offsets[valid] / distances[valid, None]
        right, up, forward = camera_basis_from_yaw_pitch(pose.yaw, pose.pitch)
        x, y, z = directions @ right, directions @ up, directions @ forward
        fov = (valid & (z > 0) &
               (np.arctan2(np.abs(x), z) <= hfov_rad/2) &
               (np.arctan2(np.abs(y), z) <= vfov_rad/2))
        if not np.any(fov):
            return fov
        # Test camera-to-cell line segments against LiDAR-mapped occupied voxels.
        indices = np.flatnonzero(fov)
        blocked = np.zeros(len(points), dtype=bool)
        if self._occupied_ids.size:
            step = max(self.occ_voxel * 0.8, 0.25)
            for start in range(0, len(indices), chunk_size):
                idx = indices[start:start+chunk_size]
                n_steps = np.maximum(2, np.ceil(distances[idx] / step).astype(int))
                max_steps = int(np.max(n_steps))
                fractions = np.linspace(0.08, 0.92, max_steps, dtype=np.float32)
                sample = (camera[None, None, :] +
                          directions[idx, None, :] *
                          (distances[idx, None, None] * fractions[None, :, None]))
                active = fractions[None, :] < (1.0 - 0.5 / n_steps[:, None])
                keys = np.floor(sample / self.occ_voxel).astype(np.int32)
                ids, valid_ids = self._encode(keys.reshape(-1, 3))
                hit = np.isin(ids, self._occupied_ids)
                hit_full = np.zeros(keys.shape[0]*keys.shape[1], dtype=bool)
                hit_full[np.flatnonzero(valid_ids)] = hit
                hit_full = hit_full.reshape(keys.shape[:2])
                blocked[idx] = np.any(hit_full & active, axis=1)
        visible = fov & ~blocked
        if require_ground_coverage:
            visible &= self._ground_coverage_mask()
        return visible

    def coverage_fraction(self):
        return float(np.mean(self._ground_coverage_mask()))
