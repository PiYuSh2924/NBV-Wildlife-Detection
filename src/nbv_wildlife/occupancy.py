"""Drone-side 3D occupancy map built ONLY from LiDAR scans (free space by ray
marching, occupied voxels at returns). It never sees the ground-truth scene."""
from __future__ import annotations

import numpy as np
from numba import njit

UNKNOWN, FREE, OCC = 0, 1, 2
GROUND_Z = 0.3  # returns below this height are terrain, not obstacles


# The three loops below run millions of voxel look-ups per decision, so they are compiled.
# They must stay bit-identical to the plain definition; tests/test_published_results.py
# replays a published run to check that.

@njit(cache=True)
def _carve_free(grid, origin, voxel, o, dirs, stop, step):
    """Mark every unknown voxel along each ray, up to `stop` metres, as free."""
    nx, ny, nz = grid.shape
    for r in range(len(dirs)):
        k = 1
        while k * step < stop[r]:
            t = k * step
            i = int(np.floor((o[0] + dirs[r, 0] * t - origin[0]) / voxel))
            j = int(np.floor((o[1] + dirs[r, 1] * t - origin[1]) / voxel))
            h = int(np.floor((o[2] + dirs[r, 2] * t - origin[2]) / voxel))
            if 0 <= i < nx and 0 <= j < ny and 0 <= h < nz and grid[i, j, h] == UNKNOWN:
                grid[i, j, h] = FREE
            k += 1


@njit(cache=True)
def _trace(grid, origin, voxel, o, targets, step, start_clear, end_clear):
    nx, ny, nz = grid.shape
    n = len(targets)
    blocked, unknown = np.zeros(n, np.bool_), np.zeros(n)
    for c in range(n):
        dx, dy, dz = targets[c, 0] - o[0], targets[c, 1] - o[1], targets[c, 2] - o[2]
        length = np.sqrt(dx * dx + dy * dy + dz * dz)
        m = max(length, 1e-9)
        dx, dy, dz = dx / m, dy / m, dz / m
        k, count = 0, 0
        while True:
            t = start_clear + k * step
            if not t < length - end_clear:
                break
            i = int(np.floor((o[0] + dx * t - origin[0]) / voxel))
            j = int(np.floor((o[1] + dy * t - origin[1]) / voxel))
            h = int(np.floor((o[2] + dz * t - origin[2]) / voxel))
            state = grid[i, j, h] if (0 <= i < nx and 0 <= j < ny and 0 <= h < nz) else OCC
            if state == OCC:
                blocked[c] = True
            elif state == UNKNOWN:
                count += 1
            k += 1
        unknown[c] = count * step
    return blocked, unknown


@njit(cache=True)
def _clearance(grid, origin, voxel, samples, offsets, dist, hard):
    """(hard clearance violated, samples with an obstacle nearby, samples in unknown space)"""
    nx, ny, nz = grid.shape
    near, unknown = 0, 0
    for s in range(len(samples)):
        found = False
        for q in range(len(offsets)):
            i = int(np.floor((samples[s, 0] + offsets[q, 0] - origin[0]) / voxel))
            j = int(np.floor((samples[s, 1] + offsets[q, 1] - origin[1]) / voxel))
            h = int(np.floor((samples[s, 2] + offsets[q, 2] - origin[2]) / voxel))
            state = grid[i, j, h] if (0 <= i < nx and 0 <= j < ny and 0 <= h < nz) else OCC
            if state == OCC:
                if dist[q] <= hard:
                    return True, 0, 0      # an infeasible path's other numbers are never used
                found = True
                break                      # offsets are sorted by distance
            if dist[q] == 0.0 and state == UNKNOWN:
                unknown += 1
        near += found
    return False, near, unknown


class OccupancyMap:
    def __init__(self, width, depth, z_max=30.0, voxel=0.5, margin=4.0):
        self.v = float(voxel)
        self.origin = np.array([-width / 2 - margin, -depth / 2 - margin, 0.0])
        self.shape = (int(np.ceil((width + 2 * margin) / voxel)),
                      int(np.ceil((depth + 2 * margin) / voxel)),
                      int(np.ceil(z_max / voxel)))
        self.grid = np.zeros(self.shape, np.uint8)
        self.ground_seen = np.zeros(self.shape[:2], bool)
        self.n_scans = 0
        self._offsets = {}

    # -- indexing ----------------------------------------------------------
    def index(self, pts):
        k = np.floor((np.asarray(pts, float) - self.origin) / self.v).astype(np.int64)
        ok = ((k >= 0) & (k < np.array(self.shape))).all(axis=-1)
        return k, ok

    def state_at(self, pts):
        k, ok = self.index(pts)
        out = np.full(len(k), OCC, np.uint8)  # outside the mapped box: treat as occupied-safe
        out[ok] = self.grid[k[ok, 0], k[ok, 1], k[ok, 2]]
        return out, ok

    # -- integration -------------------------------------------------------
    def integrate(self, scan, step=0.4):
        o = np.asarray(scan.origin, float)
        ends = np.vstack([scan.hits, scan.free_ends]) if len(scan.free_ends) else scan.hits
        is_hit = np.r_[np.ones(len(scan.hits), bool), np.zeros(len(scan.free_ends), bool)]
        vec = ends - o
        length = np.linalg.norm(vec, axis=1)
        dirs = vec / np.maximum(length[:, None], 1e-9)
        stop = length - np.where(is_hit, 0.75 * self.v, 0.0)
        _carve_free(self.grid, self.origin, self.v, o, dirs, stop, step)
        h = scan.hits
        if len(h):
            k, ok = self.index(h)
            high = ok & (h[:, 2] >= GROUND_Z)
            self.grid[k[high, 0], k[high, 1], k[high, 2]] = OCC
            low = ok & ~high
            self.ground_seen[k[low, 0], k[low, 1]] = True
        self.n_scans += 1

    # -- queries -----------------------------------------------------------
    def line_of_sight(self, origin, targets, step=0.5, start_clear=1.0, end_clear=0.7):
        """Return (blocked bool[n], unknown_length_m float[n]) for rays origin->targets.
        blocked: a known-occupied voxel lies on the open segment."""
        return _trace(self.grid, self.origin, self.v, np.asarray(origin, float),
                      np.ascontiguousarray(targets, float), step, start_clear, end_clear)

    def path_safety(self, p0, p1, hard=1.5, soft=3.0, step=0.5):
        """Map-based path check. Returns (feasible, soft_occupied_fraction,
        unknown_fraction). Hard-infeasible if an occupied voxel lies within
        `hard` m of any path sample."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        n = max(2, int(np.ceil(np.linalg.norm(p1 - p0) / step)) + 1)
        samples = p0[None, :] + (p1 - p0)[None, :] * np.linspace(0, 1, n)[:, None]
        offs, dist = self._neighbourhood(soft)
        violated, near, unknown = _clearance(self.grid, self.origin, self.v, samples, offs, dist, hard)
        if violated:
            return False, 1.0, 1.0
        return True, near / n, unknown / n

    def _neighbourhood(self, radius):
        """Voxel offsets within `radius`, nearest first."""
        if radius not in self._offsets:
            r = int(np.ceil(radius / self.v))
            g = np.arange(-r, r + 1)
            offs = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3) * self.v
            dist = np.linalg.norm(offs, axis=1)
            order = np.argsort(dist, kind="stable")
            order = order[dist[order] <= radius]
            self._offsets[radius] = offs[order], dist[order]
        return self._offsets[radius]

    def known_fraction(self):
        return float((self.grid != UNKNOWN).mean())
