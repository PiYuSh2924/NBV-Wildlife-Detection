"""Drone-side 3D occupancy map built ONLY from LiDAR scans (free space by ray
marching, occupied voxels at returns). It never sees the ground-truth scene."""
from __future__ import annotations

import numpy as np

UNKNOWN, FREE, OCC = 0, 1, 2
GROUND_Z = 0.3  # returns below this height are terrain, not obstacles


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
    def integrate(self, scan, step=0.4, chunk=3000):
        o = scan.origin
        ends = np.vstack([scan.hits, scan.free_ends]) if len(scan.free_ends) else scan.hits
        is_hit = np.r_[np.ones(len(scan.hits), bool), np.zeros(len(scan.free_ends), bool)]
        vec = ends - o
        length = np.linalg.norm(vec, axis=1)
        dirs = vec / np.maximum(length[:, None], 1e-9)
        stop = length - np.where(is_hit, 0.75 * self.v, 0.0)
        for s in range(0, len(ends), chunk):
            sl = slice(s, s + chunk)
            st = stop[sl]
            kmax = int(np.ceil(st.max() / step)) if len(st) else 0
            if kmax < 1:
                continue
            t = (np.arange(1, kmax + 1) * step)[None, :]
            m = t < st[:, None]
            pts = o[None, None, :] + dirs[sl, None, :] * t[:, :, None]
            k, ok = self.index(pts.reshape(-1, 3))
            sel = m.reshape(-1) & ok
            ks = k[sel]
            cur = self.grid[ks[:, 0], ks[:, 1], ks[:, 2]]
            u = ks[cur == UNKNOWN]
            self.grid[u[:, 0], u[:, 1], u[:, 2]] = FREE
        h = scan.hits
        if len(h):
            k, ok = self.index(h)
            high = ok & (h[:, 2] >= GROUND_Z)
            self.grid[k[high, 0], k[high, 1], k[high, 2]] = OCC
            low = ok & ~high
            self.ground_seen[k[low, 0], k[low, 1]] = True
        self.n_scans += 1

    # -- queries -----------------------------------------------------------
    def line_of_sight(self, origin, targets, step=0.5, start_clear=1.0, end_clear=0.7, chunk=1500):
        """Return (blocked bool[n], unknown_length_m float[n]) for rays origin->targets.
        blocked: a known-occupied voxel lies on the open segment."""
        o = np.asarray(origin, float)
        tg = np.asarray(targets, float)
        vec = tg - o
        length = np.linalg.norm(vec, axis=1)
        dirs = vec / np.maximum(length[:, None], 1e-9)
        blocked = np.zeros(len(tg), bool)
        unk = np.zeros(len(tg))
        for s in range(0, len(tg), chunk):
            sl = slice(s, s + chunk)
            L = length[sl]
            kmax = int(np.ceil(L.max() / step)) if len(L) else 0
            if kmax < 1:
                continue
            t = start_clear + np.arange(kmax) * step
            m = (t[None, :] < (L - end_clear)[:, None])
            pts = o[None, None, :] + dirs[sl, None, :] * t[None, :, None]
            st, _ = self.state_at(pts.reshape(-1, 3))
            st = st.reshape(len(L), kmax)
            blocked[sl] = ((st == OCC) & m).any(axis=1)
            unk[sl] = ((st == UNKNOWN) & m).sum(axis=1) * step
        return blocked, unk

    def path_safety(self, p0, p1, hard=1.5, soft=3.0, step=0.5):
        """Map-based path check. Returns (feasible, soft_occupied_fraction,
        unknown_fraction). Hard-infeasible if an occupied voxel lies within
        `hard` m of any path sample."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        n = max(2, int(np.ceil(np.linalg.norm(p1 - p0) / step)) + 1)
        samples = p0[None, :] + (p1 - p0)[None, :] * np.linspace(0, 1, n)[:, None]
        r = int(np.ceil(soft / self.v))
        offs = np.array([(i, j, k) for i in range(-r, r + 1) for j in range(-r, r + 1)
                         for k in range(-r, r + 1)], float) * self.v
        dist = np.linalg.norm(offs, axis=1)
        offs, dist = offs[dist <= soft], dist[dist <= soft]
        # subsample neighbourhood for speed (every sample, coarse offsets)
        pts = samples[:, None, :] + offs[None, :, :]
        st, ok = self.state_at(pts.reshape(-1, 3))
        st = st.reshape(len(samples), len(offs))
        occ = st == OCC
        feasible = not (occ & (dist[None, :] <= hard)).any()
        soft_frac = float(occ.any(axis=1).mean())
        centre, _ = self.state_at(samples)
        unk_frac = float((centre == UNKNOWN).mean())
        return feasible, soft_frac, unk_frac

    def known_fraction(self):
        return float((self.grid != UNKNOWN).mean())
