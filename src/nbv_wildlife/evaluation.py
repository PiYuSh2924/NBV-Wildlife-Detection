"""Evaluator: the ONLY component that uses ground truth. Nothing computed
here is returned to the planner, belief or perception."""
from __future__ import annotations

import numpy as np
import open3d as o3d

from nbv_wildlife.camera_geometry import camera_basis_from_yaw_pitch, vertical_fov_rad
from nbv_wildlife.config import ExperimentConfig


class EvaluationOracle:
    def __init__(self, world, cfg: ExperimentConfig):
        self.world, self.cfg = world, cfg
        self.animals = world.animals
        self.found: set[int] = set()      # animals detected at least once, judged at that moment
        self.tan_h = np.tan(np.deg2rad(cfg.sensor.hfov_deg) / 2)
        self.tan_v = np.tan(vertical_fov_rad(cfg.sensor.image_width, cfg.sensor.image_height, cfg.sensor.hfov_deg) / 2)
        self.ever_visible: set[int] = set()
        self.coverage_mask: np.ndarray | None = None
        self.collisions = 0
        self.collision_samples = 0
        self.min_clearance = np.inf
        self.sync()

    def sync(self):
        """Read the animals' current positions (they only change when they walk)."""
        self.animals = self.world.animals
        self.gt_xy = np.array([a.center[:2] for a in self.animals])
        self._samples = np.vstack([a.surface_samples for a in self.animals])
        self._owner = np.concatenate([[a.animal_id] * len(a.surface_samples) for a in self.animals])

    # -- matching ----------------------------------------------------------
    def match(self, track_xy, radius):
        """Global greedy nearest one-to-one matching of tracks to animals."""
        n_t, n_a = len(track_xy), len(self.gt_xy)
        if n_t == 0:
            return dict(tp=0, fp=0, fn=n_a, matched=[], errors=[], precision=float("nan"), recall=0.0)
        d = np.linalg.norm(np.asarray(track_xy)[:, None, :2] - self.gt_xy[None, :, :], axis=2)
        pairs = sorted((d[i, j], i, j) for i in range(n_t) for j in range(n_a) if d[i, j] <= radius)
        ut, ua, matched, errs = set(), set(), [], []
        for dist, i, j in pairs:
            if i in ut or j in ua:
                continue
            ut.add(i); ua.add(j); matched.append(j); errs.append(float(dist))
        tp = len(matched)
        return dict(tp=tp, fp=n_t - tp, fn=n_a - tp, matched=matched, errors=errs,
                    precision=tp / n_t, recall=tp / n_a)

    def credit(self, detections, radius):
        """Match one image's detections to where the animals are right now."""
        self.found |= set(self.match([d.estimated_ground_position for d in detections], radius)["matched"])

    def score(self, track_xy, radius):
        """Standing animals are matched to the final tracks, as published. A walking animal has left
        the spot where it was seen, so it counts as found if a detection matched it at the time;
        tracks beyond that number are false or repeated."""
        if not self.world.moving:
            return self.match(track_xy, radius)
        n, tp = len(track_xy), min(len(self.found), len(track_xy))
        return dict(tp=tp, fp=n - tp, fn=len(self.animals) - tp, matched=sorted(self.found), errors=[],
                    precision=tp / n if n else float("nan"), recall=tp / len(self.animals))

    # -- true observability ------------------------------------------------
    def visible_fraction_per_animal(self, pose):
        right, up, fwd = camera_basis_from_yaw_pitch(pose.yaw, pose.pitch)
        o = np.asarray(pose.position, float)
        d = self._samples - o
        z, x, y = d @ fwd, d @ right, d @ up
        inside = (z > 0.1) & (np.abs(x) <= self.tan_h * z) & (np.abs(y) <= self.tan_v * z)
        vis = np.zeros(len(self._samples), bool)
        if inside.any():
            dist = np.linalg.norm(d[inside], axis=1)
            dirs = (d[inside] / dist[:, None]).astype(np.float32)
            rays = np.concatenate([np.repeat(o[None].astype(np.float32), len(dirs), 0), dirs], 1)
            t = self.world.scene.cast_rays(o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32))["t_hit"].numpy()
            vis[np.flatnonzero(inside)] = t >= dist - 0.15
        frac = np.zeros(len(self.animals))
        infov = np.zeros(len(self.animals), bool)
        for a in self.animals:
            m = self._owner == a.animal_id
            frac[a.animal_id] = vis[m].mean()
            infov[a.animal_id] = inside[m].any()
        return frac, infov

    def update_visibility(self, pose):
        frac, infov = self.visible_fraction_per_animal(pose)
        for i in np.flatnonzero(frac >= self.cfg.evaluation.visible_fraction_threshold):
            self.ever_visible.add(int(i))
        return frac, infov

    def update_coverage(self, pose, centers, tol=0.15):
        right, up, fwd = camera_basis_from_yaw_pitch(pose.yaw, pose.pitch)
        o = np.asarray(pose.position, float)
        pts = np.column_stack([centers[:, :2], np.full(len(centers), 0.4)])
        d = pts - o
        z, x, y = d @ fwd, d @ right, d @ up
        inside = np.flatnonzero((z > 0.1) & (np.abs(x) <= self.tan_h * z) & (np.abs(y) <= self.tan_v * z)
                                & (np.linalg.norm(d, axis=1) <= self.cfg.belief.max_range_m))
        if self.coverage_mask is None:
            self.coverage_mask = np.zeros(len(centers), bool)
        if len(inside):
            dist = np.linalg.norm(d[inside], axis=1)
            dirs = (d[inside] / dist[:, None]).astype(np.float32)
            rays = np.concatenate([np.repeat(o[None].astype(np.float32), len(dirs), 0), dirs], 1)
            t = self.world.scene.cast_rays(o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32))["t_hit"].numpy()
            self.coverage_mask[inside[t >= dist - tol]] = True
        return float(self.coverage_mask.mean())

    # -- safety ------------------------------------------------------------
    def check_path(self, p0, p1, step=0.5):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        n = max(2, int(np.ceil(np.linalg.norm(p1 - p0) / step)) + 1)
        pts = p0[None] + (p1 - p0)[None] * np.linspace(0, 1, n)[:, None]
        dist = self.world.distance_to_geometry(pts)
        self.min_clearance = min(self.min_clearance, float(dist.min()))
        bad = int((dist < self.cfg.evaluation.drone_radius_m).sum())
        if bad:
            self.collisions += 1
            self.collision_samples += bad
        return bad
