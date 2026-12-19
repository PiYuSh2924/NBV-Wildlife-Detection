"""Simulated physical sensors. They read the ground-truth scene (that is what
a sensor physically does) but expose ONLY measurements: an RGB image and a
LiDAR scan. No object identities, labels or coordinates leave this module."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import open3d as o3d

from nbv_wildlife.camera_geometry import camera_basis_from_yaw_pitch, intrinsics, vertical_fov_rad
from nbv_wildlife.config import SensorConfig
from typing import TYPE_CHECKING
if TYPE_CHECKING:  # sensors receive the world object; no ground-truth import at runtime
    from nbv_wildlife.world import GroundTruthWorld

ANIMAL_RGB = (235, 10, 199)  # synthetic detector marker colour (ASSUMPTION A06)

_SKY = np.array([122, 148, 168], np.float32)
_BASE = {"ground": np.array([51, 43, 31], np.float32),
         "trunk": np.array([77, 48, 28], np.float32),
         "crown": np.array([48, 100, 42], np.float32),
         "shrub": np.array([66, 92, 40], np.float32)}
_LIGHT = np.array([0.35, -0.25, 0.9]); _LIGHT /= np.linalg.norm(_LIGHT)


class RaycastRGBCamera:
    """Pinhole RGB camera rendered by ray casting (headless, deterministic).

    Same projection model as camera_perception.ImageBasedWildlifeDetector.
    Animals are drawn unlit in a saturated marker colour (synthetic shortcut)."""

    def __init__(self, world: 'GroundTruthWorld', cfg: SensorConfig):
        self._scene, self._ids, self._animal_ids = world.scene, dict(world.ids), set(world.animal_ids)
        self.cfg = cfg
        self.fx, self.fy, self.cx, self.cy = intrinsics(cfg.image_width, cfg.image_height, cfg.hfov_deg)
        u, v = np.meshgrid(np.arange(cfg.image_width), np.arange(cfg.image_height))
        self._a = ((u - self.cx) / self.fx).ravel().astype(np.float32)
        self._b = ((self.cy - v) / self.fy).ravel().astype(np.float32)

    def render(self, pose) -> np.ndarray:
        right, up, fwd = camera_basis_from_yaw_pitch(pose.yaw, pose.pitch)
        d = (fwd[None, :] + self._a[:, None] * right[None, :] + self._b[:, None] * up[None, :]).astype(np.float32)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        o = np.repeat(np.asarray(pose.position, np.float32)[None, :], len(d), axis=0)
        res = self._scene.cast_rays(o3d.core.Tensor(np.concatenate([o, d], 1), dtype=o3d.core.Dtype.Float32))
        t = res["t_hit"].numpy(); gid = res["geometry_ids"].numpy().astype(np.int64)
        n = res["primitive_normals"].numpy()
        hit = np.isfinite(t) & (t <= self.cfg.camera_far_m)
        img = np.tile(_SKY, (len(d), 1))
        shade = 0.35 + 0.65 * np.abs(n @ _LIGHT)
        for name, g in self._ids.items():
            m = hit & (gid == g)
            img[m] = _BASE[name] * shade[m, None]
        am = hit & np.isin(gid, list(self._animal_ids))
        img[am] = np.array(ANIMAL_RGB, np.float32)
        return np.clip(img, 0, 255).astype(np.uint8).reshape(self.cfg.image_height, self.cfg.image_width, 3)


@dataclass(frozen=True)
class LidarScan:
    origin: np.ndarray       # (3,) sensor position
    hits: np.ndarray         # (N,3) returns inside range
    free_ends: np.ndarray    # (M,3) end of rays with no return (free up to max range)
    n_rays: int


class Mid360Lidar:
    """Simplified Livox Mid-360 model: 360 deg x 59 deg (-7..52 deg) published
    FOV, 40 m range @10% reflectivity, ~20,000 points per 0.1 s frame. Regular
    az/el grid -- NOT the proprietary non-repetitive scan pattern. Mounted
    'inverted' (sensor axis down) so the band covers -52..+7 deg world
    elevation: a >=38 deg blind cone remains around nadir (physical limit)."""

    def __init__(self, world: 'GroundTruthWorld', cfg: SensorConfig, rng: np.random.Generator | None = None,
                 dropout: float = 0.0):
        self.dropout = float(dropout)
        self._scene, self.cfg, self._rng = world.scene, cfg, rng
        az = np.linspace(-np.pi, np.pi, cfg.lidar_azimuth_samples, endpoint=False)
        el = np.deg2rad(np.linspace(cfg.lidar_vfov_deg[0], cfg.lidar_vfov_deg[1], cfg.lidar_elevation_samples))
        aa, ee = np.meshgrid(az, el)
        self._az, self._el = aa.ravel(), ee.ravel()

    def scan(self, pose) -> LidarScan:
        yaw = float(pose.yaw)
        a = self._az + yaw
        sgn = -1.0 if self.cfg.lidar_mount == "inverted" else 1.0
        dirs = np.stack([np.cos(self._el) * np.cos(a), np.cos(self._el) * np.sin(a),
                         sgn * np.sin(self._el)], axis=1).astype(np.float32)
        origin = np.asarray(pose.position, np.float32)
        rays = np.concatenate([np.repeat(origin[None, :], len(dirs), 0), dirs], 1)
        t = self._scene.cast_rays(o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32))["t_hit"].numpy()
        rng_max = self.cfg.lidar_range_m
        ok = np.isfinite(t) & (t <= rng_max) & (t > 0.2)
        if self.dropout > 0 and self._rng is not None:
            # a lost return says nothing about free space either, so the whole ray is dropped
            kept = self._rng.random(len(t)) >= self.dropout
            t, dirs, ok = t[kept], dirs[kept], ok[kept]
        tt = t[ok]
        if self.cfg.lidar_range_noise_sigma_m > 0 and self._rng is not None:
            tt = tt + self._rng.normal(0, self.cfg.lidar_range_noise_sigma_m, tt.shape)
        hits = origin + dirs[ok] * tt[:, None]
        free = origin + dirs[~ok] * rng_max
        return LidarScan(origin.astype(float), hits.astype(float), free.astype(float), len(dirs))
