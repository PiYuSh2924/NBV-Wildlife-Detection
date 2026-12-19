"""Ground-truth world. ONLY the simulator's sensors and the evaluator may use
this module. The planner / belief / perception packages must never import it
(enforced by tests/test_ground_truth_isolation.py)."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import open3d as o3d

from nbv_wildlife.config import RealismConfig, WorldConfig
from nbv_wildlife.environment import create_ellipsoid, create_forest, create_ground
from nbv_wildlife.wildlife_models import create_wildlife_model
from nbv_wildlife.viewpoints import CameraPose

# Extensible species registry: (length, width, height) ranges in metres.
# ASSUMPTION: rough proxy sizes, not measured species morphometrics.
SPECIES = {
    "deer": dict(length=(1.5, 1.9), width=(0.45, 0.6), height=(1.0, 1.35)),
    "boar": dict(length=(1.0, 1.4), width=(0.5, 0.7), height=(0.55, 0.85)),
}


@dataclass(frozen=True)
class Animal:
    animal_id: int
    species: str
    center: np.ndarray       # (3,)
    dimensions: np.ndarray   # length, width, height
    yaw: float
    surface_samples: np.ndarray  # (K,3) vertices subsample, for evaluator visibility


_ANIMAL_ID_OFFSET = 1000


class _LayeredScene:
    """A fixed scene plus one that is rebuilt whenever the animals move."""

    def __init__(self, fixed):
        self._fixed, self._moving = fixed, None

    def set_moving(self, meshes):
        self._moving = o3d.t.geometry.RaycastingScene()
        for m in meshes:
            self._moving.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(m))

    def cast_rays(self, rays):
        a, b = self._fixed.cast_rays(rays), self._moving.cast_rays(rays)
        t, tb = a["t_hit"].numpy(), b["t_hit"].numpy()
        nearer = tb < t
        ids = a["geometry_ids"].numpy().astype(np.int64)
        ids[nearer] = b["geometry_ids"].numpy()[nearer].astype(np.int64) + _ANIMAL_ID_OFFSET
        normals = a["primitive_normals"].numpy()
        normals[nearer] = b["primitive_normals"].numpy()[nearer]
        as_tensor = o3d.core.Tensor.from_numpy
        return dict(t_hit=as_tensor(np.where(nearer, tb, t)), geometry_ids=as_tensor(ids),
                    primitive_normals=as_tensor(normals))

    def compute_distance(self, points):
        return o3d.core.Tensor.from_numpy(np.minimum(
            self._fixed.compute_distance(points).numpy(), self._moving.compute_distance(points).numpy()))


class GroundTruthWorld:
    """Forest + terrain + animals + a ray-casting scene over all of them."""

    def __init__(self, cfg: WorldConfig, forest_seed: int, animal_seed: int, realism: RealismConfig | None = None):
        self.cfg, self.realism = cfg, realism or RealismConfig()
        self.forest_seed, self.animal_seed = int(forest_seed), int(animal_seed)
        self.forest = create_forest(cfg.width, cfg.depth, cfg.num_trees, forest_seed)
        self.ground = create_ground(cfg.width, cfg.depth)
        trunks = self.forest.tree_meshes[0::2]
        crowns = self.forest.tree_meshes[1::2]
        self.tree_xy = np.array([np.asarray(m.vertices)[:, :2].mean(axis=0) for m in trunks])
        self.trunk_mesh = _merge(trunks)
        self.crown_mesh = _merge(crowns)
        self.shrubs = self._place_shrubs(forest_seed)
        self.animals = self._place_animals(animal_seed)
        self.animal_meshes = [self._animal_mesh(a) for a in self.animals]
        self.scene = o3d.t.geometry.RaycastingScene()
        self.ids = {}
        for name, mesh in (("ground", self.ground), ("trunk", self.trunk_mesh),
                           ("crown", self.crown_mesh)):
            self.ids[name] = self.scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        if len(self.shrubs):
            mesh = _merge([create_ellipsoid(s[:3], s[3:], resolution=8) for s in self.shrubs])
            self.ids["shrub"] = self.scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        self.moving = self.realism.walk_speed_mps > 0
        if self.moving:
            self._walks = [self._plan_walk(a, np.random.default_rng((animal_seed, 101, a.animal_id)))
                           for a in self.animals]
            self.scene = _LayeredScene(self.scene)
            self.animal_ids = [_ANIMAL_ID_OFFSET + i for i in range(len(self.animals))]
            self.set_time(0.0)
            return
        self.animal_ids = []
        for mesh in self.animal_meshes:
            self.animal_ids.append(self.scene.add_triangles(
                o3d.t.geometry.TriangleMesh.from_legacy(mesh)))

    # -- construction ----------------------------------------------------
    def _place_animals(self, seed):
        rng = np.random.default_rng(seed)
        names = list(self.cfg.species_weights)
        w = np.array([self.cfg.species_weights[n] for n in names], float)
        w /= w.sum()
        animals, placed = [], []
        hx, hy = self.cfg.width / 2 - 2.0, self.cfg.depth / 2 - 2.0
        attempts = 0
        while len(animals) < self.cfg.num_animals:
            attempts += 1
            if attempts > 20000:
                raise RuntimeError("could not place animals; relax separation/clearance")
            herd = self.realism.herd_size
            if len(animals) % herd:             # join the herd whose first member is already placed
                leader, r = placed[len(animals) - len(animals) % herd], self.realism.herd_radius_m
                xy = leader + rng.uniform(-r, r, 2)
                if np.linalg.norm(xy - leader) > r or abs(xy[0]) > hx or abs(xy[1]) > hy:
                    continue
            else:
                xy = np.array([rng.uniform(-hx, hx), rng.uniform(-hy, hy)])
            if placed and np.min(np.linalg.norm(np.array(placed) - xy, axis=1)) < self.cfg.min_animal_separation_m:
                continue
            if np.min(np.linalg.norm(self.tree_xy - xy, axis=1)) < self.cfg.min_animal_tree_clearance_m:
                continue
            species = names[int(rng.choice(len(names), p=w))]
            spec = SPECIES[species]
            dims = np.array([rng.uniform(*spec["length"]), rng.uniform(*spec["width"]),
                             rng.uniform(*spec["height"])])
            center = np.array([xy[0], xy[1], dims[2] / 2.0])
            yaw = float(rng.uniform(-np.pi, np.pi))
            mesh = self._raw_mesh(center, dims, yaw)
            verts = np.asarray(mesh.vertices)
            samples = verts[:: max(1, len(verts) // 60)]
            animals.append(Animal(len(animals), species, center, dims, yaw, samples.copy()))
            placed.append(xy)
        return animals

    def _place_shrubs(self, seed):
        """(x, y, z, rx, ry, rz) per shrub: 0.5 to 1.5 m tall, so they hide animals from the side."""
        n = int(round(self.realism.shrubs_per_hectare * self.cfg.width * self.cfg.depth / 1e4))
        rng = np.random.default_rng((seed, 202))
        h, r = rng.uniform(0.5, 1.5, n), rng.uniform(0.5, 1.3, (n, 2))
        x = rng.uniform(-self.cfg.width / 2 + 1, self.cfg.width / 2 - 1, n)
        y = rng.uniform(-self.cfg.depth / 2 + 1, self.cfg.depth / 2 - 1, n)
        return np.column_stack([x, y, h * 0.45, r, h * 0.55])

    # -- movement ----------------------------------------------------------
    def _plan_walk(self, animal, rng, horizon_s=3600.0):
        """Rest, walk to a nearby spot, rest again. Fixed in advance as a function of time, so every
        policy meets the same animals doing the same things. Rows: (start, end, x0, y0, x1, y1)."""
        r, home = self.realism, animal.center[:2]
        hx, hy = self.cfg.width / 2 - 2.0, self.cfg.depth / 2 - 2.0
        at, t, legs = home.copy(), 0.0, []
        while t < horizon_s:
            rest = float(rng.exponential(r.mean_rest_s))
            legs.append((t, t + rest, *at, *at)); t += rest
            for _ in range(30):
                to = home + rng.uniform(-r.home_range_m, r.home_range_m, 2)
                if np.linalg.norm(to - home) <= r.home_range_m and abs(to[0]) <= hx and abs(to[1]) <= hy \
                        and self._clear_of_trunks(at, to):
                    took = float(np.linalg.norm(to - at)) / r.walk_speed_mps
                    legs.append((t, t + took, *at, *to)); t += took; at = to
                    break
        return np.array(legs)

    def _clear_of_trunks(self, a, b):
        d = b - a
        u = np.clip((self.tree_xy - a) @ d / max(d @ d, 1e-9), 0, 1)
        return np.linalg.norm(a + u[:, None] * d - self.tree_xy, axis=1).min() >= self.cfg.min_animal_tree_clearance_m

    def set_time(self, seconds):
        """Put every animal where it is this many seconds into the mission."""
        if not self.moving:
            return
        now = []
        for a, legs in zip(self.animals, self._walks):
            t0, t1, x0, y0, x1, y1 = legs[min(np.searchsorted(legs[:, 1], seconds), len(legs) - 1)]
            u = np.clip((seconds - t0) / max(t1 - t0, 1e-9), 0, 1)
            center = np.array([x0 + u * (x1 - x0), y0 + u * (y1 - y0), a.center[2]])
            yaw = a.yaw if (x0, y0) == (x1, y1) else float(np.arctan2(y1 - y0, x1 - x0))
            verts = np.asarray(self._raw_mesh(center, a.dimensions, yaw).vertices)
            now.append(Animal(a.animal_id, a.species, center, a.dimensions, yaw,
                              verts[:: max(1, len(verts) // 60)].copy()))
        self.animals = now
        self.animal_meshes = [self._animal_mesh(a) for a in now]
        self.scene.set_moving(self.animal_meshes)

    @staticmethod
    def _raw_mesh(center, dims, yaw):
        mesh = create_wildlife_model(center, dims)
        R = o3d.geometry.get_rotation_matrix_from_xyz([0, 0, yaw])
        mesh.rotate(R, center=np.asarray(center, float))
        return mesh

    def _animal_mesh(self, a: Animal):
        return self._raw_mesh(a.center, a.dimensions, a.yaw)

    # -- helpers ---------------------------------------------------------
    def start_pose(self) -> CameraPose:
        i = self.cfg.start_inset_m
        return CameraPose(np.array([-self.cfg.width / 2 + i, -self.cfg.depth / 2 + i,
                                    self.cfg.altitude_m]), 0.0, -np.pi / 2)

    def distance_to_geometry(self, points: np.ndarray) -> np.ndarray:
        t = o3d.core.Tensor(np.asarray(points, np.float32), dtype=o3d.core.Dtype.Float32)
        return self.scene.compute_distance(t).numpy()


def _merge(meshes):
    out = o3d.geometry.TriangleMesh()
    for m in meshes:
        out += m
    out.compute_vertex_normals()
    return out
