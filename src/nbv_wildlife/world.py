"""Ground-truth world. ONLY the simulator's sensors and the evaluator may use
this module. The planner / belief / perception packages must never import it
(enforced by tests/test_ground_truth_isolation.py)."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import open3d as o3d

from nbv_wildlife.config import WorldConfig
from nbv_wildlife.environment import create_forest, create_ground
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


class GroundTruthWorld:
    """Forest + terrain + animals + a ray-casting scene over all of them."""

    def __init__(self, cfg: WorldConfig, forest_seed: int, animal_seed: int):
        self.cfg = cfg
        self.forest_seed, self.animal_seed = int(forest_seed), int(animal_seed)
        self.forest = create_forest(cfg.width, cfg.depth, cfg.num_trees, forest_seed)
        self.ground = create_ground(cfg.width, cfg.depth)
        trunks = self.forest.tree_meshes[0::2]
        crowns = self.forest.tree_meshes[1::2]
        self.tree_xy = np.array([np.asarray(m.vertices)[:, :2].mean(axis=0) for m in trunks])
        self.trunk_mesh = _merge(trunks)
        self.crown_mesh = _merge(crowns)
        self.animals = self._place_animals(animal_seed)
        self.animal_meshes = [self._animal_mesh(a) for a in self.animals]
        self.scene = o3d.t.geometry.RaycastingScene()
        self.ids = {}
        for name, mesh in (("ground", self.ground), ("trunk", self.trunk_mesh),
                           ("crown", self.crown_mesh)):
            self.ids[name] = self.scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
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
