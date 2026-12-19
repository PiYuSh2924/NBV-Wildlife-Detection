"""Drone-side simulation: sensors -> perception -> map/belief -> planner.

The DroneSimulation object holds only the drone's own estimated knowledge.
The ground-truth world is handed to the SENSOR constructors only; it is not
stored on this object, and the evaluator never feeds anything back here."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from nbv_wildlife.camera_geometry import camera_basis_from_yaw_pitch
from nbv_wildlife.camera_perception import ImageBasedWildlifeDetector, UnreliableDetector
from nbv_wildlife.config import ExperimentConfig
from nbv_wildlife.occupancy import OccupancyMap
from nbv_wildlife.observation_model import ObservationModel
from nbv_wildlife.belief_map import LayeredBeliefMap
from nbv_wildlife.planners import (NBVPlanner, RandomPolicy, FixedRoutePolicy, PlannerInput,
                                   lawnmower_route, grid_route)
from nbv_wildlife.camera_geometry import vertical_fov_rad
from nbv_wildlife.sensors import LidarScan, Mid360Lidar, RaycastRGBCamera
from nbv_wildlife.tracking import TrackManager
from nbv_wildlife.viewpoints import CameraPose


@dataclass
class Observation:
    step: int
    pose: object
    image: np.ndarray
    detections: list
    n_lidar_hits: int
    cell_idx: np.ndarray        # belief cells inside the camera frustum
    cell_v: np.ndarray          # model line-of-sight probability for those cells
    entropy_drop_bits: float
    lidar_points: np.ndarray = None   # current scan returns (for visualisation)
    actual_pose: object = None        # where the sensors really were (differs under position error)


class DroneSimulation:
    def __init__(self, world, cfg: ExperimentConfig, method: str, seed: int):
        self.cfg, self.method = cfg, method
        wc = cfg.world
        self.camera = RaycastRGBCamera(world, cfg.sensor)
        self.lidar = Mid360Lidar(world, cfg.sensor, np.random.default_rng(seed + 7),
                                  cfg.realism.lidar_dropout)
        self.detector = ImageBasedWildlifeDetector(min_area_px=cfg.sensor.min_blob_area_px)
        r = cfg.realism
        if r.half_detection_area_px > 0 or r.false_alarms_per_image > 0:
            self.detector = UnreliableDetector(self.detector, r.half_detection_area_px, r.false_alarms_per_image,
                                               np.random.default_rng(seed + 11))
        self._drift = np.random.default_rng(seed + 13)
        self.occ = OccupancyMap(wc.width, wc.depth, cfg.belief.z_max_m, cfg.belief.voxel_m)
        self.model = ObservationModel(cfg.belief, cfg.sensor)
        self.belief = LayeredBeliefMap(wc.width, wc.depth, cfg.belief)
        self.tracks = TrackManager(cfg.evaluation.track_radius_m)
        self.pose = world.start_pose()
        start = self.pose
        self.bounds = (-wc.width / 2 + cfg.planner.boundary_margin_m, wc.width / 2 - cfg.planner.boundary_margin_m,
                       -wc.depth / 2 + cfg.planner.boundary_margin_m, wc.depth / 2 - cfg.planner.boundary_margin_m)
        self.step = 0
        self.distance = 0.0
        self.path = [np.asarray(start.position, float).copy()]
        self.policy = self._make_policy(method, seed, start)

    def _make_policy(self, method, seed, start):
        wc, pc = self.cfg.world, self.cfg.planner
        if method in ("geometry_nbv", "visibility_nbv", "proposed_nbv", "proposed_nbv_suppress"):
            return NBVPlanner(method)
        if method == "random":
            return RandomPolicy(np.random.default_rng(seed * 7919 + 1))
        vf = vertical_fov_rad(self.cfg.sensor.image_width, self.cfg.sensor.image_height, self.cfg.sensor.hfov_deg)
        if method == "lawnmower":
            r = lawnmower_route(wc.width, wc.depth, wc.altitude_m, self.cfg.sensor.hfov_deg, vf, start.position[:2])
        elif method == "grid":
            r = grid_route(wc.width, wc.depth, wc.altitude_m, self.cfg.observations, start.position[:2])
        else:
            raise ValueError(method)
        r = [p for p in r if np.linalg.norm(p.position[:2] - start.position[:2]) > 5.0]
        return FixedRoutePolicy(r)

    # -- one observation ----------------------------------------------------
    def observe(self) -> Observation:
        pose = self.pose                      # where the drone believes it is
        actual, error = pose, None
        if self.cfg.realism.position_error_m > 0:
            error = self._drift.normal(0, self.cfg.realism.position_error_m, 3)
            actual = CameraPose(np.asarray(pose.position, float) + error, pose.yaw, pose.pitch)
        image = self.camera.render(actual)
        dets = self.detector.detect(image, pose, camera_basis_from_yaw_pitch, self.cfg.sensor.hfov_deg)
        scan = self.lidar.scan(actual)
        if error is not None:                 # the drone places the scan where it thinks it is
            scan = LidarScan(scan.origin - error, scan.hits - error, scan.free_ends - error, scan.n_rays)
        self.occ.integrate(scan)
        idx, v = self.model.visibility(self.occ, self.belief.centers, pose)
        h0 = self.belief.total_entropy_bits()
        self.belief.update(idx, v, dets, self.model)
        self.tracks.update(dets, self.step)
        return Observation(self.step, pose, image, dets, len(scan.hits), idx, v,
                           h0 - self.belief.total_entropy_bits(), scan.hits, actual)

    def plan(self):
        inp = PlannerInput(self.pose, self.belief, self.occ, self.model, self.step, self.bounds, self.cfg.planner,
                           tuple(tuple(p[:2]) for p in self.tracks.positions))
        nxt = self.policy.choose(inp)
        return nxt, dict(self.policy.last_info)

    def can_reach(self, pose):
        """Is there enough battery left to fly there?"""
        limit = self.cfg.realism.max_flight_m
        leg = float(np.linalg.norm(np.asarray(pose.position) - np.asarray(self.pose.position)))
        return limit <= 0 or self.distance + leg <= limit

    def move_to(self, pose):
        d = float(np.linalg.norm(np.asarray(pose.position) - np.asarray(self.pose.position)))
        self.distance += d
        self.pose = pose
        self.path.append(np.asarray(pose.position, float).copy())
        self.step += 1
        return d
