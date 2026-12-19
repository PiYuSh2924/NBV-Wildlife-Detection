"""Experiment configuration (single source of truth, JSON-serialisable).

Every numeric value that is an *assumption* rather than a published
manufacturer specification is tagged ASSUMPTION in its comment and listed in
ASSUMPTIONS_REGISTER.md. Configuration never contains ground-truth data.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import MISSING, dataclass, field, asdict, fields, is_dataclass
from typing import Any


@dataclass
class WorldConfig:
    width: float = 80.0                  # m (forest extent in x)
    depth: float = 80.0                  # m (forest extent in y)
    trees_per_hectare: float = 450.0     # ASSUMPTION: synthetic stand density
    num_animals: int = 16
    # species -> sampling weight. Geometry per species lives in world.SPECIES.
    species_weights: dict = field(default_factory=lambda: {"deer": 0.5, "boar": 0.5})
    min_animal_separation_m: float = 4.0
    min_animal_tree_clearance_m: float = 0.8
    start_inset_m: float = 4.0
    altitude_m: float = 24.0             # start / cruise altitude

    @property
    def num_trees(self) -> int:
        return int(round(self.trees_per_hectare * self.width * self.depth / 1e4))


@dataclass
class SensorConfig:
    # RGB camera. Resolution here is the RENDERED resolution, not the physical
    # Basler a2A2464-115g5cBAS sensor (2448x2048). FOV is lens-dependent and
    # unresolved for the real payload: ASSUMPTION.
    image_width: int = 480
    image_height: int = 360
    hfov_deg: float = 60.0
    camera_far_m: float = 100.0
    min_blob_area_px: int = 12           # ASSUMPTION: proxy detector threshold
    # LiDAR: Livox Mid-360 published envelope; scan pattern is a simplified
    # regular grid (NOT the proprietary non-repetitive pattern).
    lidar_azimuth_samples: int = 400
    lidar_elevation_samples: int = 50    # 400*50 = 20,000 pts = 200 kpts/s * 0.1 s
    lidar_vfov_deg: tuple = (-7.0, 52.0)  # published
    lidar_range_m: float = 40.0          # published @10% reflectivity (conservative)
    lidar_mount: str = "inverted"        # ASSUMPTION: sensor axis pointing down
    lidar_range_noise_sigma_m: float = 0.0  # no vendor noise model claimed


@dataclass
class BeliefConfig:
    cell_size_m: float = 1.0
    prior: float = 0.03                  # ASSUMPTION
    p_detect: float = 0.80               # ASSUMPTION until calibrate_detector.py is run
    p_false_alarm: float = 0.01          # ASSUMPTION, per cell per frame
    loc_sigma_m: float = 1.0             # ASSUMPTION, image->ground localisation
    unknown_hazard_per_m: float = 0.05   # ASSUMPTION, occlusion hazard in unmapped space
    min_detection_visibility: float = 0.5
    voxel_m: float = 0.5
    max_range_m: float = 60.0            # ASSUMPTION: max useful camera range
    height_layers: tuple = (0.4,)        # layer heights (ground only for now)
    z_max_m: float = 30.0


@dataclass
class PlannerConfig:
    altitudes_m: tuple = (24.0, 14.0)
    lattice_step_m: float = 8.0
    local_radius_m: float = 16.0
    global_step_m: float = 20.0
    pitches_deg: tuple = (-90.0, -55.0)  # -90 = nadir
    oblique_yaws_deg: tuple = (0.0, 90.0, 180.0, 270.0)
    boundary_margin_m: float = 2.0
    safety_margin_m: float = 1.5         # hard clearance around drone (map-based)
    soft_margin_m: float = 3.0
    speed_mps: float = 5.0
    # Objective: J = w_ig*IG + w_det*EDET + w_geo*GEO - w_travel*TRAVEL - w_risk*RISK
    w_ig: float = 1.0
    w_det: float = 0.5
    w_geo: float = 0.15
    w_travel: float = 0.15
    w_risk: float = 0.30
    unknown_path_weight: float = 0.3
    stop_if_gain_below: float = 0.0      # search-completion rule (disabled by default)
    suppress_found_radius_m: float = 3.0  # cells within this radius of a drone-side track are 'explained'
                                          # and removed from IG/EDET; used ONLY by the 'proposed_nbv_suppress' ablation.


@dataclass
class EvalConfig:
    match_radius_m: float = 3.0
    match_radius_sweep_m: tuple = (2.0, 3.0, 5.0)
    visible_fraction_threshold: float = 0.25
    drone_radius_m: float = 0.6
    track_radius_m: float = 2.5


@dataclass
class RealismConfig:
    """Effects the published benchmark leaves out. Everything is off by default, and every
    value is an ASSUMPTION chosen to stress the planners, not a measurement."""
    scenario: str = "baseline"
    # animals
    herd_size: int = 1                   # 1 = placed independently
    herd_radius_m: float = 9.0
    walk_speed_mps: float = 0.0          # 0 = standing still
    mean_rest_s: float = 15.0
    home_range_m: float = 12.0           # animals stay within this distance of where they started
    # vegetation
    shrubs_per_hectare: float = 0.0
    # sensing
    lidar_dropout: float = 0.0           # share of returns lost
    position_error_m: float = 0.0        # per-axis sigma between where the drone is and where it believes it is
    half_detection_area_px: float = 0.0  # blob area detected half of the time; 0 = detector never misses
    false_alarms_per_image: float = 0.0
    # mission
    max_flight_m: float = 0.0            # battery range; 0 = unlimited
    seconds_per_observation: float = 2.0


@dataclass
class ExperimentConfig:
    name: str = "benchmark"
    observations: int = 30
    seeds: tuple = tuple(range(2000, 2010))     # test seeds (1-4: calibration/selection; 1000-1004 seen in an aborted run)
    methods: tuple = ("random", "lawnmower", "grid", "geometry_nbv",
                      "visibility_nbv", "proposed_nbv", "proposed_nbv_suppress")
    world: WorldConfig = field(default_factory=WorldConfig)
    sensor: SensorConfig = field(default_factory=SensorConfig)
    belief: BeliefConfig = field(default_factory=BeliefConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    realism: RealismConfig = field(default_factory=RealismConfig)

    def to_dict(self) -> dict:
        return _jsonable(asdict(self))

    def digest(self) -> str:
        d = self.to_dict()
        if self.realism == RealismConfig():
            del d["realism"]             # keeps the digests of runs made before this section existed
        blob = json.dumps(d, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:12]

    @classmethod
    def from_dict(cls, d: dict) -> "ExperimentConfig":
        return _build(cls, d)


def _jsonable(x: Any):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def _build(cls, d):
    kwargs = {}
    for f in fields(cls):
        if f.name not in d:
            continue
        v = d[f.name]
        default = (f.default if f.default is not MISSING else f.default_factory())
        if is_dataclass(default):
            kwargs[f.name] = _build(type(default), v)
        elif isinstance(default, tuple):
            kwargs[f.name] = tuple(v)
        else:
            kwargs[f.name] = v
    return cls(**kwargs)


def validate(cfg: ExperimentConfig) -> None:
    w, s, b, p, r = cfg.world, cfg.sensor, cfg.belief, cfg.planner, cfg.realism
    if r.herd_size < 1 or not 0 <= r.lidar_dropout < 1:
        raise ValueError("herd_size must be >= 1 and lidar_dropout in [0, 1)")
    if min(r.walk_speed_mps, r.shrubs_per_hectare, r.position_error_m, r.half_detection_area_px,
           r.false_alarms_per_image, r.max_flight_m) < 0:
        raise ValueError("realism settings must not be negative")
    if w.width <= 10 or w.depth <= 10:
        raise ValueError("forest must be larger than 10 m")
    if cfg.observations < 2:
        raise ValueError("observations must be >= 2")
    if not 0 < b.prior < 1 or not 0 < b.p_detect <= 1 or not 0 <= b.p_false_alarm < 1:
        raise ValueError("belief probabilities out of range")
    if s.lidar_mount not in ("inverted", "level"):
        raise ValueError("lidar_mount must be 'inverted' or 'level'")
    if any(a <= 0 for a in p.altitudes_m):
        raise ValueError("altitudes must be positive")
    unknown = set(cfg.methods) - {"random", "lawnmower", "grid", "geometry_nbv",
                                  "visibility_nbv", "proposed_nbv", "proposed_nbv_suppress"}
    if unknown:
        raise ValueError(f"unknown methods: {sorted(unknown)}")
