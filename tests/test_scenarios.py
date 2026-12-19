import copy

import numpy as np
import pytest

from nbv_wildlife.camera_perception import UnreliableDetector
from nbv_wildlife.config import ExperimentConfig, validate
from nbv_wildlife.episode import run_episode
from nbv_wildlife.scenarios import SCENARIOS, apply_scenario
from nbv_wildlife.simulation import DroneSimulation
from nbv_wildlife.world import GroundTruthWorld


def build(cfg, name, seed=7):
    c = apply_scenario(cfg, name)
    return c, GroundTruthWorld(c.world, seed, seed, c.realism)


@pytest.mark.parametrize("name", SCENARIOS)
def test_scenarios_are_valid_and_leave_the_planner_alone(name):
    base = ExperimentConfig()
    c = apply_scenario(base, name)
    validate(c)
    assert c.planner == base.planner and c.belief == base.belief
    assert ExperimentConfig.from_dict(c.to_dict()) == c
    assert (c.digest() == base.digest()) == (name == "baseline")


def test_unknown_scenario_is_rejected():
    with pytest.raises(ValueError):
        apply_scenario(ExperimentConfig(), "underwater")


def test_walking_animals_move_the_same_way_every_time(small_cfg):
    c, w = build(small_cfg, "walking")
    start = np.array([a.center for a in w.animals])
    w.set_time(120.0); later = np.array([a.center for a in w.animals])
    w.set_time(0.0)
    assert np.allclose(start, [a.center for a in w.animals])
    w.set_time(120.0)
    assert np.allclose(later, [a.center for a in w.animals])
    moved = np.linalg.norm(later - start, axis=1)
    assert moved.max() > 1 and moved.max() <= c.realism.home_range_m + 1e-6
    half = c.world.width / 2
    assert np.abs(later[:, :2]).max() <= half


def test_camera_sees_an_animal_where_it_walked_to(small_cfg):
    cfg = copy.deepcopy(small_cfg); cfg.world.trees_per_hectare = 25.0
    c, w = build(cfg, "walking", 11)
    w.set_time(200.0)
    from nbv_wildlife.camera_geometry import camera_basis_from_yaw_pitch
    from nbv_wildlife.camera_perception import ImageBasedWildlifeDetector
    from nbv_wildlife.sensors import RaycastRGBCamera
    from nbv_wildlife.viewpoints import CameraPose
    a = w.animals[0]
    pose = CameraPose(np.array([*a.center[:2], 18.0]), 0.0, -np.pi / 2)
    found = ImageBasedWildlifeDetector(12).detect(RaycastRGBCamera(w, c.sensor).render(pose), pose,
                                                  camera_basis_from_yaw_pitch, c.sensor.hfov_deg)
    assert min(np.linalg.norm(d.estimated_ground_position[:2] - a.center[:2]) for d in found) < 2


def test_herds_stay_together(small_cfg):
    cfg = copy.deepcopy(small_cfg); cfg.world.num_animals = 8
    c, w = build(cfg, "herds")
    xy = np.array([a.center[:2] for a in w.animals])
    for herd in (xy[:4], xy[4:]):
        assert np.linalg.norm(herd - herd[0], axis=1).max() <= c.realism.herd_radius_m


def test_shrubs_do_not_change_the_trees(small_cfg):
    cfg = copy.deepcopy(small_cfg)
    plain = GroundTruthWorld(cfg.world, 7, 7)
    cfg.realism.shrubs_per_hectare = 300
    shrubby = GroundTruthWorld(cfg.world, 7, 7, cfg.realism)
    assert np.allclose(plain.tree_xy, shrubby.tree_xy) and len(shrubby.shrubs) == 48 and len(plain.shrubs) == 0


def test_detection_probability_grows_with_size():
    d = UnreliableDetector(None, 60, 0, None)
    assert d.p_detect(60) == pytest.approx(0.5)
    assert d.p_detect(12) < 0.05 < 0.9 < d.p_detect(300)


def test_position_error_separates_belief_from_reality(small_cfg):
    c, w = build(small_cfg, "noisy_sensors")
    obs = DroneSimulation(w, c, "geometry_nbv", 1).observe()
    off = np.linalg.norm(obs.actual_pose.position - obs.pose.position)
    assert 0 < off < 4


def test_battery_ends_the_flight(small_cfg):
    cfg = copy.deepcopy(small_cfg); cfg.observations = 12
    c = apply_scenario(cfg, "short_battery"); c.realism.max_flight_m = 60.0
    w = GroundTruthWorld(c.world, 7, 7, c.realism)
    s = run_episode(w, c, "geometry_nbv", 1)["summary"]
    assert s["distance_m"] <= 60 and s["observations_used"] < 12


def test_everything_at_once_is_reproducible(small_cfg):
    c, w = build(small_cfg, "everything")
    a, b = (run_episode(w, c, "proposed_nbv", 5) for _ in range(2))
    assert a["trajectory"] == b["trajectory"] and a["summary"]["tp"] == b["summary"]["tp"]
