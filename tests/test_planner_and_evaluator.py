import numpy as np
from types import SimpleNamespace as NS
from nbv_wildlife.belief_map import LayeredBeliefMap
from nbv_wildlife.config import ExperimentConfig
from nbv_wildlife.episode import run_episode
from nbv_wildlife.evaluation import EvaluationOracle
from nbv_wildlife.observation_model import ObservationModel
from nbv_wildlife.occupancy import OccupancyMap
from nbv_wildlife.planners import NBVPlanner, PlannerInput, generate_candidates
from nbv_wildlife.sensors import LidarScan
from nbv_wildlife.viewpoints import CameraPose


def _inp(c, belief=None, occ=None):
    occ = occ or OccupancyMap(40, 40, c.belief.z_max_m, c.belief.voxel_m)
    belief = belief or LayeredBeliefMap(40, 40, c.belief)
    return PlannerInput(CameraPose(np.array([-10., -10., 24.]), 0, -np.pi / 2), belief, occ,
                        ObservationModel(c.belief, c.sensor), 0, (-18, 18, -18, 18), c.planner)


def test_candidates_are_in_bounds_and_avoid_mapped_obstacles(small_cfg):
    occ = OccupancyMap(40, 40, 30, 0.5)
    o = np.array([-10., -10., 24.]); obstacle = np.array([-2., -10., 24.])
    occ.integrate(LidarScan(o, obstacle[None], np.zeros((0, 3)), 1))
    cands = generate_candidates(_inp(small_cfg, occ=occ))
    assert cands
    for c in cands:
        assert -18 <= c.pose.position[0] <= 18 and -18 <= c.pose.position[1] <= 18
        d = np.linalg.norm(c.pose.position - obstacle)
        # no candidate path may pass within the hard margin of the mapped obstacle
        t = np.linspace(0, 1, 60)[:, None]; path = o + (c.pose.position - o) * t
        assert np.linalg.norm(path - obstacle, axis=1).min() > small_cfg.planner.safety_margin_m - 0.3


def test_proposed_planner_uses_belief_but_geometry_planner_does_not(small_cfg):
    c = small_cfg
    b = LayeredBeliefMap(40, 40, c.belief)
    region = (b.xy[:, 0] > 8) & (b.xy[:, 1] > 8)          # uncertain, plausible-animal region far from start
    b.ground[region] = 0.5
    plan_belief = NBVPlanner("proposed_nbv").choose(_inp(c, belief=b)).position
    plan_flat = NBVPlanner("proposed_nbv").choose(_inp(c)).position
    assert np.linalg.norm(plan_belief[:2] - np.array([12., 12.])) < np.linalg.norm(plan_flat[:2] - np.array([12., 12.]))
    g1 = NBVPlanner("geometry_nbv").choose(_inp(c, belief=b)).position
    g2 = NBVPlanner("geometry_nbv").choose(_inp(c)).position
    assert np.allclose(g1, g2)                              # coverage planner ignores belief values


def test_evaluator_matching_and_collisions(small_world, small_cfg):
    ev = EvaluationOracle(small_world, small_cfg)
    gt = ev.gt_xy
    m = ev.match([gt[0] + 0.5, gt[1] + 0.5, np.array([100., 100.])], 3.0)
    assert (m["tp"], m["fp"], m["fn"]) == (2, 1, len(gt) - 2)
    assert abs(m["recall"] - 2 / len(gt)) < 1e-9 and abs(m["precision"] - 2 / 3) < 1e-9
    tx, ty = small_world.tree_xy[0]
    assert ev.check_path([tx - 3, ty, 2.0], [tx + 3, ty, 2.0]) > 0 and ev.collisions == 1   # through a trunk
    n0 = ev.collisions
    assert ev.check_path([tx - 3, ty, 40.0], [tx + 3, ty, 40.0]) == 0 and ev.collisions == n0


def test_episode_runs_reproducibly_and_respects_budget(small_world, small_cfg):
    r1 = run_episode(small_world, small_cfg, "proposed_nbv", 3)
    r2 = run_episode(small_world, small_cfg, "proposed_nbv", 3)
    assert r1["summary"]["observations_used"] <= small_cfg.observations
    assert r1["trajectory"] == r2["trajectory"]
    d = [h["distance_m"] for h in r1["history"]]
    assert all(b >= a for a, b in zip(d, d[1:])) and d[0] == 0
    for m in ("random", "lawnmower", "grid", "geometry_nbv", "visibility_nbv"):
        s = run_episode(small_world, small_cfg, m, 3)["summary"]
        assert 0 <= s["recall"] <= 1 and s["tp"] + s["fn"] == len(small_world.animals)


def test_config_roundtrip():
    c = ExperimentConfig(); assert ExperimentConfig.from_dict(c.to_dict()).digest() == c.digest()


def test_boxed_in_drone_gets_an_escape_candidate(small_cfg):
    occ = OccupancyMap(40, 40, 30, 0.5)
    o = np.array([-10., -10., 14.])
    ring = np.array([o + 0.8 * np.array([np.cos(a), np.sin(a), 0.0]) for a in np.linspace(0, 2 * np.pi, 40)])
    occ.integrate(LidarScan(o, ring, np.zeros((0, 3)), len(ring)))   # obstacles hugging the drone
    inp = PlannerInput(CameraPose(o, 0, -np.pi / 2), LayeredBeliefMap(40, 40, small_cfg.belief), occ,
                       ObservationModel(small_cfg.belief, small_cfg.sensor), 0, (-18, 18, -18, 18), small_cfg.planner)
    cands = generate_candidates(inp)
    assert cands and all(c.pose.position[2] == max(small_cfg.planner.altitudes_m) for c in cands)


def test_found_animals_are_suppressed_in_proposed_gain(small_cfg):
    c = small_cfg; b = LayeredBeliefMap(40, 40, c.belief)
    region = (b.xy[:, 0] > 8) & (b.xy[:, 1] > 8)
    b.ground[region] = 0.5                                         # confident-ish cluster far from start
    base = _inp(c, belief=b)
    from dataclasses import replace
    with_track = replace(base, track_xy=((12.0, 12.0),))
    p0 = NBVPlanner("proposed_nbv").choose(base).position
    p_main = NBVPlanner("proposed_nbv").choose(with_track).position
    p_sup = NBVPlanner("proposed_nbv_suppress").choose(with_track).position
    assert np.allclose(p_main, p0)                                 # main method ignores tracks
    assert np.linalg.norm(p_sup[:2] - [12, 12]) >= np.linalg.norm(p0[:2] - [12, 12])
