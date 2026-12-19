import numpy as np
from types import SimpleNamespace as NS
from nbv_wildlife.belief_map import LayeredBeliefMap, h2
from nbv_wildlife.config import ExperimentConfig
from nbv_wildlife.observation_model import ObservationModel
from nbv_wildlife.occupancy import OccupancyMap, OCC, FREE, UNKNOWN
from nbv_wildlife.sensors import LidarScan
from nbv_wildlife.viewpoints import CameraPose


def test_occupancy_ray_marching_and_line_of_sight():
    occ = OccupancyMap(40, 40, 30, 0.5)
    o = np.array([0., 0., 20.]); hit = np.array([10., 0., 10.])     # obstacle return at z=10
    occ.integrate(LidarScan(o, hit[None], np.zeros((0, 3)), 1))
    assert occ.state_at(hit[None])[0][0] == OCC
    along = o + (hit - o) * np.linspace(0.1, 0.8, 20)[:, None]
    st = occ.state_at(along)[0]
    assert (st == FREE).mean() > 0.7 and not (st == OCC).any()   # sampling may skip corner voxels
    assert occ.state_at(np.array([[-5., 0., 15.]]))[0][0] == UNKNOWN
    gx, gz = np.meshgrid(np.arange(9.0, 11.01, 0.25), np.arange(9.0, 11.01, 0.25))   # 2x2 m obstacle patch
    patch = np.column_stack([gx.ravel(), np.zeros(gx.size), gz.ravel()])
    occ.integrate(LidarScan(o, patch, np.zeros((0, 3)), len(patch)))
    blocked, _ = occ.line_of_sight(o, np.array([[20., 0., 0.], [-10., 0., 5.]]))   # behind patch / elsewhere
    assert blocked[0] and not blocked[1]
    ground_hit = np.array([[4., 4., 0.05]])
    occ.integrate(LidarScan(o, ground_hit, np.zeros((0, 3)), 1))
    assert occ.state_at(ground_hit)[0][0] != OCC            # terrain is not an obstacle


def test_negative_update_matches_bayes_and_occlusion_is_preserved():
    c = ExperimentConfig(); bm = LayeredBeliefMap(20, 20, c.belief); om = ObservationModel(c.belief, c.sensor)
    n = len(bm.ground); idx = np.arange(n)
    p0 = bm.ground.copy()
    bm.update(idx[:10], np.zeros(10), [], om)          # v=0 (occluded): belief must stay
    assert np.allclose(bm.ground[:10], p0[:10], atol=1e-9)
    v = np.full(10, 0.9); pd = c.belief.p_detect * 0.9
    bm.update(idx[10:20], v, [], om)
    expect = p0[10] * (1 - pd) / (p0[10] * (1 - pd) + (1 - p0[10]))   # false-alarm factors cancel
    assert np.allclose(bm.ground[10:20], expect, atol=1e-9) and expect < p0[10]


def test_positive_detection_raises_local_belief_only():
    c = ExperimentConfig(); bm = LayeredBeliefMap(20, 20, c.belief); om = ObservationModel(c.belief, c.sensor)
    idx = np.arange(len(bm.ground)); v = np.full(len(idx), 0.9)
    det = NS(estimated_ground_position=np.array([2.0, 2.0, 0.0]), confidence=0.9)
    bm.update(idx, v, [det], om)
    near = np.argmin(np.linalg.norm(bm.xy - [2, 2], axis=1)); far = np.argmin(np.linalg.norm(bm.xy - [-8, -8], axis=1))
    assert bm.ground[near] > 0.3 > bm.ground[far]


def test_mutual_information_properties():
    c = ExperimentConfig(); bm = LayeredBeliefMap(20, 20, c.belief); om = ObservationModel(c.belief, c.sensor)
    idx = np.arange(20)
    assert bm.mutual_information(idx, np.zeros(20), om) < 1e-6          # occluded view tells nothing
    assert bm.mutual_information(idx, np.full(20, 0.9), om) > bm.mutual_information(idx, np.full(20, 0.3), om) > 0
    bm.ground[:20] = 0.5                                                # uncertain cells are more informative
    low = LayeredBeliefMap(20, 20, c.belief)
    assert bm.mutual_information(idx, np.full(20, 0.9), om) > 3 * low.mutual_information(idx, np.full(20, 0.9), om)
