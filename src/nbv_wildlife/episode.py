"""One benchmark episode: simulation + evaluator, with strict one-way data flow."""
from __future__ import annotations

import time
import numpy as np

from nbv_wildlife.config import ExperimentConfig
from nbv_wildlife.evaluation import EvaluationOracle
from nbv_wildlife.simulation import DroneSimulation


def _first(vals, thr):
    for i, v in enumerate(vals):
        if v >= thr:
            return i
    return float("nan")


def run_episode(world, cfg: ExperimentConfig, method: str, seed: int, snapshot_steps=(), on_step=None):
    """`on_step(sim, obs, oracle, row)` is called after every observation, for recording or display."""
    world.set_time(0.0)
    clock = 0.0
    sim = DroneSimulation(world, cfg, method, seed)
    oracle = EvaluationOracle(world, cfg)
    ec = cfg.evaluation
    hist, obs_rows, snaps = [], [], {}
    t_start = time.time()
    h_initial = sim.belief.mean_entropy()
    for k in range(cfg.observations):
        obs = sim.observe()
        if k:
            oracle.check_path(flown_from, obs.actual_pose.position)
        flown_from = obs.actual_pose.position
        oracle.sync()
        frac, infov = oracle.update_visibility(obs.actual_pose)
        cov = oracle.update_coverage(obs.actual_pose, sim.belief.centers)
        oracle.credit(obs.detections, ec.match_radius_m)
        # observability-model validity rows (evaluator-only)
        v_full = np.zeros(len(sim.belief.centers)); v_full[obs.cell_idx] = obs.cell_v
        for a in world.animals:
            if not infov[a.animal_id]:
                continue
            ci = int(np.argmin(np.linalg.norm(sim.belief.xy - a.center[:2], axis=1)))
            det_here = any(np.linalg.norm(np.asarray(d.estimated_ground_position)[:2] - a.center[:2]) <= ec.match_radius_m
                           for d in obs.detections)
            obs_rows.append(dict(method=method, seed=seed, step=k, animal_id=a.animal_id,
                                 v_pred=float(v_full[ci]), true_visible_frac=float(frac[a.animal_id]),
                                 detected=int(det_here)))
        m = oracle.score(sim.tracks.positions, ec.match_radius_m)
        n_vis = len(oracle.ever_visible)
        matched_visible = len(set(m["matched"]) & oracle.ever_visible)
        row = dict(method=method, seed=seed, step=k, n_obs=k + 1,
                   detections_in_frame=len(obs.detections), n_tracks=len(sim.tracks.positions),
                   tp=m["tp"], fp=m["fp"], fn=m["fn"], precision=m["precision"], recall=m["recall"],
                   n_visible_ever=n_vis, recall_visible=(matched_visible / n_vis) if n_vis else float("nan"),
                   true_coverage=cov, belief_mean_entropy=sim.belief.mean_entropy(),
                   belief_total_entropy_bits=sim.belief.total_entropy_bits(),
                   entropy_drop_bits=obs.entropy_drop_bits, expected_animals=sim.belief.expected_animals(),
                   map_known_fraction=sim.occ.known_fraction(), distance_m=sim.distance,
                   collisions=oracle.collisions, lidar_hits=obs.n_lidar_hits,
                   x=float(sim.pose.position[0]), y=float(sim.pose.position[1]), z=float(sim.pose.position[2]),
                   yaw=float(sim.pose.yaw), pitch=float(sim.pose.pitch))
        for r in ec.match_radius_sweep_m:
            row[f"recall_r{r:g}"] = oracle.score(sim.tracks.positions, r)["recall"]
        if k in snapshot_steps:
            snaps[k] = sim.belief.snapshot()
        if k == cfg.observations - 1:
            hist.append(row)
            if on_step:
                on_step(sim, obs, oracle, row)
            break
        t0 = time.time()
        nxt, info = sim.plan()
        row.update({f"plan_{key}": val for key, val in info.items()})
        row["plan_seconds"] = time.time() - t0
        hist.append(row)
        if on_step:
            on_step(sim, obs, oracle, row)
        if nxt is None or not sim.can_reach(nxt):
            break
        row_next_d = sim.move_to(nxt)
        row["next_leg_m"] = row_next_d
        clock += cfg.realism.seconds_per_observation + row_next_d / cfg.planner.speed_mps
        world.set_time(clock)
    last = hist[-1]
    recall_curve = [r["recall"] for r in hist]
    summary = dict(method=method, seed=seed, observations_used=len(hist), total_animals=len(world.animals),
                   tp=last["tp"], fp=last["fp"], fn=last["fn"], precision=last["precision"], recall=last["recall"],
                   recall_visible=last["recall_visible"], n_visible_ever=last["n_visible_ever"],
                   first_detection_step=_first([r["tp"] for r in hist], 1),
                   steps_to_50pct_recall=_first(recall_curve, 0.5), steps_to_80pct_recall=_first(recall_curve, 0.8),
                   distance_m=last["distance_m"], collisions=last["collisions"],
                   min_clearance_m=oracle.min_clearance, true_coverage=last["true_coverage"],
                   belief_entropy_reduction_bits=hist[0]["belief_total_entropy_bits"] + hist[0]["entropy_drop_bits"] - last["belief_total_entropy_bits"],
                   belief_mean_entropy_final=last["belief_mean_entropy"],
                   tp_per_100m=(last["tp"] / last["distance_m"] * 100) if last["distance_m"] > 0 else float("nan"),
                   recall_per_observation=last["recall"] / len(hist),
                   mean_plan_seconds=float(np.nanmean([r.get("plan_seconds", np.nan) for r in hist])) if len(hist) > 1 else 0.0,
                   wall_seconds=time.time() - t_start,
                   **{f"recall_r{r:g}": last[f"recall_r{r:g}"] for r in ec.match_radius_sweep_m})
    return dict(summary=summary, history=hist, observability=obs_rows, snapshots=snaps,
                trajectory=[p.tolist() for p in sim.path], tracks=[p.tolist() for p in sim.tracks.positions])
