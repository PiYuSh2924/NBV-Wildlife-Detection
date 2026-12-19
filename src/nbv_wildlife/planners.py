"""Viewpoint selection policies.

Planners receive a `PlannerInput` containing ONLY drone-side knowledge: belief
map, LiDAR occupancy map, observation model, current pose and constraints.
This module must not import world / targets / environment / sensors
(enforced by tests). All adaptive policies share one candidate generator and
one cost/safety model; they differ only in the information term.

Objective for a candidate view v (terms are normalised by their maximum over
the candidate set so weights are dimensionless):
    J(v) = w_ig*IG(v) + w_det*EDET(v) + w_geo*GEO(v) - w_travel*TRAVEL(v) - w_risk*RISK(v)
  IG     mutual information between each in-view cell's presence and the
         binary detector outcome (expected entropy reduction, bits).
  EDET   expected number of detections: sum_c p_c * pd_c  (exploitation).
  GEO    newly covered ground mass: sum_c v_c [cell not yet covered].
  TRAVEL straight-line distance to v.
  RISK   map-based collision risk: soft-clearance occupied fraction along the
         path + unknown_path_weight * unmapped fraction.
Candidates whose path passes within `safety_margin_m` of a mapped obstacle are
infeasible (hard constraint).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from nbv_wildlife.config import PlannerConfig
from nbv_wildlife.viewpoints import CameraPose


@dataclass(frozen=True)
class PlannerInput:
    pose: CameraPose
    belief: object            # LayeredBeliefMap (drone-side)
    occupancy: object         # OccupancyMap (drone-side)
    model: object             # ObservationModel
    step: int
    bounds: tuple             # (xmin, xmax, ymin, ymax)
    cfg: PlannerConfig
    track_xy: tuple = ()      # drone-side track estimates (NOT ground truth)


@dataclass
class Candidate:
    pose: CameraPose
    travel: float
    risk: float
    terms: dict = field(default_factory=dict)
    score: float = 0.0


def _orientations(cfg: PlannerConfig):
    out = []
    for pitch in cfg.pitches_deg:
        if pitch <= -89.0:
            out.append((0.0, np.deg2rad(pitch)))
        else:
            out += [(np.deg2rad(y), np.deg2rad(pitch)) for y in cfg.oblique_yaws_deg]
    return out


def generate_candidates(inp: PlannerInput) -> list[Candidate]:
    cfg, cur = inp.cfg, inp.pose.position
    xmin, xmax, ymin, ymax = inp.bounds
    pts = {}
    def add(x, y):
        if xmin <= x <= xmax and ymin <= y <= ymax:
            pts[(round(x, 1), round(y, 1))] = (x, y)
    s, R = cfg.lattice_step_m, cfg.local_radius_m
    for dx in np.arange(-R, R + 1e-6, s):
        for dy in np.arange(-R, R + 1e-6, s):
            add(cur[0] + dx, cur[1] + dy)
    for x in np.arange(xmin, xmax + 1e-6, cfg.global_step_m):
        for y in np.arange(ymin, ymax + 1e-6, cfg.global_step_m):
            add(x, y)
    orients = _orientations(cfg)
    cands = []
    for (x, y) in pts.values():
        for alt in cfg.altitudes_m:
            p1 = np.array([x, y, alt])
            feasible, soft, unk = inp.occupancy.path_safety(cur, p1, cfg.safety_margin_m, cfg.soft_margin_m)
            if not feasible:
                continue
            risk = float(np.clip(soft + cfg.unknown_path_weight * unk, 0, 1))
            travel = float(np.linalg.norm(p1 - cur))
            for yaw, pitch in orients:
                cands.append(Candidate(CameraPose(p1.copy(), yaw, pitch), travel, risk))
    if not cands:
        # Boxed in by newly mapped obstacles: climb vertically to the highest allowed altitude
        # (the escape least likely to be blocked).
        top = np.array([cur[0], cur[1], max(cfg.altitudes_m)])
        if np.linalg.norm(top - cur) > 0.5:
            cands = [Candidate(CameraPose(top.copy(), yaw, pitch), float(np.linalg.norm(top - cur)), 1.0)
                     for yaw, pitch in orients]
    return cands


def _gain_terms(inp: PlannerInput, cand: Candidate, explained=None):
    b, m = inp.belief, inp.model
    idx, v = m.visibility(inp.occupancy, b.centers, cand.pose)
    if len(idx) == 0:
        return dict(ig=0.0, det=0.0, geo=0.0, res=0.0)
    w = None if explained is None else (~explained[idx]).astype(float)
    return dict(ig=b.mutual_information(idx, v, m, w), det=b.expected_detections(idx, v, m, w),
                geo=b.new_coverage(idx, v), res=b.residual_visibility(idx, v))


# objective weights per policy: which information terms are active
_POLICY_TERMS = {
    "proposed_nbv":   ("ig", "det", "geo"),
    "proposed_nbv_suppress": ("ig", "det", "geo"),   # ablation: suppress cells explained by drone-side tracks (rejected on training seeds)
    "geometry_nbv":   ("geo",),
    "visibility_nbv": ("res",),
}


class NBVPlanner:
    """Shared candidate generation, safety and cost; policy chooses the gain terms."""

    def __init__(self, policy: str):
        if policy not in _POLICY_TERMS:
            raise ValueError(f"unknown NBV policy {policy}")
        self.policy = policy
        self.last_candidates: list[Candidate] = []
        self.last_info: dict = {}

    def choose(self, inp: PlannerInput):
        cands = generate_candidates(inp)
        if not cands:
            return None
        cfg = inp.cfg
        explained = None
        if self.policy == "proposed_nbv_suppress" and cfg.suppress_found_radius_m > 0 and len(inp.track_xy):
            explained = inp.belief.explained_mask(inp.track_xy, cfg.suppress_found_radius_m)
        for c in cands:
            c.terms = _gain_terms(inp, c, explained)
        mx = {k: max(max(c.terms[k] for c in cands), 1e-12) for k in ("ig", "det", "geo", "res")}
        tmax = max(max(c.travel for c in cands), 1e-9)
        wts = {"proposed_nbv": dict(ig=cfg.w_ig, det=cfg.w_det, geo=cfg.w_geo, res=0.0),
               "proposed_nbv_suppress": dict(ig=cfg.w_ig, det=cfg.w_det, geo=cfg.w_geo, res=0.0),
               "geometry_nbv": dict(ig=0.0, det=0.0, geo=1.0, res=0.0),
               "visibility_nbv": dict(ig=0.0, det=0.0, geo=0.0, res=1.0)}[self.policy]
        for c in cands:
            gain = sum(wts[k] * c.terms[k] / mx[k] for k in wts)
            c.score = gain - cfg.w_travel * c.travel / tmax - cfg.w_risk * c.risk
        cands.sort(key=lambda c: c.score, reverse=True)
        best = cands[0]
        self.last_candidates = cands[:10]
        self.last_info = dict(score=best.score, n_candidates=len(cands),
                              info_gain_bits=best.terms["ig"], expected_det=best.terms["det"],
                              geo_gain=best.terms["geo"], travel=best.travel, risk=best.risk)
        if cfg.stop_if_gain_below > 0 and best.terms["ig"] < cfg.stop_if_gain_below:
            return None
        return best.pose


class RandomPolicy:
    """Uniformly random choice among the same feasible candidates."""
    def __init__(self, rng):
        self.rng = rng; self.last_candidates = []; self.last_info = {}

    def choose(self, inp: PlannerInput):
        cands = generate_candidates(inp)
        if not cands:
            return None
        c = cands[int(self.rng.integers(len(cands)))]
        self.last_info = dict(score=0.0, n_candidates=len(cands), info_gain_bits=float("nan"),
                              expected_det=float("nan"), geo_gain=float("nan"), travel=c.travel, risk=c.risk)
        return c.pose


class FixedRoutePolicy:
    """Non-adaptive route (lawnmower / grid). Ignores all observations."""
    def __init__(self, waypoints):
        self.waypoints = list(waypoints); self.i = 0; self.last_candidates = []; self.last_info = {}

    def choose(self, inp: PlannerInput):
        if self.i >= len(self.waypoints):
            return None
        p = self.waypoints[self.i]; self.i += 1
        self.last_info = dict(score=0.0, n_candidates=1, info_gain_bits=float("nan"),
                              expected_det=float("nan"), geo_gain=float("nan"),
                              travel=float(np.linalg.norm(p.position - inp.pose.position)), risk=float("nan"))
        return p


def lawnmower_route(width, depth, altitude, hfov_deg, vfov_rad, start_xy, overlap=0.2, margin=2.0):
    """Boustrophedon strips; swath/along-track spacing from the nadir footprint."""
    foot_x = 2 * altitude * np.tan(np.deg2rad(hfov_deg) / 2)     # across image x ~ world y at yaw=0? (see pose yaw)
    foot_y = 2 * altitude * np.tan(vfov_rad / 2)
    # pose yaw=0, pitch=-90: image up = +x, image right = -y  => footprint: x-extent=foot_y, y-extent=foot_x
    dx, dy = foot_y * (1 - overlap), foot_x * (1 - overlap)
    xs = np.arange(-width / 2 + margin, width / 2 - margin + 1e-6, dx)
    ys = np.arange(-depth / 2 + margin, depth / 2 - margin + 1e-6, dy)
    route = []
    for j, y in enumerate(ys):
        row = xs if j % 2 == 0 else xs[::-1]
        route += [CameraPose(np.array([x, y, altitude]), 0.0, -np.pi / 2) for x in row]
    return _order_from_start(route, start_xy)


def grid_route(width, depth, altitude, n_points, start_xy, margin=2.0):
    """Fixed k_x x k_y grid, visited by nearest-neighbour tour from the start."""
    kx = int(np.ceil(np.sqrt(n_points * width / depth))); ky = int(np.ceil(n_points / kx))
    xs = np.linspace(-width / 2 + margin, width / 2 - margin, kx)
    ys = np.linspace(-depth / 2 + margin, depth / 2 - margin, ky)
    pts = [CameraPose(np.array([x, y, altitude]), 0.0, -np.pi / 2) for x in xs for y in ys]
    remaining, tour, cur = pts[:], [], np.asarray(start_xy, float)
    while remaining:
        k = int(np.argmin([np.linalg.norm(p.position[:2] - cur) for p in remaining]))
        tour.append(remaining.pop(k)); cur = tour[-1].position[:2]
    return tour[:n_points]


def _order_from_start(route, start_xy):
    # rotate the serpentine so it starts nearest to the start corner
    d = [np.linalg.norm(p.position[:2] - np.asarray(start_xy)) for p in route]
    k = int(np.argmin(d))
    if k > len(route) // 2:
        route = route[::-1]
    return route
