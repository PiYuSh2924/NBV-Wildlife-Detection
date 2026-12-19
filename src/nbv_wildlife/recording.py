"""Turns a run into data the web viewer can show. Used by experiments/export_viewer.py (files for the
website) and experiments/live_viewer.py (streamed while the simulation runs). Display only: it reads
the drone, the evaluator and the world, and returns nothing to any of them."""
from __future__ import annotations

import base64

import cv2
import numpy as np

from nbv_wildlife.occupancy import OCC

FRAME_SIZE = (240, 180)


def _r(values, digits=2):
    return [round(float(v), digits) for v in values]


def animals_payload(world):
    return [dict(id=a.animal_id, species=a.species, at=_r(a.center), size=_r(a.dimensions), yaw=round(a.yaw, 3))
            for a in world.animals]


def world_payload(world, cfg):
    start = world.start_pose()
    return dict(
        width=cfg.world.width, depth=cfg.world.depth, scenario=cfg.realism.scenario, seed=world.forest_seed,
        observations=cfg.observations, hfov=cfg.sensor.hfov_deg, aspect=cfg.sensor.image_width / cfg.sensor.image_height,
        image=[cfg.sensor.image_width, cfg.sensor.image_height], min_blob_area_px=cfg.sensor.min_blob_area_px,
        voxel=cfg.belief.voxel_m, voxel_origin=[-cfg.world.width / 2 - 4.0, -cfg.world.depth / 2 - 4.0, 0.0],
        prior=cfg.belief.prior, altitudes=list(cfg.planner.altitudes_m), max_flight_m=cfg.realism.max_flight_m,
        start=_r(start.position), moving=world.moving,
        trees=[[*_r(t[:6]), *_r(t[6])] for t in world.forest.trees],
        shrubs=[_r(s) for s in world.shrubs], animals=animals_payload(world))


def encode_belief(p):
    """Probability to one byte. The cube root keeps detail near zero, where 'never seen' (0.03)
    and 'seen and empty' have to stay distinguishable."""
    return np.round(255 * np.cbrt(np.clip(p, 0, 1))).astype(np.uint8)


class Recorder:
    """Pass `recorder.step` to run_episode(on_step=...)."""

    def __init__(self, world, on_payload):
        self.world, self.on_payload = world, on_payload
        self._mapped = None

    def step(self, sim, obs, oracle, row):
        h, w = obs.image.shape[:2]
        occupied = sim.occ.grid == OCC
        new = occupied if self._mapped is None else occupied & ~self._mapped
        self._mapped = occupied
        p, q = obs.pose, obs.actual_pose
        payload = dict(
            at=_r(q.position), believed=_r(p.position), yaw=round(float(p.yaw), 4), pitch=round(float(p.pitch), 4),
            boxes=[[round(b[0] / w, 4), round(b[1] / h, 4), round(b[2] / w, 4), round(b[3] / h, 4)]
                   for b in (d.bbox_xyxy for d in obs.detections)],
            tracks=[_r(t[:2]) for t in sim.tracks.positions],
            found=sorted(int(i) for i in (oracle.found if self.world.moving else
                                          oracle.match(sim.tracks.positions, oracle.cfg.evaluation.match_radius_m)["matched"])),
            tp=row["tp"], fp=row["fp"], coverage=round(row["true_coverage"], 4), distance=round(row["distance_m"], 1),
            bits=round(row["belief_total_entropy_bits"], 1), collisions=row["collisions"],
            gain=None if np.isnan(row.get("plan_info_gain_bits", np.nan)) else round(row["plan_info_gain_bits"], 1),
            considered=int(row.get("plan_n_candidates", 0)),
            candidates=[[*_r(c.pose.position, 1), round(float(c.score), 3)] for c in sim.policy.last_candidates[:8]],
            voxels=base64.b64encode(np.argwhere(new).astype(np.uint8).tobytes()).decode(),
        )
        if self.world.moving:
            payload["animals"] = [[*_r(a.center[:2]), round(a.yaw, 2)] for a in self.world.animals]
        frame = cv2.resize(obs.image, FRAME_SIZE, interpolation=cv2.INTER_AREA)
        self.on_payload(payload, frame, encode_belief(sim.belief.snapshot()))


def webp(rgb, quality=60):
    """Quality above 100 means lossless."""
    a = np.asarray(rgb)
    ok, data = cv2.imencode(".webp", a[:, :, ::-1] if a.ndim == 3 else a, [cv2.IMWRITE_WEBP_QUALITY, quality])
    if not ok:
        raise RuntimeError("could not encode image")
    return data.tobytes()


def contact_sheet(images, columns=6):
    """Equal-sized images laid out row by row in one picture."""
    h, w = images[0].shape[:2]
    rows = -(-len(images) // columns)
    sheet = np.zeros((rows * h, columns * w, *images[0].shape[2:]), np.uint8)
    for i, im in enumerate(images):
        y, x = divmod(i, columns)
        sheet[y * h:(y + 1) * h, x * w:(x + 1) * w] = im
    return sheet
