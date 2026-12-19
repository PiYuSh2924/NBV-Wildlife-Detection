"""Drone-side detection-to-track association (no ground truth)."""
from __future__ import annotations
import numpy as np


class TrackManager:
    def __init__(self, radius=2.5):
        self.radius = float(radius)
        self.positions: list[np.ndarray] = []
        self.counts: list[int] = []
        self.first_step: list[int] = []

    def update(self, detections, step):
        for d in detections:
            p = np.asarray(d.estimated_ground_position, float)
            if self.positions:
                dist = [np.linalg.norm(t[:2] - p[:2]) for t in self.positions]
                k = int(np.argmin(dist))
                if dist[k] <= self.radius:
                    n = self.counts[k]
                    self.positions[k] = (self.positions[k] * n + p) / (n + 1)
                    self.counts[k] = n + 1
                    continue
            self.positions.append(p.copy()); self.counts.append(1); self.first_step.append(step)
