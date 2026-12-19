"""Layered probabilistic wildlife-presence belief map.

State: per-cell, per-layer presence probability p (independent Bernoulli cells).
Layer 0 is the ground plane; extra layers (shrub / canopy) are supported by the
array shape (L, N) but only layer 0 is populated by the current perception.

Detector model (per cell c, frame):
  P(detect at c | occupied) = pd_c + (1 - pd_c) * fa,  pd_c = p_detect * v_c * w_c
  P(detect at c | empty)    = fa                        (false-alarm rate)  [ASSUMPTIONS]
(v_c: line-of-sight probability, w_c: localisation kernel.) With v_c = 0 an
occupied and an empty cell are indistinguishable, so occluded cells carry no
information and their belief does not change.
Bayes' rule gives the exact update below for each hypothesis pair, which is an
independence approximation across cells (documented limitation).
"""
from __future__ import annotations

import numpy as np

from nbv_wildlife.config import BeliefConfig
from nbv_wildlife.observation_model import ObservationModel


def h2(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


class LayeredBeliefMap:
    def __init__(self, width, depth, cfg: BeliefConfig):
        self.cfg = cfg
        cs = cfg.cell_size_m
        self.xs = np.arange(-width / 2 + cs / 2, width / 2, cs)
        self.ys = np.arange(-depth / 2 + cs / 2, depth / 2, cs)
        xx, yy = np.meshgrid(self.xs, self.ys)
        self.layer_heights = tuple(cfg.height_layers)
        self.xy = np.column_stack([xx.ravel(), yy.ravel()])
        self.centers = np.column_stack([self.xy, np.full(len(self.xy), self.layer_heights[0])])  # layer 0
        n = len(self.xy)
        self.p = np.full((len(self.layer_heights), n), cfg.prior)
        self.view_weight = np.zeros(n)     # accumulated visibility mass (>=0)
        self.n_views = np.zeros(n, int)
        self.n_det = np.zeros(n, int)
        self.ever_covered = np.zeros(n, bool)  # v >= 0.5 at least once

    @property
    def ground(self):
        return self.p[0]

    def mean_entropy(self):
        return float(h2(self.ground).mean())

    def total_entropy_bits(self):
        return float(h2(self.ground).sum())

    def expected_animals(self):
        return float(self.ground.sum())  # sum of cell probabilities (not a normalised density)

    # -- Bayesian frame update --------------------------------------------
    def update(self, idx, v, detections, model: ObservationModel):
        c = self.cfg
        p = self.ground
        pd = model.p_detect(v)
        # cells inside the detection kernel get the positive update
        w_full = np.zeros(len(p))
        for d in detections:
            e = np.asarray(d.estimated_ground_position, float)[:2]
            d2 = np.sum((self.xy - e) ** 2, axis=1)
            w_full = np.maximum(w_full, np.exp(-0.5 * d2 / c.loc_sigma_m ** 2))
        pos = w_full >= 0.05
        # -- negative evidence (observed, no detection at this cell)
        neg_mask = np.zeros(len(p), bool)
        neg_mask[idx] = True
        neg_mask &= ~pos
        pd_full = np.zeros(len(p))
        pd_full[idx] = pd
        fa = c.p_false_alarm
        pn = p[neg_mask]; q = pd_full[neg_mask]
        num = pn * (1 - q) * (1 - fa)
        p[neg_mask] = num / (num + (1 - pn) * (1 - fa))
        # -- positive evidence
        if pos.any():
            v_full = np.zeros(len(p)); v_full[idx] = v
            v_eff = np.maximum(v_full[pos], c.min_detection_visibility)
            pdc = np.clip(c.p_detect * v_eff * w_full[pos], 1e-6, 1.0)
            pp = p[pos]
            l_occ = pdc + (1 - pdc) * fa
            p[pos] = pp * l_occ / (pp * l_occ + (1 - pp) * fa)
            self.n_det[pos] += 1
        np.clip(p, 1e-5, 1 - 1e-5, out=p)
        self.view_weight[idx] += v
        self.n_views[idx[v > 0.05]] += 1
        self.ever_covered[idx[v >= 0.5]] = True

    # -- planning surrogates ----------------------------------------------
    def explained_mask(self, track_xy, radius):
        """Cells within `radius` of a drone-side track (already-discovered animals)."""
        m = np.zeros(len(self.xy), bool)
        if radius <= 0:
            return m
        for t in track_xy:
            m |= np.sum((self.xy - np.asarray(t, float)[:2]) ** 2, axis=1) <= radius ** 2
        return m

    def mutual_information(self, idx, v, model: ObservationModel, weights=None):
        """I(cell state ; binary detector outcome) summed over cells in view.
        Binary surrogate: y=1 w.p. pd+(1-pd)*fa if occupied, fa if empty."""
        p = self.ground[idx]
        pd = model.p_detect(v)
        fa = self.cfg.p_false_alarm
        l_occ = pd + (1 - pd) * fa
        p_y1 = p * l_occ + (1 - p) * fa
        p1 = p * l_occ / np.maximum(p_y1, 1e-12)
        p0 = p * (1 - l_occ) / np.maximum(1 - p_y1, 1e-12)
        mi = h2(p) - (p_y1 * h2(p1) + (1 - p_y1) * h2(p0))
        mi = np.maximum(mi, 0)
        return float((mi if weights is None else mi * weights).sum())

    def expected_detections(self, idx, v, model, weights=None):
        e = self.ground[idx] * model.p_detect(v)
        return float((e if weights is None else e * weights).sum())

    def new_coverage(self, idx, v):
        return float((v * (~self.ever_covered[idx])).sum())

    def residual_visibility(self, idx, v):
        return float((v * np.exp(-self.view_weight[idx])).sum())

    def snapshot(self):
        return self.ground.reshape(len(self.ys), len(self.xs)).copy()
