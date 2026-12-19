from __future__ import annotations
import numpy as np


def binary_entropy(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1.0 - 1e-9)
    return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))


class GroundBeliefMap:
    """
    2D ground-plane target-existence belief. The map stores only sensor-derived
    evidence and geometric observability; it never stores hidden animal poses.
    """
    def __init__(self, width=30.0, depth=30.0, cell_size=1.0, prior=0.03):
        self.width, self.depth, self.cell_size = float(width), float(depth), float(cell_size)
        self.xs = np.arange(-width/2 + cell_size/2, width/2, cell_size)
        self.ys = np.arange(-depth/2 + cell_size/2, depth/2, cell_size)
        xx, yy = np.meshgrid(self.xs, self.ys)
        self.centers = np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, 0.08)])
        self.probability = np.full(len(self.centers), float(prior), dtype=float)
        self.ever_observed = np.zeros(len(self.centers), dtype=bool)
        self.last_observable = np.zeros(len(self.centers), dtype=bool)
        self.prior = float(prior)

    def update(self, observable_mask, detections, detection_probability=0.72,
               localization_sigma_m=1.0):
        observable = np.asarray(observable_mask, dtype=bool)
        if observable.shape != self.probability.shape:
            raise ValueError("Observable mask has wrong shape")
        # Negative evidence only applies to cells genuinely visible to the camera.
        p = self.probability[observable]
        pd = float(detection_probability)
        self.probability[observable] = (p * (1.0 - pd)) / np.maximum(1e-9, 1.0 - p * pd)
        self.ever_observed |= observable
        self.last_observable = observable.copy()
        for detection in detections:
            estimate = np.asarray(detection.estimated_ground_position, dtype=float)
            d2 = np.sum((self.centers[:, :2] - estimate[:2])**2, axis=1)
            likelihood = np.exp(-0.5 * d2 / max(localization_sigma_m**2, 1e-6))
            # Positive evidence raises belief near the image-derived estimate.
            strength = float(np.clip(detection.confidence, 0.4, 0.95))
            self.probability = 1.0 - (1.0 - self.probability) * (1.0 - strength * likelihood)
        self.probability = np.clip(self.probability, 1e-5, 0.999)

    def entropy(self):
        return binary_entropy(self.probability)

    def heatmap_values(self):
        return self.probability.reshape(len(self.ys), len(self.xs))
