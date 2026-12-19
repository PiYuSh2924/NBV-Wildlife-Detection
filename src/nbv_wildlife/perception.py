
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from nbv_wildlife.viewpoints import CameraPose


@dataclass(frozen=True)
class WildlifeDetection:
    """
    Information produced by a wildlife detector.

    This represents an estimate, not ground truth.
    """
    estimated_position: np.ndarray
    confidence: float
    class_name: str = "wildlife"

    def __post_init__(self):
        position = np.asarray(
            self.estimated_position, dtype=float
        )

        if position.shape != (3,):
            raise ValueError(
                "estimated_position must have shape (3,)"
            )

        if not np.all(np.isfinite(position)):
            raise ValueError(
                "estimated_position must contain finite values"
            )

        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(
                "confidence must be between 0 and 1"
            )

        object.__setattr__(
            self, "estimated_position", position.copy()
        )


@dataclass(frozen=True)
class CameraObservation:
    """
    Information available to the drone after a camera capture.

    It deliberately contains no target objects, target IDs,
    hidden animal positions, or ground-truth surface samples.
    """
    frame_index: int
    pose: CameraPose
    detections: tuple[WildlifeDetection, ...]
    searched_cell_indices: np.ndarray

    def __post_init__(self):
        if self.frame_index < 0:
            raise ValueError("frame_index cannot be negative")

        indices = np.asarray(
            self.searched_cell_indices, dtype=int
        )

        if np.any(indices < 0):
            raise ValueError(
                "searched_cell_indices cannot be negative"
            )

        object.__setattr__(
            self, "searched_cell_indices", indices.copy()
        )
        object.__setattr__(
            self, "detections", tuple(self.detections)
        )
