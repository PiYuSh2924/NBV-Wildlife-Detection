import numpy as np
from dataclasses import dataclass


@dataclass
class CameraPose:
    """A camera pose in world coordinates."""
    position: np.ndarray
    yaw: float
    pitch: float
    roll: float = 0.0
