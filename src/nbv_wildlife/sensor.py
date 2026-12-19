"""Public sensor entry points for the perception-driven simulation.

The former ground-truth-assisted sensor is retained separately as
sensor_oracle_legacy.py for historical experiments only.
"""
from nbv_wildlife.sensor_pipeline import RGBSceneCamera, Mid360ReferenceLidar

__all__ = ["RGBSceneCamera", "Mid360ReferenceLidar"]
