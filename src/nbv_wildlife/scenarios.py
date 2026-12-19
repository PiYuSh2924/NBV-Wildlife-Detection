"""Named test conditions. Each one changes the simulated world or the sensors, never the planners,
so a scenario asks: does the ranking of the policies survive this?"""
from __future__ import annotations

import copy

from nbv_wildlife.config import ExperimentConfig

# name -> (what it tests, {config section: {field: value}})
SCENARIOS = {
    "baseline": ("The published benchmark.", {}),
    "dense_forest": ("Twice the trees, plus shrubs at animal height.",
                     {"world": {"trees_per_hectare": 900.0}, "realism": {"shrubs_per_hectare": 500.0}}),
    "herds": ("The same 16 animals in herds of four.", {"realism": {"herd_size": 4}}),
    "walking": ("Animals walk at 0.5 m/s between rests.", {"realism": {"walk_speed_mps": 0.5}}),
    "weak_detector": ("Small or half-hidden animals are often missed, and one image in ten has a false alarm.",
                      {"realism": {"half_detection_area_px": 60.0, "false_alarms_per_image": 0.1}}),
    "noisy_sensors": ("LiDAR range noise and lost returns, and a drone that is off by about half a metre.",
                      {"sensor": {"lidar_range_noise_sigma_m": 0.05},
                       "realism": {"lidar_dropout": 0.1, "position_error_m": 0.5}}),
    "short_battery": ("350 m of flight, whatever the number of images.", {"realism": {"max_flight_m": 350.0}}),
    "everything": ("All of the above at once, with a 600 m battery.",
                   {"world": {"trees_per_hectare": 900.0}, "sensor": {"lidar_range_noise_sigma_m": 0.05},
                    "realism": {"shrubs_per_hectare": 500.0, "herd_size": 4, "walk_speed_mps": 0.5,
                                "half_detection_area_px": 60.0, "false_alarms_per_image": 0.1,
                                "lidar_dropout": 0.1, "position_error_m": 0.5, "max_flight_m": 600.0}}),
}


def apply_scenario(cfg: ExperimentConfig, name: str) -> ExperimentConfig:
    if name not in SCENARIOS:
        raise ValueError(f"unknown scenario {name!r}; choose from {', '.join(SCENARIOS)}")
    out = copy.deepcopy(cfg)
    for section, values in SCENARIOS[name][1].items():
        for key, value in values.items():
            setattr(getattr(out, section), key, value)
    out.realism.scenario = name
    return out
