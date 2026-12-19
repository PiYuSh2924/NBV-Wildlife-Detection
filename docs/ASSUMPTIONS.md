# Assumptions

Everything the simulation takes for granted. Replace or calibrate these before claiming anything about real forests. IDs follow the project report.

## Published benchmark

| ID | What | Value | What would replace it |
| --- | --- | --- | --- |
| A01 | Forest | Procedural trees, 450 per hectare, flat 80 × 80 m | Surveyed terrain, species and canopy |
| A03 | Animals | 16, uniformly random, at least 4 m apart | Habitat models or surveyed positions |
| A04 | Camera | 480 × 360 render, 60° field of view, no distortion | A chosen lens and its calibration |
| A06 | Detector | Finds one saturated colour, at least 12 pixels | A detector trained on real images |
| A10 | LiDAR | Livox Mid-360 envelope, mounted upside down, regular scan pattern, 40 m, no noise | Real scan pattern and noise measurements |
| A11b | Unmapped space | Hides ground at 0.05 per metre | Point clouds with known obstacles |
| A12 | Belief map | 1 m cells, prior 0.03, ground level only | An ecological prior, more height layers |
| A13 | Detection model | 0.926 when visible, 0.01 false alarms per cell | A function of distance, size, light and species |
| A14 | Position of a detection | Gaussian error of 1 m | Pose, calibration and terrain errors |
| A16 | Flight | Straight lines, exact position, no wind | Flight dynamics and weather |
| A17 | Planner weights | 1.0, 0.5, 0.15, 0.15, 0.30, not tuned | Sensitivity analysis on training forests |
| A23 | Cells | Independent of each other | Spatial correlation |
| A24 | "Visible" | At least 25% of the body in view | Annotators' definitions |

## Test conditions

These values were chosen to put stress on the planners. None of them is a measurement. They are defined in [`scenarios.py`](../src/nbv_wildlife/scenarios.py).

| Condition | What changes |
| --- | --- |
| Dense forest | 900 trees per hectare, and 500 shrubs per hectare between 0.5 and 1.5 m tall |
| Herds | Groups of four within 9 m of each other |
| Walking animals | 0.5 m/s between rests of 15 s on average, staying within 12 m of where they started |
| Weak detector | An animal covering 60 pixels is detected half of the time. One false alarm per ten photos on average |
| Noisy sensors | 5 cm LiDAR range noise, 10% of returns lost, position off by 0.5 m per axis |
| Short battery | 350 m of flight. The planners are not told, so none of them plans around it |
| Everything at once | All of the above, with 600 m of flight |

The belief model keeps the published calibration in every condition. With a weak detector it is therefore overconfident, as a drone would be if its detector did worse in the field than in the lab.
