# NBV for Wildlife Detection

M.Tech research simulation: can **visibility/belief-driven Next-Best-View (NBV) planning** help an autonomous UAV find
more animals under forest canopy than coverage-based or fixed-route search? One drone, one RGB camera, one LiDAR,
a procedural 3-D forest, a probabilistic belief map, six compared policies and a ground-truth-isolated evaluator.

> **Read first:** `docs/NOVELTY_AND_LIMITS.md` (what may and may not be claimed), `ASSUMPTIONS_REGISTER.md`
> (every synthetic assumption), `docs/METHODOLOGY.md` (equations), `docs/EXPERIMENTAL_PROTOCOL.md`.
> The detector is a **synthetic colour-blob proxy** and the sensors are **simplified models**: results say nothing about
> real wildlife detection performance.

## Setup (Windows / Linux, Python 3.11, Open3D 0.20)
```
python -m venv .venv && .venv\Scripts\activate          # Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests                                # 28 tests, ~20 s, headless
```
Tested configuration: `requirements-lock.txt` (the full test-suite and benchmark were executed in a headless Linux
sandbox with Python 3.12; the Open3D **GUI** could not be run there — see Limitations).

## Run
| Task | Command |
|---|---|
| Interactive 3-D simulation (GUI) | `python experiments/run_interactive_simulation.py` |
| Same, other policy | `... --method lawnmower` (also `random`, `grid`, `geometry_nbv`, `visibility_nbv`, `proposed_nbv`) |
| Logic check without a window | `python experiments/run_interactive_simulation.py --dry-run 5` |
| Calibrate the proxy detector (training seeds) | `python experiments/calibrate_detector.py --seeds 4 --observations 20` |
| Benchmark (10 seeds × 6 policies × 30 observations) | `python experiments/run_benchmarks.py --seeds 10 --observations 30 --calibration configs/calibration.json --name main --workers 2` |
| Quick smoke benchmark | `python experiments/run_benchmarks.py --quick` |
| Figures + statistics | `python experiments/make_report.py results/benchmarks/<run>/ --sensor-samples` |

### Viewer controls
`SPACE` start/pause · `N` one step · `R` reset · `+`/`-` speed · `G` ground-truth animals · `L` LiDAR · `B` belief map ·
`V` candidate viewpoints · `C` camera field of view · `ESC` exit. The HUD shows step, pose, heading, next viewpoint,
detections, NBV score, information gain, belief uncertainty, budget, distance; lines marked EVALUATOR use ground truth for
display only.

## Main result (read `docs/RESULTS.md`)
On 10 held-out seeds the belief-driven planner did **not** beat coverage-based NBV (recall 0.77 vs 0.90); all adaptive NBV methods beat fixed routes.

## Results location
`results/benchmarks/<name>_<config-digest>/`: `config.json`, `manifest.json` (git commit, versions), `runs.csv`
(one row per method × seed), `steps.csv` (per observation), `observability.csv`, `trajectories/`, `belief_snapshots/`,
`worlds/`, `run.log`, then after `make_report.py`: `figures/` (png+pdf), `summary_table.csv`,
`paired_comparison.csv`, `summary.md`.

## Architecture (strict one-way information flow; enforced by tests)
`world.py` (ground truth) → `sensors.py` (RGB image, LiDAR scan only) → `camera_perception.py` (image → detections) +
`occupancy.py` (LiDAR map) → `belief_map.py` → `planners.py`. `evaluation.py` is the only consumer of ground truth for
metrics; `episode.py` runs one policy and `simulation.py` holds only drone-side state. Legacy oracle modules
(`visibility.py`, `wildlife_exploration.py`, `sensor_oracle_legacy.py`, `planner_perception.py`, `belief.py`, …) and
their outputs are preserved and clearly separate; v1 scripts are kept as `experiments/legacy_*.py`.

## Physically specified vs simulated
* **Published (Livox Mid-360):** 360° × 59° FOV (−7…+52°), 200 kpts/s, 10 Hz, 40 m @10 % / 70 m @80 % reflectivity. **Simulated:** regular az/el grid (not the proprietary scan), inverted mount, first-hit ray casting, no noise.
* **Reference (Basler ace 2 a2A2464-115g5cBAS):** 2448 × 2048, global shutter, 3.45 µm pixels. **Simulated:** 480 × 360 pinhole render, 60° horizontal FOV — a *placeholder*, since the real FOV depends on an unselected lens.
* Everything else (forest, animals, detector, detection probability, visibility hazard, planner weights) is synthetic — see the register.

## Limitations
See `docs/NOVELTY_AND_LIMITS.md`. The Open3D GUI viewer was ported to the new core but only its non-GUI logic could be exercised here (`--dry-run`); please run it once on your machine and report any window-side errors.
