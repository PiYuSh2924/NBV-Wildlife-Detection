# Finding animals under the trees

A drone has 30 photos to find 16 animals in a forest where tree crowns hide most of the ground. **Where should it look next?**

This project simulates that search and compares seven ways of choosing the next view, from a fixed lawnmower route to a planner that keeps a map of where animals might still be hiding.

[![Two planners searching the same forest side by side](web/preview.jpg)](https://piyush2924.github.io/NBV-Wildlife-Detection/)

**[Open the 3D viewer](https://piyush2924.github.io/NBV-Wildlife-Detection/)** to watch two planners search the same forest side by side, see the photos the drone took, or fly the drone yourself.

## What came out

Average share of the 16 animals found, over ten forests per row:

| Conditions | Lawnmower | Fixed grid | Belief-driven | Coverage |
| --- | ---: | ---: | ---: | ---: |
| Published benchmark | 0.54 | 0.67 | 0.77 | **0.90** |
| Dense forest | 0.21 | 0.29 | **0.39** | 0.38 |
| Herds | 0.51 | 0.57 | 0.80 | **0.81** |
| Walking animals | 0.56 | 0.68 | 0.73 | **0.87** |
| Weak detector | 0.42 | 0.49 | 0.59 | **0.71** |
| Noisy sensors | 0.55 | 0.67 | 0.76 | **0.82** |
| Short battery (350 m) | 0.54 | **0.60** | 0.56 | 0.55 |
| Everything at once | 0.19 | 0.19 | **0.20** | 0.13 |

- **Choosing each view from what the drone has seen so far usually pays off.** The coverage planner, which goes wherever it will see the most new ground, beats the fixed grid in six of the eight conditions.
- **The advantage costs flight distance.** The coverage planner flies 869 m against the grid's 454 m. Limit every drone to 350 m and no planner has a clear lead.
- **The belief-driven planner, the one this project set out to test, does not beat plain coverage** on the published benchmark. It draws level in dense forest and with herds. It is ahead only when everything goes wrong at once, and there it finds just a fifth of the animals, about the same as the fixed grid.

All seven planners, confidence intervals, precision and distances are in [docs/RESULTS.md](docs/RESULTS.md).

> Everything here is simulated, and the detector looks for magenta-painted animals. The results compare planning strategies. They say nothing about recognising real wildlife.

## How it works

1. **Look.** The drone renders a photo and a LiDAR scan. The detector only gets the photo.
2. **Map.** LiDAR returns build a 3D map of trunks and crowns, so the drone knows which ground its photo could not see.
3. **Update.** Ground it saw clearly becomes less likely to hold an animal. Ground behind a tree stays unknown and never counts as empty.
4. **Choose.** It scores several hundred safe views by what they should reveal, minus distance and risk, and flies to the best.

The planners cannot see where the animals are. A separate evaluator keeps the score, and tests fail if any planning code can reach the answers. The equations are in [docs/METHOD.md](docs/METHOD.md), and everything taken for granted is in [docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md).

## Run it

Needs Python 3.11.

```bash
pip install -r requirements.txt
python experiments/live_viewer.py        # the same viewer, simulating any forest you ask for
python -m pytest -q                      # about a minute and a half
```

On Linux, Open3D also needs `libegl1`, `libgl1` and `libgomp1`.

| To do this | Run this |
| --- | --- |
| Benchmark one condition | `python experiments/run_benchmarks.py --scenario herds --seeds 10 --observations 30 --calibration configs/calibration.json --name herds --workers 4` |
| Rebuild the results page | `python experiments/compare_scenarios.py` |
| Re-record the website's flights | `python experiments/export_viewer.py` |
| Step through one flight on the desktop | `python experiments/run_interactive_simulation.py` |

The **Benchmark** workflow in the Actions tab reruns all eight conditions without installing anything. Results do not depend on the machine: Windows and Linux runs of the published benchmark gave the same 70 flight paths, and a test replays part of it on every push.

## Try your own planner

Write a class with a `choose(PlannerInput)` method that returns the next pose, and register it in `simulation.py` and `config.py`. It gets the same candidate views, safety rules and photo budget as the others, and runs in every test condition.

```
src/nbv_wildlife/   simulation, sensors, mapping, belief, planners, evaluator
experiments/        benchmarks, recording, viewers
results/            every run behind the tables
web/                the 3D viewer, plain JavaScript and three.js
tests/
```
