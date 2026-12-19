# Method

How the drone maps, believes and decides, and how it is scored. Every number below is set in [`config.py`](../src/nbv_wildlife/config.py).

## Who knows what

```
world.py (trees, animals)
   │
sensors.py ── photo ──► camera_perception.py ── detections ──┐
   │                                                         ▼
   └──────── LiDAR scan ──► occupancy.py ── sight lines ──► belief_map.py ──► planners.py ──► next view
world.py ──► evaluation.py (score only, never read by the drone)
```

`tests/test_ground_truth_isolation.py` fails if a drone-side module imports ground truth, loads it at run time, or holds an object through which it can be reached.

## What the camera could see

A ground cell `c` (1 m) is in view if it lies inside the camera frustum and within 60 m. Its line-of-sight probability comes from the drone's own LiDAR map:

```
v(c) = 0                  if a mapped obstacle blocks the line of sight
v(c) = exp(-0.05 · u)     otherwise, where u is the metres of unmapped space on the way
```

## Updating the belief

Each cell holds a probability `p` that an animal is there, starting at 0.03. The detector fires on an occupied cell with probability `pd = 0.926 · v`, and on an empty one with probability `f = 0.01`. After a photo without a detection at the cell:

```
p' = p(1 - pd) / (p(1 - pd) + 1 - p)
```

If `v = 0` then `p' = p`, so hidden ground is never marked empty. A detection raises `p` around its estimated position, weighted by a Gaussian of 1 m.

`pd` was measured on separate training forests (seeds 1 to 4): 48 of 48 visible animals detected, and 0.926 is the lower end of the 95% interval.

## Choosing the next view

Candidates are positions on a local 8 m grid and a coarse 20 m grid, at 14 m and 24 m, with the camera straight down or tilted in four directions. A path that passes within 1.5 m of a mapped obstacle is ruled out. The rest are scored:

```
J = 1.0·IG + 0.5·EDET + 0.15·GEO - 0.15·TRAVEL - 0.30·RISK
```

| Term | Meaning |
| --- | --- |
| IG | Expected drop in uncertainty: mutual information between the cells in view and the detector's answer |
| EDET | Expected number of detections |
| GEO | Ground that would be seen well for the first time |
| TRAVEL | Distance to the view |
| RISK | Obstacles within 3 m of the path, plus 0.3 × the share of unmapped space |

Gain and distance terms are divided by the largest value among the candidates.

## The planners

| Name in the viewer | `--method` | Picks |
| --- | --- | --- |
| Belief-driven | `proposed_nbv` | Highest `J` |
| Belief, ignoring found | `proposed_nbv_suppress` | Highest `J`, leaving out cells within 3 m of a known animal |
| Coverage | `geometry_nbv` | Most new ground, minus travel and risk |
| Visibility | `visibility_nbv` | Ground seen worst so far, minus travel and risk |
| Fixed grid | `grid` | 6 × 5 points, camera down |
| Lawnmower | `lawnmower` | Strips with 20% overlap, camera down. The route is complete after 20 photos |
| Random | `random` | Any safe candidate |

To add one, give it a `choose(PlannerInput)` method that returns a pose, then register it in `simulation.py` and `config.py`. It gets the same candidates, safety rules and budget as the others.

## Scoring

- **Recall:** animals matched one-to-one to the drone's tracks within 3 m, divided by 16.
- **Walking animals** leave the place where they were seen, so each counts as found if a detection matched its position at that moment. Tracks beyond that number count as false or repeated.
- **Coverage:** share of ground cells that had a clear line of sight to the camera at least once, by ray casting.
- **Collision:** any point of a flight leg closer than 0.6 m to a real tree.
- **Intervals** are 95% bootstrap intervals over forests. Comparisons are paired, because every planner flies the same forests.
