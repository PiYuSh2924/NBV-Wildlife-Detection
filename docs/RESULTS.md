# Results

Written by `experiments/compare_scenarios.py` from the files in `results/benchmarks/`. Every row uses forests 2000 to 2009 and up to 30 photos per flight. Recall is the share of the 16 animals found.

## Average recall

| Conditions | Random | Lawnmower | Fixed grid | Belief-driven | Belief, ignoring found | Visibility | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Published benchmark | 0.54 | 0.54 | 0.67 | 0.77 | 0.86 | 0.84 | **0.90** |
| Dense forest | 0.18 | 0.21 | 0.29 | 0.39 | **0.42** | 0.38 | 0.38 |
| Herds | 0.47 | 0.51 | 0.57 | 0.80 | 0.81 | **0.82** | 0.81 |
| Walking animals | 0.53 | 0.56 | 0.68 | 0.73 | 0.81 | 0.82 | **0.87** |
| Weak detector | 0.41 | 0.42 | 0.49 | 0.59 | 0.65 | 0.59 | **0.71** |
| Noisy sensors | 0.56 | 0.55 | 0.67 | 0.76 | 0.81 | 0.78 | **0.82** |
| Short battery | 0.31 | 0.54 | **0.60** | 0.56 | 0.52 | 0.53 | 0.55 |
| Everything at once | 0.09 | 0.19 | 0.19 | **0.20** | 0.16 | 0.15 | 0.13 |

## Paired differences in recall

First planner minus second, averaged over the ten forests, with a 95% bootstrap interval. An interval that includes 0 means ten forests are not enough to tell the two apart.

| Conditions | Coverage − fixed grid | Coverage − lawnmower | Belief-driven − fixed grid | Belief-driven − coverage |
| --- | ---: | ---: | ---: | ---: |
| Published benchmark | +0.23 [+0.17, +0.30] | +0.36 [+0.28, +0.44] | +0.10 [-0.01, +0.21] | -0.13 [-0.19, -0.06] |
| Dense forest | +0.09 [+0.01, +0.17] | +0.16 [+0.07, +0.25] | +0.10 [+0.02, +0.18] | +0.01 [-0.04, +0.06] |
| Herds | +0.23 [+0.11, +0.34] | +0.29 [+0.17, +0.43] | +0.23 [+0.15, +0.33] | -0.01 [-0.11, +0.09] |
| Walking animals | +0.19 [+0.12, +0.26] | +0.31 [+0.20, +0.41] | +0.06 [-0.01, +0.13] | -0.14 [-0.21, -0.06] |
| Weak detector | +0.22 [+0.13, +0.31] | +0.29 [+0.21, +0.37] | +0.11 [+0.01, +0.19] | -0.11 [-0.18, -0.04] |
| Noisy sensors | +0.15 [+0.04, +0.26] | +0.27 [+0.19, +0.33] | +0.09 [+0.01, +0.19] | -0.06 [-0.14, +0.03] |
| Short battery | -0.05 [-0.11, +0.02] | +0.01 [-0.08, +0.11] | -0.04 [-0.14, +0.05] | +0.01 [-0.07, +0.09] |
| Everything at once | -0.06 [-0.12, +0.00] | -0.06 [-0.12, +0.00] | +0.01 [-0.07, +0.08] | +0.07 [+0.03, +0.11] |

## Precision, photos taken and distance flown

Precision is the share of the drone's tracks that are distinct animals.

| Conditions | Planner | Precision | Photos | Distance (m) | Collisions in 10 flights |
| --- | --- | ---: | ---: | ---: | ---: |
| Published benchmark | Lawnmower | 1.00 | 20 | 331 | 0 |
| Published benchmark | Fixed grid | 1.00 | 30 | 454 | 0 |
| Published benchmark | Belief-driven | 1.00 | 30 | 718 | 0 |
| Published benchmark | Coverage | 1.00 | 30 | 869 | 0 |
| Dense forest | Lawnmower | 1.00 | 20 | 331 | 0 |
| Dense forest | Fixed grid | 1.00 | 30 | 454 | 0 |
| Dense forest | Belief-driven | 1.00 | 30 | 838 | 0 |
| Dense forest | Coverage | 1.00 | 30 | 892 | 0 |
| Herds | Lawnmower | 1.00 | 20 | 331 | 0 |
| Herds | Fixed grid | 1.00 | 30 | 454 | 0 |
| Herds | Belief-driven | 1.00 | 30 | 708 | 0 |
| Herds | Coverage | 1.00 | 30 | 871 | 0 |
| Walking animals | Lawnmower | 0.93 | 20 | 331 | 0 |
| Walking animals | Fixed grid | 0.88 | 30 | 454 | 0 |
| Walking animals | Belief-driven | 0.53 | 30 | 648 | 0 |
| Walking animals | Coverage | 0.62 | 30 | 869 | 0 |
| Weak detector | Lawnmower | 0.72 | 20 | 331 | 0 |
| Weak detector | Fixed grid | 0.69 | 30 | 454 | 0 |
| Weak detector | Belief-driven | 0.75 | 30 | 738 | 0 |
| Weak detector | Coverage | 0.74 | 30 | 869 | 0 |
| Noisy sensors | Lawnmower | 0.98 | 20 | 331 | 0 |
| Noisy sensors | Fixed grid | 0.99 | 30 | 454 | 0 |
| Noisy sensors | Belief-driven | 0.96 | 30 | 697 | 0 |
| Noisy sensors | Coverage | 0.98 | 30 | 878 | 0 |
| Short battery | Lawnmower | 1.00 | 20 | 331 | 0 |
| Short battery | Fixed grid | 1.00 | 23 | 344 | 0 |
| Short battery | Belief-driven | 1.00 | 14 | 335 | 0 |
| Short battery | Coverage | 1.00 | 12 | 326 | 0 |
| Everything at once | Lawnmower | 0.63 | 20 | 331 | 0 |
| Everything at once | Fixed grid | 0.49 | 30 | 454 | 0 |
| Everything at once | Belief-driven | 0.53 | 21 | 589 | 0 |
| Everything at once | Coverage | 0.56 | 18 | 588 | 0 |

The lawnmower route is complete after 20 photos, so it stops there.

## Where the numbers come from

- Published benchmark: `results/benchmarks/main_d5fe45a769fe`
- Dense forest: `results/benchmarks/dense_forest_55989313bdc6`
- Herds: `results/benchmarks/herds_6dc4d570fc3f`
- Walking animals: `results/benchmarks/walking_bb26af11a25a`
- Weak detector: `results/benchmarks/weak_detector_9b6cc7e527fc`
- Noisy sensors: `results/benchmarks/noisy_sensors_a938a28a2ee7`
- Short battery: `results/benchmarks/short_battery_ed384d79eabe`
- Everything at once: `results/benchmarks/everything_b528c0756d2b`
