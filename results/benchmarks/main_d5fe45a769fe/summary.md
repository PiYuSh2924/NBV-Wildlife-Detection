# Benchmark summary: main_d5fe45a769fe

10 seeds, ≤30 observations, config digest `d5fe45a769fe`.
All numbers come from `runs.csv` (evaluator, ground truth). Intervals are 95% bootstrap CIs over seeds.

| Method | Recall | Animals found | Precision | True coverage | Distance (m) | Entropy red. (bits) | First det. step | Collisions |
|---|---|---|---|---|---|---|---|---|
| Random | 0.54 ± 0.13 | 8.6 ± 2.1 | 1.00 ± 0.00 | 0.45 ± 0.06 | 755 ± 86 | 354 ± 54 | 1.9 ± 2.9 | 0.1 ± 0.3 |
| Lawnmower | 0.54 ± 0.14 | 8.6 ± 2.2 | 1.00 ± 0.00 | 0.45 ± 0.03 | 331 ± 0 | 341 ± 39 | 2.1 ± 2.0 | 0.0 ± 0.0 |
| Fixed grid | 0.67 ± 0.11 | 10.7 ± 1.8 | 1.00 ± 0.00 | 0.55 ± 0.02 | 454 ± 0 | 417 ± 33 | 3.1 ± 3.2 | 0.0 ± 0.0 |
| Geometry/coverage NBV | 0.90 ± 0.08 | 14.4 ± 1.3 | 1.00 ± 0.00 | 0.77 ± 0.04 | 869 ± 41 | 637 ± 38 | 1.0 ± 0.9 | 0.0 ± 0.0 |
| Visibility NBV | 0.84 ± 0.13 | 13.5 ± 2.0 | 1.00 ± 0.00 | 0.75 ± 0.03 | 778 ± 45 | 669 ± 43 | 1.2 ± 1.3 | 0.0 ± 0.0 |
| Belief-driven NBV (proposed) | 0.77 ± 0.13 | 12.3 ± 2.0 | 1.00 ± 0.00 | 0.71 ± 0.05 | 718 ± 72 | 680 ± 52 | 1.4 ± 1.8 | 0.0 ± 0.0 |
| Belief NBV + found-suppression (ablation) | 0.86 ± 0.09 | 13.7 ± 1.4 | 1.00 ± 0.00 | 0.77 ± 0.03 | 826 ± 43 | 661 ± 47 | 1.4 ± 1.8 | 0.0 ± 0.0 |

(mean ± SD over seeds)

## Paired comparison: proposed minus baseline (same worlds)

| vs | metric | mean diff | 95% CI | W/T/L |
|---|---|---|---|---|
| Random | recall | +0.231 | [+0.138, +0.325] | 9/0/1 |
| Random | tp | +3.700 | [+2.100, +5.200] | 9/0/1 |
| Random | true_coverage | +0.256 | [+0.223, +0.291] | 10/0/0 |
| Random | distance_m | -37.314 | [-88.037, +13.218] | 3/0/7 |
| Random | belief_entropy_reduction_bits | +325.821 | [+293.293, +356.175] | 10/0/0 |
| Random | tp_per_100m | +0.587 | [+0.359, +0.819] | 10/0/0 |
| Lawnmower | recall | +0.231 | [+0.156, +0.312] | 10/0/0 |
| Lawnmower | tp | +3.700 | [+2.500, +5.000] | 10/0/0 |
| Lawnmower | true_coverage | +0.258 | [+0.236, +0.281] | 10/0/0 |
| Lawnmower | distance_m | +387.188 | [+343.436, +431.196] | 10/0/0 |
| Lawnmower | belief_entropy_reduction_bits | +339.394 | [+313.417, +366.986] | 10/0/0 |
| Lawnmower | tp_per_100m | -0.868 | [-1.210, -0.520] | 0/0/10 |
| Fixed grid | recall | +0.100 | [-0.006, +0.212] | 7/2/1 |
| Fixed grid | tp | +1.600 | [-0.100, +3.300] | 7/2/1 |
| Fixed grid | true_coverage | +0.157 | [+0.133, +0.180] | 10/0/0 |
| Fixed grid | distance_m | +263.727 | [+222.422, +306.582] | 10/0/0 |
| Fixed grid | belief_entropy_reduction_bits | +263.611 | [+243.813, +286.148] | 10/0/0 |
| Fixed grid | tp_per_100m | -0.624 | [-0.958, -0.278] | 1/0/9 |
| Geometry/coverage NBV | recall | -0.131 | [-0.194, -0.062] | 1/1/8 |
| Geometry/coverage NBV | tp | -2.100 | [-3.100, -1.100] | 1/1/8 |
| Geometry/coverage NBV | true_coverage | -0.058 | [-0.075, -0.040] | 0/0/10 |
| Geometry/coverage NBV | distance_m | -151.573 | [-198.047, -109.709] | 0/0/10 |
| Geometry/coverage NBV | belief_entropy_reduction_bits | +43.399 | [+27.765, +61.366] | 10/0/0 |
| Geometry/coverage NBV | tp_per_100m | +0.072 | [-0.128, +0.296] | 5/0/5 |
| Visibility NBV | recall | -0.075 | [-0.150, -0.006] | 2/2/6 |
| Visibility NBV | tp | -1.200 | [-2.400, -0.100] | 2/2/6 |
| Visibility NBV | true_coverage | -0.043 | [-0.061, -0.024] | 1/0/9 |
| Visibility NBV | distance_m | -60.018 | [-97.737, -22.200] | 3/0/7 |
| Visibility NBV | belief_entropy_reduction_bits | +10.985 | [-7.541, +30.361] | 6/0/4 |
| Visibility NBV | tp_per_100m | -0.004 | [-0.222, +0.206] | 5/0/5 |
| Belief NBV + found-suppression (ablation) | recall | -0.087 | [-0.138, -0.031] | 2/0/8 |
| Belief NBV + found-suppression (ablation) | tp | -1.400 | [-2.200, -0.500] | 2/0/8 |
| Belief NBV + found-suppression (ablation) | true_coverage | -0.061 | [-0.080, -0.044] | 0/0/10 |
| Belief NBV + found-suppression (ablation) | distance_m | -107.828 | [-163.272, -51.114] | 1/0/9 |
| Belief NBV + found-suppression (ablation) | belief_entropy_reduction_bits | +19.516 | [+2.091, +35.223] | 8/0/2 |
| Belief NBV + found-suppression (ablation) | tp_per_100m | +0.072 | [-0.107, +0.258] | 5/0/5 |