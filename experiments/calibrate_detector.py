"""Offline calibration of the synthetic-proxy detector's detection probability.

Uses TRAINING seeds (default 1..4), disjoint from benchmark test seeds (1000+).
Ground truth is used here only to measure how often the proxy detector fires
for an animal that is truly visible; the number is then written to
calibration.json and passed to the benchmark as a configuration constant.
This calibrates the *proxy*, not any real wildlife detector.

  python experiments/calibrate_detector.py --seeds 4 --observations 20
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nbv_wildlife.config import ExperimentConfig  # noqa: E402
from nbv_wildlife.world import GroundTruthWorld  # noqa: E402
from nbv_wildlife.episode import run_episode  # noqa: E402


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=4); ap.add_argument("--observations", type=int, default=20)
    ap.add_argument("--out", default=str(ROOT / "configs" / "calibration.json"))
    a = ap.parse_args()
    cfg = ExperimentConfig(); cfg.observations = a.observations
    rows = []
    for seed in range(1, a.seeds + 1):
        w = GroundTruthWorld(cfg.world, seed, seed)
        for m in ("random", "lawnmower"):
            rows += run_episode(w, cfg, m, seed)["observability"]
    thr = cfg.evaluation.visible_fraction_threshold
    vis = [r for r in rows if r["true_visible_frac"] >= thr]
    inv = [r for r in rows if r["true_visible_frac"] < thr]
    k = sum(r["detected"] for r in vis); n = len(vis)
    lo, hi = wilson(k, n)
    res = dict(p_detect=(k / n if n else None), p_detect_ci95=[lo, hi], n_visible_animal_frames=n,
               detect_rate_when_not_visible=(sum(r["detected"] for r in inv) / len(inv) if inv else None),
               n_not_visible_animal_frames=len(inv),
               mean_v_pred_when_visible=float(np.mean([r["v_pred"] for r in vis])) if vis else None,
               mean_v_pred_when_not_visible=float(np.mean([r["v_pred"] for r in inv])) if inv else None,
               train_seeds=list(range(1, a.seeds + 1)), visible_fraction_threshold=thr,
               note="Calibrates the synthetic magenta-blob proxy detector only; not real-world accuracy.")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
