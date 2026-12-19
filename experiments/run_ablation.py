"""Planner-weight ablation / sensitivity for the proposed policy on TRAINING seeds
(never the benchmark test seeds). Reports how each term of J affects recall.

  python experiments/run_ablation.py --seeds 3 --observations 30
"""
import argparse, copy, csv, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nbv_wildlife.config import ExperimentConfig  # noqa: E402
from nbv_wildlife.world import GroundTruthWorld  # noqa: E402
from nbv_wildlife.episode import run_episode  # noqa: E402

VARIANTS = {
    "full (default)": {},
    "IG only": dict(w_det=0.0, w_geo=0.0),
    "IG + EDET": dict(w_geo=0.0),
    "no travel cost": dict(w_travel=0.0),
    "travel x3": dict(w_travel=0.45),
    "EDET x4": dict(w_det=2.0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--seed-start", type=int, default=1)
    ap.add_argument("--observations", type=int, default=30)
    ap.add_argument("--calibration", default=str(ROOT / "configs" / "calibration.json"))
    ap.add_argument("--out", default=str(ROOT / "results" / "ablation"))
    a = ap.parse_args()
    base = ExperimentConfig(); base.observations = a.observations
    if Path(a.calibration).exists():
        base.belief.p_detect = float(json.loads(Path(a.calibration).read_text())["p_detect_ci95"][0])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    seeds = range(a.seed_start, a.seed_start + a.seeds)
    for s in seeds:
        w = GroundTruthWorld(base.world, s, s)
        for name, over in VARIANTS.items():
            c = copy.deepcopy(base)
            for k, v in over.items():
                setattr(c.planner, k, v)
            r = run_episode(w, c, "proposed_nbv", s)["summary"]
            r.update(variant=name, **{f"w_{k}": getattr(c.planner, k) for k in ("w_ig", "w_det", "w_geo", "w_travel", "w_risk")})
            rows.append(r); print(s, name, round(r["recall"], 3), round(r["distance_m"]), flush=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "ablation_runs.csv", "w", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=keys); w_.writeheader(); w_.writerows(rows)
    lines = ["| Variant | Recall (mean ± SD) | Distance m | Seeds |", "|---|---|---|---|"]
    for name in VARIANTS:
        d = [r for r in rows if r["variant"] == name]
        rc, ds = [r["recall"] for r in d], [r["distance_m"] for r in d]
        lines.append(f"| {name} | {np.mean(rc):.3f} ± {np.std(rc, ddof=1) if len(rc) > 1 else 0:.3f} | {np.mean(ds):.0f} | {len(d)} |")
    (out / "ablation_summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
