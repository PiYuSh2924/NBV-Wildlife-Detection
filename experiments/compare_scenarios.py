"""Do the planners keep their ranking when the simulation gets harder?

  python experiments/compare_scenarios.py      # reads results/benchmarks/, writes docs/RESULTS.md

Differences are paired: every planner flies the same ten forests.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nbv_wildlife.scenarios import SCENARIOS  # noqa: E402

NAMES = {"random": "Random", "lawnmower": "Lawnmower", "grid": "Fixed grid", "proposed_nbv": "Belief-driven",
         "proposed_nbv_suppress": "Belief, ignoring found", "visibility_nbv": "Visibility", "geometry_nbv": "Coverage"}
TITLES = {"baseline": "Published benchmark", "dense_forest": "Dense forest", "herds": "Herds", "walking": "Walking animals",
          "weak_detector": "Weak detector", "noisy_sensors": "Noisy sensors", "short_battery": "Short battery",
          "everything": "Everything at once"}
PAIRS = [("geometry_nbv", "grid"), ("geometry_nbv", "lawnmower"), ("proposed_nbv", "grid"), ("proposed_nbv", "geometry_nbv")]


def load(scenario):
    pattern = "main_*" if scenario == "baseline" else f"{scenario}_*"
    folder = sorted((ROOT / "results" / "benchmarks").glob(pattern))[0]
    table = {}
    for row in csv.DictReader(open(folder / "runs.csv")):
        table.setdefault(row["method"], {})[int(row["seed"])] = row
    return folder.name, table


def column(table, method, key):
    return np.array([float(table[method][s][key]) for s in sorted(table[method])])


def interval(x, rng):
    """95% bootstrap interval of the mean."""
    return np.percentile(rng.choice(x, (10_000, len(x))).mean(axis=1), [2.5, 97.5])


def main():
    rng = np.random.default_rng(0)
    data = {s: load(s) for s in SCENARIOS}
    out = ["# Results", "",
           "Written by `experiments/compare_scenarios.py` from the files in `results/benchmarks/`. Every row uses forests 2000 to 2009 and up to 30 photos per flight. Recall is the share of the 16 animals found.", "",
           "## Average recall", "", "| Conditions | " + " | ".join(NAMES.values()) + " |", "| --- |" + " ---: |" * len(NAMES)]
    for s, (_, t) in data.items():
        means = {m: column(t, m, "recall").mean() for m in NAMES}
        best = max(means.values())
        out.append(f"| {TITLES[s]} | " + " | ".join(f"**{v:.2f}**" if np.isclose(v, best) else f"{v:.2f}" for v in means.values()) + " |")
    out += ["", "## Paired differences in recall", "",
            "First planner minus second, averaged over the ten forests, with a 95% bootstrap interval. An interval that includes 0 means ten forests are not enough to tell the two apart.", "",
            "| Conditions | " + " | ".join(f"{NAMES[a]} − {NAMES[b].lower()}" for a, b in PAIRS) + " |", "| --- |" + " ---: |" * len(PAIRS)]
    for s, (_, t) in data.items():
        cells = []
        for a, b in PAIRS:
            d = column(t, a, "recall") - column(t, b, "recall")
            lo, hi = interval(d, rng)
            cells.append(f"{d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]")
        out.append(f"| {TITLES[s]} | " + " | ".join(cells) + " |")
    out += ["", "## Precision, photos taken and distance flown", "",
            "Precision is the share of the drone's tracks that are distinct animals.", "",
            "| Conditions | Planner | Precision | Photos | Distance (m) | Collisions in 10 flights |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    for s, (_, t) in data.items():
        for m in ("lawnmower", "grid", "proposed_nbv", "geometry_nbv"):
            p = column(t, m, "precision")
            out.append(f"| {TITLES[s]} | {NAMES[m]} | {np.nanmean(p):.2f} | {column(t, m, 'observations_used').mean():.0f} | "
                       f"{column(t, m, 'distance_m').mean():.0f} | {column(t, m, 'collisions').sum():.0f} |")
    out += ["", "The lawnmower route is complete after 20 photos, so it stops there.", "",
            "## Where the numbers come from", ""] + [f"- {TITLES[s]}: `results/benchmarks/{folder}`" for s, (folder, _) in data.items()]
    path = ROOT / "docs" / "RESULTS.md"
    path.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
