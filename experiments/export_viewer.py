"""Record runs for the web viewer (web/data/).

  python experiments/export_viewer.py --workers 4

Forests are the first test seeds, not hand-picked ones: 2000-2002 for the published conditions and
2000 for every other scenario. Results tables come from the full benchmark in results/benchmarks/.
"""
from __future__ import annotations

import argparse, csv, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nbv_wildlife.config import ExperimentConfig  # noqa: E402
from nbv_wildlife.scenarios import SCENARIOS, apply_scenario  # noqa: E402

OUT = ROOT / "web" / "data"


def base_config():
    cfg = ExperimentConfig()
    cfg.belief.p_detect = json.loads((ROOT / "configs" / "calibration.json").read_text())["p_detect_ci95"][0]
    return cfg


def export_world(job):
    scenario, seed = job
    from nbv_wildlife.episode import run_episode
    from nbv_wildlife.recording import Recorder, contact_sheet, webp, world_payload
    from nbv_wildlife.world import GroundTruthWorld
    cfg = apply_scenario(base_config(), scenario)
    world = GroundTruthWorld(cfg.world, seed, seed, cfg.realism)
    name = f"{scenario}-{seed}"
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    info = world_payload(world, cfg)
    info["found"] = {}
    for method in cfg.methods:
        steps, frames, beliefs = [], [], []
        rec = Recorder(world, lambda p, f, b: (steps.append(p), frames.append(f), beliefs.append(b)))
        run_episode(world, cfg, method, seed, on_step=rec.step)
        (out / f"{method}.json").write_text(json.dumps(steps, separators=(",", ":")))
        (out / f"{method}-photos.webp").write_bytes(webp(contact_sheet(frames), 55))
        (out / f"{method}-belief.webp").write_bytes(webp(contact_sheet(beliefs), 101))
        info["found"][method] = [s["tp"] for s in steps]
    (out / "world.json").write_text(json.dumps(info, separators=(",", ":")))
    return name


def results():
    """Mean recall per scenario and policy from the benchmark folders."""
    table = {}
    for name in SCENARIOS:
        folder = next(iter(sorted((ROOT / "results" / "benchmarks").glob(
            "main_*" if name == "baseline" else f"{name}_*"))), None)
        if not folder:
            continue
        by = {}
        for r in csv.DictReader(open(folder / "runs.csv")):
            by.setdefault(r["method"], []).append(r)
        mean = lambda rows, key: sum(float(r[key]) for r in rows) / len(rows)  # noqa: E731
        table[name] = {m: dict(recall=round(mean(v, "recall"), 4), distance=round(mean(v, "distance_m")),
                               photos=round(mean(v, "observations_used"), 1), forests=len(v)) for m, v in by.items()}
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--results-only", action="store_true", help="refresh the results table, keep the recorded runs")
    a = ap.parse_args()
    jobs = [("baseline", s) for s in (2000, 2001, 2002)] + [(n, 2000) for n in SCENARIOS if n != "baseline"]
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.results_only:
        with ProcessPoolExecutor(a.workers) as ex:
            for name in ex.map(export_world, jobs):
                print("recorded", name, flush=True)
    (OUT / "index.json").write_text(json.dumps(dict(
        worlds=[dict(scenario=s, seed=n) for s, n in jobs],
        scenarios={n: SCENARIOS[n][0] for n in SCENARIOS}, results=results()), indent=1))


if __name__ == "__main__":
    main()
