"""Controlled benchmark: identical forest, animals, start pose, sensors and
observation budget for every method; multiple deterministic seeds.

  python experiments/run_benchmarks.py --seeds 10 --observations 30 --workers 2
  python experiments/run_benchmarks.py --quick          # tiny smoke run
  python experiments/run_benchmarks.py --scenario walking --calibration configs/calibration.json

Outputs (under --out, default results/benchmarks/<name>_<config-digest>/):
  config.json, manifest.json, runs.csv, steps.csv, observability.csv,
  trajectories/*.json, belief_snapshots/*.npz, worlds/*.json, parts/seed*.json, run.log
Re-running the same command resumes: seeds with an existing parts/ file are skipped.
"""
from __future__ import annotations

import argparse, csv, json, logging, platform, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nbv_wildlife.config import ExperimentConfig, validate  # noqa: E402
from nbv_wildlife.scenarios import SCENARIOS, apply_scenario  # noqa: E402


def run_seed(args):
    cfg_dict, seed, out_dir, snap_seed = args
    part = Path(out_dir) / "parts" / f"seed{seed}.json"
    if part.exists():                                   # resume: seed already finished
        d = json.loads(part.read_text())
        logging.getLogger("bench").info("seed=%s loaded from %s", seed, part)
        return d["rows"], d["steps"], d["obs"]
    from nbv_wildlife.world import GroundTruthWorld
    from nbv_wildlife.episode import run_episode
    cfg = ExperimentConfig.from_dict(cfg_dict)
    log = logging.getLogger("bench")
    world = GroundTruthWorld(cfg.world, seed, seed, cfg.realism)       # same world for all methods
    out = Path(out_dir)
    (out / "worlds").mkdir(parents=True, exist_ok=True)
    (out / "trajectories").mkdir(exist_ok=True)
    (out / "belief_snapshots").mkdir(exist_ok=True)
    (out / "worlds" / f"seed{seed}.json").write_text(json.dumps(dict(
        seed=seed, trees_xy=world.tree_xy.tolist(),
        animals=[dict(id=a.animal_id, species=a.species, center=a.center.tolist()) for a in world.animals])))
    rows, steps, obs = [], [], []
    snap_steps = sorted({0, cfg.observations // 4, cfg.observations // 2, cfg.observations - 1})
    for m in cfg.methods:
        t = time.time()
        r = run_episode(world, cfg, m, seed, snapshot_steps=snap_steps if seed == snap_seed else ())
        rows.append(r["summary"]); steps += r["history"]; obs += r["observability"]
        (out / "trajectories" / f"{m}_seed{seed}.json").write_text(json.dumps(
            dict(method=m, seed=seed, trajectory=r["trajectory"], tracks=r["tracks"])))
        if r["snapshots"]:
            np.savez_compressed(out / "belief_snapshots" / f"{m}_seed{seed}.npz",
                                **{f"step{k}": v for k, v in r["snapshots"].items()})
        s = r["summary"]
        log.info("seed=%s method=%-14s recall=%.3f tp=%d fp=%d dist=%.0fm coll=%d (%.0fs)",
                 seed, m, s["recall"], s["tp"], s["fp"], s["distance_m"], s["collisions"], time.time() - t)
    part.parent.mkdir(parents=True, exist_ok=True)
    part.write_text(json.dumps(dict(rows=rows, steps=steps, obs=obs), default=float))
    return rows, steps, obs


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def git_info():
    def run(*a):
        try:
            return subprocess.check_output(a, cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            return "unknown"
    return dict(commit=run("git", "rev-parse", "HEAD"), dirty=bool(run("git", "status", "--porcelain")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10, help="number of test seeds (2000..)")
    ap.add_argument("--seed-start", type=int, default=2000)
    ap.add_argument("--observations", type=int, default=30)
    ap.add_argument("--methods", nargs="+", default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--config", type=str, default=None, help="JSON config (from a previous run)")
    ap.add_argument("--calibration", type=str, default=None, help="calibration.json from calibrate_detector.py")
    ap.add_argument("--name", type=str, default="benchmark")
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--scenario", choices=list(SCENARIOS), default="baseline", help="test condition, see scenarios.py")
    ap.add_argument("--quick", action="store_true", help="2 seeds, 8 observations, small forest")
    a = ap.parse_args()

    cfg = ExperimentConfig.from_dict(json.loads(Path(a.config).read_text())) if a.config else ExperimentConfig()
    if a.quick:
        cfg.world.width = cfg.world.depth = 50.0; cfg.world.num_animals = 8
        a.seeds, a.observations = 2, 8
    cfg.observations = a.observations
    cfg.seeds = tuple(range(a.seed_start, a.seed_start + a.seeds))
    if a.methods:
        cfg.methods = tuple(a.methods)
    if a.calibration:
        cal = json.loads(Path(a.calibration).read_text())
        cfg.belief.p_detect = float(cal["p_detect_ci95"][0])  # conservative: lower 95% bound
    if a.scenario != "baseline":
        cfg = apply_scenario(cfg, a.scenario)
    cfg.name = a.name
    validate(cfg)

    out = Path(a.out) if a.out else ROOT / "results" / "benchmarks" / f"{cfg.name}_{cfg.digest()}"
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(out / "run.log"), logging.StreamHandler()])
    log = logging.getLogger("bench")
    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    import numpy, open3d, cv2
    manifest = dict(git=git_info(), config_digest=cfg.digest(), python=platform.python_version(),
                    numpy=numpy.__version__, open3d=open3d.__version__, opencv=cv2.__version__,
                    platform=platform.platform(), argv=sys.argv, started=time.strftime("%Y-%m-%dT%H:%M:%S"))
    log.info("output: %s | methods=%s seeds=%s observations=%d", out, cfg.methods, cfg.seeds, cfg.observations)

    jobs = [(cfg.to_dict(), s, str(out), cfg.seeds[0]) for s in cfg.seeds]
    t0 = time.time()
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as ex:
            results = list(ex.map(run_seed, jobs))
    else:
        results = [run_seed(j) for j in jobs]
    rows = [r for res in results for r in res[0]]
    steps = [r for res in results for r in res[1]]
    obs = [r for res in results for r in res[2]]
    write_csv(out / "runs.csv", rows); write_csv(out / "steps.csv", steps); write_csv(out / "observability.csv", obs)
    manifest["wall_seconds"] = time.time() - t0
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log.info("done in %.0fs -> %s", manifest["wall_seconds"], out)
    print(out)


if __name__ == "__main__":
    main()
