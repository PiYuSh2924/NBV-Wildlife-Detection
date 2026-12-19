"""Build report-ready figures and statistics from a benchmark results folder.

  python experiments/make_report.py results/benchmarks/<run>/ [--sensor-samples]
Writes figures/*.png|pdf, summary_table.csv, paired_comparison.csv, summary.md
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd  # noqa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

LABEL = {"random": "Random", "lawnmower": "Lawnmower", "grid": "Fixed grid", "geometry_nbv": "Geometry/coverage NBV",
         "visibility_nbv": "Visibility NBV", "proposed_nbv": "Belief-driven NBV (proposed)",
         "proposed_nbv_suppress": "Belief NBV + found-suppression (ablation)"}
COLOR = {"random": "#8c8c8c", "lawnmower": "#1f77b4", "grid": "#17becf", "geometry_nbv": "#ff7f0e",
         "visibility_nbv": "#9467bd", "proposed_nbv": "#d62728", "proposed_nbv_suppress": "#e377c2"}
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 130,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight"})
rng = np.random.default_rng(0)


def boot_ci(x, n=5000):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    m = rng.choice(x, (n, len(x))).mean(axis=1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def band(ax, x, mat, m):
    mu = np.nanmean(mat, 0); lo, hi = np.array([boot_ci(mat[:, j], 800) for j in range(mat.shape[1])]).T
    ax.plot(x, mu, color=COLOR[m], label=LABEL[m], lw=2 if m == "proposed_nbv" else 1.4)
    ax.fill_between(x, lo, hi, color=COLOR[m], alpha=0.15)


def curve_matrix(steps, m, col, n_obs):
    seeds = sorted(steps.seed.unique()); mat = np.full((len(seeds), n_obs), np.nan)
    for i, s in enumerate(seeds):
        d = steps[(steps.method == m) & (steps.seed == s)].sort_values("step")
        v = d[col].to_numpy(float); mat[i, :len(v)] = v
        if len(v) < n_obs:
            mat[i, len(v):] = v[-1]  # route finished early: carry final value
    return mat


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run_dir"); ap.add_argument("--sensor-samples", action="store_true")
    a = ap.parse_args(); R = Path(a.run_dir); F = R / "figures"; F.mkdir(exist_ok=True)
    runs = pd.read_csv(R / "runs.csv"); steps = pd.read_csv(R / "steps.csv"); obs = pd.read_csv(R / "observability.csv")
    cfg = json.loads((R / "config.json").read_text()); n_obs = cfg["observations"]
    methods = [m for m in LABEL if m in runs.method.unique()]
    n_seeds = runs.seed.nunique()

    # ---- summary table
    cols = ["recall", "tp", "fp", "precision", "recall_visible", "n_visible_ever", "true_coverage", "distance_m",
            "belief_entropy_reduction_bits", "first_detection_step", "steps_to_50pct_recall", "tp_per_100m",
            "collisions", "min_clearance_m", "observations_used", "recall_r2", "recall_r3", "recall_r5"]
    rows = []
    for m in methods:
        d = runs[runs.method == m]; r = {"method": LABEL[m], "n_seeds": len(d)}
        for c in cols:
            if c in d:
                lo, hi = boot_ci(d[c]); r[c + "_mean"] = d[c].mean(); r[c + "_sd"] = d[c].std(ddof=1)
                r[c + "_ci_lo"], r[c + "_ci_hi"] = lo, hi
        rows.append(r)
    summ = pd.DataFrame(rows); summ.to_csv(R / "summary_table.csv", index=False)

    # ---- paired comparison of proposed vs others (same seeds)
    pc = []
    if "proposed_nbv" in methods:
        base = runs[runs.method == "proposed_nbv"].set_index("seed")
        for m in methods:
            if m == "proposed_nbv":
                continue
            o = runs[runs.method == m].set_index("seed")
            for c in ["recall", "tp", "true_coverage", "distance_m", "belief_entropy_reduction_bits", "tp_per_100m"]:
                diff = (base[c] - o[c]).dropna()
                lo, hi = boot_ci(diff)
                pc.append(dict(vs=LABEL[m], metric=c, mean_diff=diff.mean(), ci_lo=lo, ci_hi=hi,
                               wins=int((diff > 0).sum()), ties=int((diff == 0).sum()), losses=int((diff < 0).sum()), n=len(diff)))
    pd.DataFrame(pc).to_csv(R / "paired_comparison.csv", index=False)

    # ---- Fig: curves vs observations
    def curves(col, ylabel, name, title, ylim=None):
        fig, ax = plt.subplots(figsize=(6.4, 4))
        x = np.arange(1, n_obs + 1)
        for m in methods:
            band(ax, x, curve_matrix(steps, m, col, n_obs), m)
        ax.set_xlabel("Observation number"); ax.set_ylabel(ylabel); ax.set_title(title)
        if ylim: ax.set_ylim(*ylim)
        ax.legend(fontsize=8); fig.savefig(F / f"{name}.png"); fig.savefig(F / f"{name}.pdf"); plt.close(fig)
    curves("recall", "Recall (unique animals found / total)", "fig_recall_vs_observations",
           f"Detection recall vs observations (mean, 95% bootstrap CI, {n_seeds} seeds)", (0, 1))
    curves("tp", "Unique animals found", "fig_unique_animals_vs_observations", "Unique animals found vs observations")
    curves("true_coverage", "True ground coverage (fraction of area)", "fig_coverage_vs_observations",
           "Evaluator-measured ground coverage vs observations", (0, 1))
    curves("belief_total_entropy_bits", "Belief entropy (bits)", "fig_belief_entropy_vs_observations",
           "Belief-map entropy vs observations")
    curves("distance_m", "Cumulative flight distance (m)", "fig_distance_vs_observations", "Flight distance vs observations")

    # ---- Fig: info gain per step
    fig, ax = plt.subplots(figsize=(6.4, 4)); x = np.arange(1, n_obs + 1)
    for m in methods:
        band(ax, x, curve_matrix(steps, m, "entropy_drop_bits", n_obs), m)
    ax.set_xlabel("Observation number"); ax.set_ylabel("Realised information gain per observation (bits)")
    ax.set_title("Realised belief entropy reduction per step"); ax.legend(fontsize=8)
    fig.savefig(F / "fig_information_gain_vs_step.png"); plt.close(fig)

    # ---- Fig: animals found vs distance
    fig, ax = plt.subplots(figsize=(6.4, 4))
    dmax = steps.groupby(["method", "seed"]).distance_m.max().groupby("method").min().min()
    grid = np.linspace(0, dmax, 100)
    for m in methods:
        mats = []
        for s in sorted(steps.seed.unique()):
            d = steps[(steps.method == m) & (steps.seed == s)].sort_values("step")
            mats.append(np.interp(grid, d.distance_m, d.tp))  # piecewise-linear between observations
        band(ax, grid, np.array(mats), m)
    ax.set_xlabel("Cumulative flight distance (m)"); ax.set_ylabel("Unique animals found")
    ax.set_title("Detections vs distance (linear interpolation between observations)"); ax.legend(fontsize=8)
    fig.savefig(F / "fig_detections_vs_distance.png"); fig.savefig(F / "fig_detections_vs_distance.pdf"); plt.close(fig)

    # ---- Fig: final metrics bars
    panels = [("recall", "Final recall"), ("tp", "Unique animals found"), ("true_coverage", "True coverage"),
              ("distance_m", "Distance (m)"), ("belief_entropy_reduction_bits", "Entropy reduction (bits)"),
              ("tp_per_100m", "Animals per 100 m flown")]
    fig, axs = plt.subplots(2, 3, figsize=(12, 6.5))
    for ax, (c, t) in zip(axs.ravel(), panels):
        for i, m in enumerate(methods):
            v = runs[runs.method == m][c].to_numpy(float); lo, hi = boot_ci(v)
            ax.bar(i, np.nanmean(v), color=COLOR[m], alpha=0.8, yerr=[[np.nanmean(v) - lo], [hi - np.nanmean(v)]], capsize=3)
            ax.scatter(np.full(len(v), i) + rng.uniform(-0.15, 0.15, len(v)), v, s=8, color="k", alpha=0.5, zorder=3)
        ax.set_xticks(range(len(methods))); ax.set_xticklabels([LABEL[m].replace(" (proposed)", "*") for m in methods], rotation=35, ha="right", fontsize=8)
        ax.set_title(t)
    fig.suptitle(f"Final metrics after ≤{n_obs} observations (bars: mean, 95% bootstrap CI; dots: seeds; *=proposed)")
    fig.tight_layout(); fig.savefig(F / "fig_algorithm_comparison.png"); fig.savefig(F / "fig_algorithm_comparison.pdf"); plt.close(fig)

    # ---- Fig: matching-radius sensitivity
    fig, ax = plt.subplots(figsize=(6, 4)); rs = [2, 3, 5]
    for m in methods:
        ax.plot(rs, [runs[runs.method == m][f"recall_r{r}"].mean() for r in rs], "o-", color=COLOR[m], label=LABEL[m])
    ax.set_xlabel("Match radius (m)"); ax.set_ylabel("Final recall"); ax.set_title("Sensitivity to evaluation match radius")
    ax.legend(fontsize=8); fig.savefig(F / "fig_match_radius_sensitivity.png"); plt.close(fig)

    # ---- Fig: observability-model validation
    if len(obs):
        thr = cfg["evaluation"]["visible_fraction_threshold"]
        vis = obs[obs.true_visible_frac >= thr].v_pred; inv = obs[obs.true_visible_frac < thr].v_pred
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.boxplot([inv, vis], tick_labels=[f"truly occluded\n(n={len(inv)})", f"truly visible\n(n={len(vis)})"])
        ax.set_ylabel("Model line-of-sight probability v (from LiDAR map)")
        ax.set_title("Observability model vs evaluator ground truth\n(animal-frames inside camera FOV)")
        fig.savefig(F / "fig_observability_validation.png"); plt.close(fig)

    # ---- world-based figures (first seed)
    s0 = int(runs.seed.min()); wj = json.loads((R / "worlds" / f"seed{s0}.json").read_text())
    W, D = cfg["world"]["width"], cfg["world"]["depth"]
    def draw_world(ax, gt=True):
        ax.set_xlim(-W / 2, W / 2); ax.set_ylim(-D / 2, D / 2); ax.set_aspect("equal")
        for x, y in wj["trees_xy"]:
            ax.add_patch(Circle((x, y), 2.2, color="#2e7d32", alpha=0.25, lw=0))
        if gt:
            for an in wj["animals"]:
                ax.scatter(*an["center"][:2], marker="^" if an["species"] == "deer" else "s", c="magenta", s=28, edgecolors="k", zorder=5)
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    fig, ax = plt.subplots(figsize=(6, 6)); draw_world(ax)
    ax.scatter([], [], marker="^", c="magenta", edgecolors="k", label="deer (ground truth)")
    ax.scatter([], [], marker="s", c="magenta", edgecolors="k", label="boar (ground truth)")
    ax.set_title(f"Forest overview, seed {s0}: tree crowns and hidden animals (evaluator view)"); ax.legend(loc="upper right", fontsize=8)
    fig.savefig(F / "fig_world_overview.png"); plt.close(fig)

    fig, axs = plt.subplots(2, 3, figsize=(13, 8.5))
    for ax, m in zip(axs.ravel(), methods):
        draw_world(ax)
        t = json.loads((R / "trajectories" / f"{m}_seed{s0}.json").read_text())
        p = np.array(t["trajectory"]); ax.plot(p[:, 0], p[:, 1], "-", color=COLOR[m], lw=1.5)
        ax.scatter(p[:, 0], p[:, 1], s=10, color=COLOR[m], zorder=4); ax.scatter(*p[0, :2], marker="*", s=120, c="gold", edgecolors="k", zorder=6)
        if t["tracks"]:
            tr = np.array(t["tracks"]); ax.scatter(tr[:, 0], tr[:, 1], facecolors="none", edgecolors="k", s=90, zorder=6)
        ax.set_title(LABEL[m], fontsize=10)
    fig.suptitle(f"Exploration trajectories, seed {s0} (star=start; magenta=true animals; black rings=drone tracks)")
    fig.tight_layout(); fig.savefig(F / "fig_trajectories.png"); plt.close(fig)

    # ---- belief progression
    for m in ("proposed_nbv", "geometry_nbv"):
        snaps = R / "belief_snapshots" / f"{m}_seed{s0}.npz"
        if snaps.exists():
            z = np.load(snaps); keys = sorted(z.files, key=lambda k: int(k[4:]))
            fig, axs = plt.subplots(1, len(keys), figsize=(4 * len(keys), 4.2))
            for ax, k in zip(np.atleast_1d(axs), keys):
                im = ax.imshow(z[k], origin="lower", extent=[-W / 2, W / 2, -D / 2, D / 2], vmin=0, vmax=1, cmap="viridis")
                ax.set_title(f"after observation {int(k[4:]) + 1}"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
                for an in wj["animals"]:
                    ax.scatter(*an["center"][:2], marker="x", c="red", s=25)
            fig.colorbar(im, ax=axs, label="P(animal present in cell)", shrink=0.8)
            fig.suptitle(f"Belief map progression — {LABEL[m]}, seed {s0} (red x: ground truth, evaluator overlay only)")
            fig.savefig(F / f"fig_belief_progression_{m}.png"); plt.close(fig)

    # ---- sensor samples
    if a.sensor_samples:
        from nbv_wildlife.config import ExperimentConfig
        from nbv_wildlife.world import GroundTruthWorld
        from nbv_wildlife.sensors import RaycastRGBCamera, Mid360Lidar
        from nbv_wildlife.viewpoints import CameraPose
        c = ExperimentConfig.from_dict(cfg); w = GroundTruthWorld(c.world, s0, s0)
        cam, lid = RaycastRGBCamera(w, c.sensor), Mid360Lidar(w, c.sensor)
        an = w.animals[0].center; p_n = CameraPose(np.array([an[0], an[1], 24.0]), 0.0, -np.pi / 2)
        p_o = None
        for dx in (-14, -10, -18, 14, 10, 18):
            for z in (12.0, 10.0, 14.0):
                cand = np.array([an[0] + dx, an[1], z])
                if w.distance_to_geometry(cand[None])[0] > 3.0:
                    p_o = CameraPose(cand, 0.0 if dx < 0 else np.pi, np.deg2rad(-30)); break
            if p_o: break
        p_o = p_o or CameraPose(np.array([an[0], an[1] - 12, 24.0]), np.pi / 2, np.deg2rad(-50))
        fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
        axs[0].imshow(cam.render(p_n)); axs[0].set_title("Rendered RGB, nadir, 24 m (synthetic)")
        axs[1].imshow(cam.render(p_o)); axs[1].set_title("Rendered RGB, oblique -30° (synthetic)")
        s = lid.scan(p_n); h = s.hits
        sc = axs[2].scatter(h[:, 0], h[:, 1], c=h[:, 2], s=1, cmap="terrain"); axs[2].set_aspect("equal")
        axs[2].scatter(*p_n.position[:2], c="r", marker="*", s=80)
        axs[2].set_title(f"Simulated Mid-360 returns (top view, {len(h)} pts)"); axs[2].set_xlabel("x (m)"); axs[2].set_ylabel("y (m)")
        fig.colorbar(sc, ax=axs[2], label="height z (m)")
        for ax in axs[:2]: ax.axis("off")
        fig.savefig(F / "fig_sensor_samples.png"); plt.close(fig)

    # ---- markdown summary
    L = [f"# Benchmark summary: {R.name}", "", f"{n_seeds} seeds, ≤{n_obs} observations, config digest `{cfg and R.name.split('_')[-1]}`.",
         "All numbers come from `runs.csv` (evaluator, ground truth). Intervals are 95% bootstrap CIs over seeds.", ""]
    L += ["| Method | Recall | Animals found | Precision | True coverage | Distance (m) | Entropy red. (bits) | First det. step | Collisions |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        f = lambda c, k=2: f"{r[c+'_mean']:.{k}f} ± {r[c+'_sd']:.{k}f}"
        L.append(f"| {r['method']} | {f('recall')} | {f('tp',1)} | {f('precision')} | {f('true_coverage')} | {f('distance_m',0)} | {f('belief_entropy_reduction_bits',0)} | {f('first_detection_step',1)} | {f('collisions',1)} |")
    L += ["", "(mean ± SD over seeds)", ""]
    if pc:
        L += ["## Paired comparison: proposed minus baseline (same worlds)", "", "| vs | metric | mean diff | 95% CI | W/T/L |", "|---|---|---|---|---|"]
        for r in pc:
            L.append(f"| {r['vs']} | {r['metric']} | {r['mean_diff']:+.3f} | [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}] | {r['wins']}/{r['ties']}/{r['losses']} |")
    (R / "summary.md").write_text("\n".join(L))
    print("wrote", F, R / "summary.md")


if __name__ == "__main__":
    main()
