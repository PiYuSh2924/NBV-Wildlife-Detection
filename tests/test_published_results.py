"""Guards the published benchmark: changes to the simulator must not change its results."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from nbv_wildlife.config import ExperimentConfig
from nbv_wildlife.episode import run_episode
from nbv_wildlife.world import GroundTruthWorld

RUN = Path(__file__).resolve().parents[1] / "results" / "benchmarks" / "main_d5fe45a769fe"


@pytest.fixture(scope="module")
def published():
    cfg = ExperimentConfig.from_dict(json.loads((RUN / "config.json").read_text()))
    return cfg, GroundTruthWorld(cfg.world, 2000, 2000, cfg.realism)


def test_default_config_still_has_the_published_digest(published):
    assert published[0].digest() == "d5fe45a769fe"


@pytest.mark.parametrize("method", ["lawnmower", "proposed_nbv", "geometry_nbv"])
def test_seed_2000_replays_exactly(published, method):
    cfg, world = published
    got = run_episode(world, cfg, method, 2000)
    want = json.loads((RUN / "trajectories" / f"{method}_seed2000.json").read_text())
    assert np.allclose(got["trajectory"], want["trajectory"])
    row = next(r for r in csv.DictReader(open(RUN / "runs.csv")) if r["method"] == method and r["seed"] == "2000")
    for key in ("recall", "precision", "distance_m", "true_coverage", "belief_entropy_reduction_bits", "collisions"):
        assert got["summary"][key] == pytest.approx(float(row[key]), rel=1e-6), key
