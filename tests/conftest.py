import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture(scope="module")
def small_cfg():
    from nbv_wildlife.config import ExperimentConfig
    c = ExperimentConfig()
    c.world.width = c.world.depth = 40.0
    c.world.trees_per_hectare = 250.0
    c.world.num_animals = 4
    c.observations = 5
    return c


@pytest.fixture(scope="module")
def small_world(small_cfg):
    from nbv_wildlife.world import GroundTruthWorld
    return GroundTruthWorld(small_cfg.world, 7, 7)


@pytest.fixture(scope="module")
def sparse_world(small_cfg):
    """Nearly treeless world so projection geometry can be tested with a clear view."""
    import copy
    from nbv_wildlife.world import GroundTruthWorld
    wc = copy.deepcopy(small_cfg.world); wc.trees_per_hectare = 25.0; wc.num_animals = 3
    return GroundTruthWorld(wc, 11, 11)
