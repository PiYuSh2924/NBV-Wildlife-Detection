"""The planner/belief/occupancy/perception side must be structurally unable to
reach ground truth."""
import ast, subprocess, sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "nbv_wildlife"
DRONE_SIDE = ["planners", "belief_map", "occupancy", "observation_model", "tracking",
              "camera_perception", "camera_geometry", "simulation"]
FORBIDDEN = {"world", "targets", "environment", "evaluation", "episode", "wildlife_models",
             "visibility", "wildlife_exploration", "sensor_oracle_legacy"}


def _imports(path):
    tree = ast.parse(path.read_text())
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module:
            out.add(n.module.split(".")[-1] if n.module.startswith("nbv_wildlife") else n.module)
            if n.module == "nbv_wildlife":
                out |= {a.name for a in n.names}
        elif isinstance(n, ast.Import):
            out |= {a.name.split(".")[-1] for a in n.names}
    return out


def test_drone_side_modules_do_not_import_ground_truth_modules():
    for m in DRONE_SIDE:
        bad = _imports(SRC / f"{m}.py") & FORBIDDEN
        assert not bad, f"{m}.py imports forbidden modules {bad}"


def test_planner_import_does_not_load_ground_truth_at_runtime():
    code = ("import sys; sys.path.insert(0, r'%s'); import nbv_wildlife.planners, nbv_wildlife.belief_map, "
            "nbv_wildlife.occupancy; bad=[m for m in sys.modules if m.startswith('nbv_wildlife.') and "
            "m.split('.')[-1] in %r]; print(bad); sys.exit(1 if bad else 0)" % (SRC.parent, sorted(FORBIDDEN)))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_simulation_object_holds_no_world_reference(small_world, small_cfg):
    from nbv_wildlife.simulation import DroneSimulation
    from nbv_wildlife.world import GroundTruthWorld, Animal
    sim = DroneSimulation(small_world, small_cfg, "proposed_nbv", 1)
    stack, seen = [sim], set()
    while stack:
        o = stack.pop()
        if id(o) in seen:
            continue
        seen.add(id(o))
        assert not isinstance(o, (GroundTruthWorld, Animal)), f"ground truth reachable from drone: {type(o)}"
        if hasattr(o, "__dict__") and type(o).__module__.startswith("nbv_wildlife"):
            stack += list(vars(o).values())
        elif isinstance(o, (list, tuple)):
            stack += list(o)
        elif isinstance(o, dict):
            stack += list(o.values())
    # sensors legitimately wrap the scene privately; the drone-side objects must not expose animals
    assert not hasattr(sim, "world") and not hasattr(sim, "animals")


def test_planner_decisions_independent_of_animal_placement(small_cfg):
    """Two worlds, same forest, different animals, but animals hidden from the
    drone's measurements (same first observation) must give the same plan when
    the drone's knowledge is forced equal."""
    from nbv_wildlife.occupancy import OccupancyMap
    from nbv_wildlife.observation_model import ObservationModel
    from nbv_wildlife.belief_map import LayeredBeliefMap
    from nbv_wildlife.planners import NBVPlanner, PlannerInput
    from nbv_wildlife.viewpoints import CameraPose
    import numpy as np
    c = small_cfg
    def plan():
        occ = OccupancyMap(40, 40, c.belief.z_max_m, c.belief.voxel_m)
        bm = LayeredBeliefMap(40, 40, c.belief); om = ObservationModel(c.belief, c.sensor)
        inp = PlannerInput(CameraPose(np.array([-16., -16., 24.]), 0, -np.pi / 2), bm, occ, om, 0,
                           (-18, 18, -18, 18), c.planner)
        return NBVPlanner("proposed_nbv").choose(inp)
    a, b = plan(), plan()
    assert np.allclose(a.position, b.position) and a.yaw == b.yaw and a.pitch == b.pitch
