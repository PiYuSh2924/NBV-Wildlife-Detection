import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def function_args(path, class_name, function_name):
    tree = ast.parse((ROOT / path).read_text(encoding="utf8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == function_name:
                    return [a.arg for a in item.args.args]
    raise AssertionError(f"{class_name}.{function_name} not found")


def test_planner_has_no_ground_truth_target_argument():
    args = function_args("src/nbv_wildlife/planner_perception.py",
                         "PerceptionDrivenNBVPlanner", "__init__")
    assert "targets" not in args
    assert "target_positions" not in args
    assert "engine" not in args
    planner_source = (ROOT / "src/nbv_wildlife/planner_perception.py").read_text(encoding="utf8")
    assert "from nbv_wildlife.environment" not in planner_source
    assert "from nbv_wildlife.targets" not in planner_source


def test_image_detector_accepts_pixels_not_target_objects():
    args = function_args("src/nbv_wildlife/camera_perception.py",
                         "ImageBasedWildlifeDetector", "detect")
    assert "rgb_image" in args
    assert "targets" not in args
    assert "target_positions" not in args


def test_lidar_map_is_built_from_returns_only():
    source = (ROOT / "src/nbv_wildlife/lidar_mapping.py").read_text(encoding="utf8")
    assert "def update(self, points)" in source
    assert "targets" not in source
    assert "forest" not in source.lower()


def test_rgb_renderer_accepts_pose_not_target_objects():
    args = function_args("src/nbv_wildlife/sensor_pipeline.py",
                         "RGBSceneCamera", "render")
    assert "pose" in args
    assert "targets" not in args


def test_legacy_oracle_sensor_is_explicitly_separated():
    assert (ROOT / "src/nbv_wildlife/sensor_oracle_legacy.py").exists()
    public_sensor = (ROOT / "src/nbv_wildlife/sensor.py").read_text(encoding="utf8")
    assert "sensor_pipeline" in public_sensor
    assert "compute_target_visibility" not in public_sensor
