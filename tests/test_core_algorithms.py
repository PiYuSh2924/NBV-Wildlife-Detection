from types import SimpleNamespace
import numpy as np

from nbv_wildlife.belief import GroundBeliefMap
from nbv_wildlife.camera_geometry import camera_basis_from_yaw_pitch
from nbv_wildlife.lidar_mapping import LidarPointMap
from nbv_wildlife.camera_perception import ImageBasedWildlifeDetector


def test_negative_evidence_only_changes_observable_cells():
    belief = GroundBeliefMap(width=4, depth=4, cell_size=1, prior=0.1)
    before = belief.probability.copy()
    observable = np.zeros(len(before), dtype=bool)
    observable[:3] = True
    belief.update(observable, [])
    assert np.all(belief.probability[:3] < before[:3])
    assert np.allclose(belief.probability[3:], before[3:])


def test_image_detector_uses_pixels_and_returns_ground_estimate():
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    image[220:300, 300:390] = [235, 10, 199]
    pose = SimpleNamespace(position=np.array([0., 0., 16.]),
                           yaw=0.0, pitch=-np.pi/2)
    detector = ImageBasedWildlifeDetector(min_area_px=18)
    detections = detector.detect(image, pose, camera_basis_from_yaw_pitch, 60.0)
    assert len(detections) == 1
    assert detections[0].bbox_xyxy == (300, 220, 390, 300)
    assert np.isclose(detections[0].estimated_ground_position[2], 0.0)


def test_lidar_map_requires_ground_returns_for_negative_evidence():
    lidar_map = LidarPointMap(width=4, depth=4, cell_size=1)
    pose = SimpleNamespace(position=np.array([0., 0., 16.]),
                           yaw=0.0, pitch=-np.pi/2)
    predicted = lidar_map.visible_ground_cells(
        pose, np.deg2rad(60), np.deg2rad(45), require_ground_coverage=False)
    actual = lidar_map.visible_ground_cells(
        pose, np.deg2rad(60), np.deg2rad(45), require_ground_coverage=True)
    assert predicted.any()
    assert not actual.any()


def test_lidar_mapped_obstacle_blocks_camera_ground_ray():
    lidar_map = LidarPointMap(width=4, depth=4, cell_size=1)
    pose = SimpleNamespace(position=np.array([0., 0., 16.]),
                           yaw=0.0, pitch=-np.pi/2)
    ground = np.column_stack([
        lidar_map.ground_centers[:, :2],
        np.full(len(lidar_map.ground_centers), 0.05)])
    idx = 5
    cell = lidar_map.ground_centers[idx]
    obstacle = pose.position + 0.5 * (cell - pose.position)
    lidar_map.update(np.vstack([ground, obstacle]))
    visible = lidar_map.visible_ground_cells(
        pose, np.deg2rad(60), np.deg2rad(45), require_ground_coverage=True)
    assert not visible[idx]
