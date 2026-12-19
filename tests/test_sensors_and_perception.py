import numpy as np
from nbv_wildlife.camera_geometry import camera_basis_from_yaw_pitch
from nbv_wildlife.camera_perception import ImageBasedWildlifeDetector
from nbv_wildlife.sensors import RaycastRGBCamera, Mid360Lidar
from nbv_wildlife.viewpoints import CameraPose


def _clear_animal_pose(world):
    """A nadir pose above an animal whose line of sight is truly unobstructed."""
    for a in world.animals:
        for alt in (24.0, 18.0):
            pose = CameraPose(np.array([a.center[0], a.center[1], alt]), 0.0, -np.pi / 2)
            if world.distance_to_geometry(np.array([[a.center[0], a.center[1], z] for z in np.linspace(2, alt, 8)])).min() > 1.0:
                return a, pose
    return None, None


def test_render_shape_dtype(small_world, small_cfg):
    cam = RaycastRGBCamera(small_world, small_cfg.sensor)
    img = cam.render(small_world.start_pose())
    assert img.shape == (small_cfg.sensor.image_height, small_cfg.sensor.image_width, 3) and img.dtype == np.uint8


def test_detector_localises_visible_animal_from_pixels_only(sparse_world, small_cfg):
    small_world = sparse_world
    a, pose = _clear_animal_pose(small_world)
    assert a is not None, "fixture world has no animal with clear overhead view"
    img = RaycastRGBCamera(small_world, small_cfg.sensor).render(pose)
    det = ImageBasedWildlifeDetector(min_area_px=small_cfg.sensor.min_blob_area_px)
    dets = det.detect(img, pose, camera_basis_from_yaw_pitch, small_cfg.sensor.hfov_deg)
    assert len(dets) >= 1
    err = min(np.linalg.norm(np.asarray(d.estimated_ground_position)[:2] - a.center[:2]) for d in dets)
    assert err < 1.5, f"localisation error {err:.2f} m (renderer/detector projection mismatch?)"


def test_detector_sees_nothing_in_image_without_animals(small_cfg):
    img = np.full((small_cfg.sensor.image_height, small_cfg.sensor.image_width, 3), (50, 100, 40), np.uint8)
    det = ImageBasedWildlifeDetector(min_area_px=small_cfg.sensor.min_blob_area_px)
    assert det.detect(img, CameraPose(np.array([0., 0., 20.]), 0, -np.pi / 2), camera_basis_from_yaw_pitch, 60.0) == []


def test_lidar_returns_lie_on_real_geometry_and_in_range(small_world, small_cfg):
    lid = Mid360Lidar(small_world, small_cfg.sensor)
    pose = CameraPose(np.array([0., 0., 20.]), 0.3, -np.pi / 2)
    s = lid.scan(pose)
    assert len(s.hits) > 100
    assert np.linalg.norm(s.hits - s.origin, axis=1).max() <= small_cfg.sensor.lidar_range_m + 1e-6
    assert small_world.distance_to_geometry(s.hits).max() < 0.05          # points are ON surfaces
    el = np.rad2deg(np.arcsin((s.hits - s.origin)[:, 2] / np.linalg.norm(s.hits - s.origin, axis=1)))
    assert el.min() >= -52.5 and el.max() <= 7.5                          # inverted-mount envelope
    assert s.n_rays == small_cfg.sensor.lidar_azimuth_samples * small_cfg.sensor.lidar_elevation_samples
