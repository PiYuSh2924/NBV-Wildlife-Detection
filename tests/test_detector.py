from types import SimpleNamespace
import numpy as np

from nbv_wildlife.camera_geometry import camera_basis_from_yaw_pitch
from nbv_wildlife.camera_perception import ImageBasedWildlifeDetector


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
