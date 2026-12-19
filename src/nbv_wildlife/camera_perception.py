from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import cv2


@dataclass
class ImageDetection:
    bbox_xyxy: tuple[int, int, int, int]
    confidence: float
    estimated_ground_position: np.ndarray
    class_name: str = "wildlife_proxy"
    area_px: int = 0


class ImageBasedWildlifeDetector:
    """
    Simple, transparent image-based detector for the synthetic scene.
    It receives only an RGB image and camera calibration/pose. It never
    receives target objects, target IDs, or ground-truth coordinates.
    The color marker is a synthetic proxy, not a trained wildlife detector.
    """
    def __init__(self, min_area_px=18, red_threshold=135):
        self.min_area_px = int(min_area_px)
        self.red_threshold = int(red_threshold)

    def detect(self, rgb_image, pose, camera_basis, horizontal_fov_deg=60.0):
        image = np.asarray(rgb_image)
        if image.ndim != 3 or image.shape[2] < 3:
            raise ValueError("Expected an RGB image with 3 channels")
        h, w = image.shape[:2]
        r, g, b = image[:, :, 0], image[:, :, 1], image[:, :, 2]
        # Animal proxies are rendered unlit in saturated magenta.
        mask = ((r > self.red_threshold) & (g < 125) & (b > 140) &
                (r.astype(np.int16) > g.astype(np.int16) * 1.35))
        mask = (mask.astype(np.uint8) * 255)
        open_kernel = np.ones((3, 3), np.uint8)
        close_kernel = np.ones((7, 7), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
        components = []
        for label in range(1, count):
            x, y, bw, bh, area = stats[label]
            if area >= self.min_area_px:
                components.append([int(x), int(y), int(x+bw), int(y+bh), int(area)])
        # Join nearby fragments (e.g. body/head/legs separated by rasterization).
        merged = True
        while merged:
            merged = False
            output = []
            while components:
                current = components.pop(0)
                changed = True
                while changed:
                    changed = False
                    keep = []
                    for other in components:
                        gap_x = max(0, other[0]-current[2], current[0]-other[2])
                        gap_y = max(0, other[1]-current[3], current[1]-other[3])
                        if gap_x <= 20 and gap_y <= 20:
                            current = [min(current[0], other[0]), min(current[1], other[1]),
                                       max(current[2], other[2]), max(current[3], other[3]),
                                       current[4] + other[4]]
                            changed = merged = True
                        else:
                            keep.append(other)
                    components = keep
                output.append(current)
            components = output
        fx = w / (2.0 * np.tan(np.deg2rad(horizontal_fov_deg) / 2.0))
        vfov = 2.0 * np.arctan(np.tan(np.deg2rad(horizontal_fov_deg) / 2.0) * h / w)
        fy = h / (2.0 * np.tan(vfov / 2.0))
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        right, up, forward = camera_basis(pose.yaw, pose.pitch)
        detections = []
        for x, y, x2, y2, area in components:
            bw, bh = x2-x, y2-y
            # Bottom-centre of the merged image component is the ground contact cue.
            u = float(x + bw / 2.0)
            v = float(y + bh - 1)
            ray = forward + ((u - cx) / fx) * right + ((cy - v) / fy) * up
            ray /= max(np.linalg.norm(ray), 1e-12)
            if ray[2] >= -1e-5:
                continue
            distance = -float(pose.position[2]) / float(ray[2])
            if distance <= 0 or distance > 100:
                continue
            estimate = np.asarray(pose.position, dtype=float) + distance * ray
            estimate[2] = 0.0
            # Confidence is a deterministic image-quality proxy, not calibrated probability.
            confidence = float(np.clip(0.45 + 0.5 * min(area / 500.0, 1.0), 0.45, 0.95))
            detections.append(ImageDetection(
                bbox_xyxy=(int(x), int(y), int(x2), int(y2)),
                confidence=confidence,
                estimated_ground_position=estimate,
                area_px=int(area),
            ))
        return detections


class UnreliableDetector:
    """Wraps the proxy detector with the two ways a real one fails: it misses small targets,
    and it reports animals that are not there. Both depend only on the image and the pose."""

    def __init__(self, detector, half_area_px, false_alarms_per_image, rng):
        self.detector, self.half_area_px = detector, float(half_area_px)
        self.false_alarms, self.rng = float(false_alarms_per_image), rng

    def p_detect(self, area_px):
        """Rises smoothly with size: 0.2 at half of half_area_px, 0.5 at it, 0.8 at twice it."""
        if self.half_area_px <= 0:
            return 1.0
        return area_px ** 2 / (area_px ** 2 + self.half_area_px ** 2)

    def detect(self, rgb_image, pose, camera_basis, horizontal_fov_deg=60.0):
        found = [d for d in self.detector.detect(rgb_image, pose, camera_basis, horizontal_fov_deg)
                 if self.rng.random() < self.p_detect(d.area_px)]
        h, w = np.asarray(rgb_image).shape[:2]
        for _ in range(self.rng.poisson(self.false_alarms)):
            blob = np.zeros((h, w, 3), np.uint8)
            x, y = int(self.rng.integers(0, w - 14)), int(self.rng.integers(0, h - 10))
            blob[y:y + 10, x:x + 14] = (235, 10, 199)
            found += self.detector.detect(blob, pose, camera_basis, horizontal_fov_deg)
        return found


def draw_detections(rgb_image, detections):
    out = np.asarray(rgb_image).copy()
    for det in detections:
        x1, y1, x2, y2 = det.bbox_xyxy
        cv2.rectangle(out, (x1, y1), (x2, y2), (30, 255, 60), 2)
        cv2.putText(out, f"proxy {det.confidence:.2f}", (x1, max(16, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 255, 60), 1, cv2.LINE_AA)
    return out
