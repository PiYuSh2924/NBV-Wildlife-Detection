from __future__ import annotations
import numpy as np
from nbv_wildlife.viewpoints import CameraPose, generate_neighbor_positions
from nbv_wildlife.belief import binary_entropy
from nbv_wildlife.camera_geometry import camera_basis_from_yaw_pitch


class PerceptionDrivenNBVPlanner:
    """
    Local NBV planner using only the belief map and accumulated LiDAR map.
    It receives no environment mesh, sensor ray-casting scene, target list,
    target centers, target IDs, or ground-truth visibility.
    """
    def __init__(self, belief, lidar_map, horizontal_fov_rad=np.deg2rad(60.0),
                 vertical_fov_rad=np.deg2rad(45.0), step_size=5.0,
                 bounds=(-14, 14, -14, 14), connectivity=8,
                 geometry_weight=0.25, information_weight=0.75,
                 travel_weight=0.045, revisit_penalty=0.12, shortlist=5):
        self.belief, self.lidar_map = belief, lidar_map
        self.hfov, self.vfov = float(horizontal_fov_rad), float(vertical_fov_rad)
        self.step_size, self.bounds, self.connectivity = step_size, bounds, connectivity
        self.geometry_weight, self.information_weight = geometry_weight, information_weight
        self.travel_weight, self.revisit_penalty = travel_weight, revisit_penalty
        self.shortlist = int(shortlist)
        self.visited = set()
        self.last_candidates = []

    @staticmethod
    def _key(p):
        return tuple(np.round(np.asarray(p), 1))

    def choose(self, current_pose):
        # Candidate set combines immediate reachable neighbors with a coarse
        # global frontier grid. This prevents a purely local greedy planner
        # from cycling near one corner while large parts of the forest remain
        # unexplored. Every candidate is still scored from belief + LiDAR map.
        positions = generate_neighbor_positions(
            current_pose.position, self.step_size, self.bounds, self.connectivity)
        xmin, xmax, ymin, ymax = self.bounds
        xs = np.arange(xmin, xmax + 0.5 * self.step_size, self.step_size)
        ys = np.arange(ymin, ymax + 0.5 * self.step_size, self.step_size)
        for x in xs:
            for y in ys:
                positions.append(np.array([x, y, current_pose.position[2]], dtype=float))
        # Never deliberately select an already visited horizontal viewpoint.
        unique = {}
        for pos in positions:
            key = self._key(pos)
            if key not in self.visited and key != self._key(current_pose.position):
                unique[key] = np.asarray(pos, dtype=float)
        positions = list(unique.values())
        candidates = []
        entropy = binary_entropy(self.belief.probability)
        for pos in positions:
            heading = float(np.arctan2(pos[1]-current_pose.position[1],
                                       pos[0]-current_pose.position[0]))
            for yaw_offset in (-np.pi/4, 0.0, np.pi/4):
                yaw = (heading + yaw_offset + np.pi) % (2*np.pi) - np.pi
                for pitch in (-np.pi/2, -np.pi/3, -np.pi/4):
                    pose = CameraPose(pos.copy(), yaw, pitch)
                    predicted = self.lidar_map.visible_ground_cells(
                        pose, self.hfov, self.vfov, require_ground_coverage=False)
                    unseen = predicted & (~self.belief.ever_observed)
                    coverage_gain = int(np.sum(unseen))
                    information_gain = float(np.sum(entropy * unseen))
                    # Zero gain stays zero: do not manufacture an information
                    # bonus for revisiting already-observed cells. The mission
                    # controller separately stops after sustained lack of progress.
                    travel = float(np.linalg.norm(pos-current_pose.position))
                    revisit = False
                    coverage_norm = coverage_gain / max(len(self.belief.centers), 1)
                    info_norm = information_gain / max(len(self.belief.centers), 1)
                    score = (self.information_weight * info_norm +
                             self.geometry_weight * coverage_norm)
                    score -= self.travel_weight * travel / max(self.step_size, 1e-6)
                    candidates.append({
                        "score": float(score), "information_gain": information_gain,
                        "geometry_gain": coverage_gain, "pose": pose,
                        "observable": predicted, "travel": travel,
                        "revisit": revisit,
                    })
        candidates.sort(key=lambda item: item["score"], reverse=True)
        self.last_candidates = candidates[:8]
        return candidates[0] if candidates else None
