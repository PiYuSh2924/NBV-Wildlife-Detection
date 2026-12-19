from __future__ import annotations
import os
import sys
import time
import traceback
import argparse
import numpy as np
import open3d as o3d
import cv2

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from nbv_wildlife.environment import create_forest, create_ground
from nbv_wildlife.targets import generate_random_targets
from nbv_wildlife.viewpoints import CameraPose
from nbv_wildlife.visibility import VisibilityEngine
from nbv_wildlife.wildlife_models import create_wildlife_model, create_drone_model
from nbv_wildlife.sensor_pipeline import RGBSceneCamera, Mid360ReferenceLidar
from nbv_wildlife.camera_perception import ImageBasedWildlifeDetector, draw_detections
from nbv_wildlife.belief import GroundBeliefMap
from nbv_wildlife.planner_perception import PerceptionDrivenNBVPlanner
from nbv_wildlife.camera_geometry import camera_basis_from_yaw_pitch
from nbv_wildlife.lidar_mapping import LidarPointMap


class TrackManager:
    """Online data association using only image-derived position estimates."""
    def __init__(self, association_radius=2.5):
        self.association_radius = association_radius
        self.tracks = []

    def update(self, detections):
        for det in detections:
            p = np.asarray(det.estimated_ground_position, dtype=float)
            if not self.tracks:
                self.tracks.append({"position": p.copy(), "hits": 1,
                                    "confidence": det.confidence})
                continue
            distances = [np.linalg.norm(t["position"][:2] - p[:2]) for t in self.tracks]
            idx = int(np.argmin(distances))
            if distances[idx] <= self.association_radius:
                track = self.tracks[idx]
                track["position"] = 0.65 * track["position"] + 0.35 * p
                track["hits"] += 1
                track["confidence"] = max(track["confidence"], det.confidence)
            else:
                self.tracks.append({"position": p.copy(), "hits": 1,
                                    "confidence": det.confidence})


class EvaluationOnly:
    """Ground-truth comparison is isolated here; never passed to the planner."""
    def __init__(self, targets, match_radius=3.0):
        self._truth = [(int(t.target_id), np.asarray(t.center, dtype=float).copy())
                       for t in targets]
        self.match_radius = float(match_radius)
        self.matched_ids = set()

    def evaluate(self, tracks):
        available = set(i for i, _ in self._truth) - self.matched_ids
        for track in tracks:
            p = np.asarray(track["position"])
            options = [(np.linalg.norm(p[:2] - truth[:2]), tid)
                       for tid, truth in self._truth if tid in available]
            if options:
                distance, tid = min(options)
                if distance <= self.match_radius:
                    self.matched_ids.add(tid)
                    available.remove(tid)
        return len(self.matched_ids), len(self._truth)


class Open3DGUIAdapter:
    """Small adapter so the simulation logic can run inside one Open3D GUI window."""
    def __init__(self, window, scene_widget, scene):
        self.window, self.scene_widget, self.scene = window, scene_widget, scene
        self.names = {}
        self.counter = 0

    def _name(self, geom):
        key = id(geom)
        if key not in self.names:
            self.names[key] = f"geometry_{self.counter}"
            self.counter += 1
        return self.names[key]

    @staticmethod
    def _has_renderable_data(geom):
        """Open3D's renderer rejects empty geometries (vertexCount == 0)."""
        if isinstance(geom, o3d.geometry.PointCloud):
            return len(geom.points) > 0
        if isinstance(geom, o3d.geometry.LineSet):
            return len(geom.points) > 0 and len(geom.lines) > 0
        if isinstance(geom, o3d.geometry.TriangleMesh):
            return len(geom.vertices) > 0 and len(geom.triangles) > 0
        # Keep support for other legacy geometry types, where possible.
        if hasattr(geom, "points"):
            return len(geom.points) > 0
        return True

    def add_geometry(self, geom, reset_bounding_box=False):
        name = self._name(geom)
        if self.scene.has_geometry(name):
            self.scene.remove_geometry(name)
        # Empty LiDAR clouds and the initial one-point/no-segment path are
        # expected at startup. Defer adding them until the first real update.
        if not self._has_renderable_data(geom):
            return
        material = o3d.visualization.rendering.MaterialRecord()
        if isinstance(geom, o3d.geometry.PointCloud):
            material.shader = "defaultUnlit"
            material.point_size = 3.0
        else:
            material.shader = "defaultLit"
        self.scene.add_geometry(name, geom, material)

    def remove_geometry(self, geom, reset_bounding_box=False):
        name = self._name(geom)
        if self.scene.has_geometry(name):
            self.scene.remove_geometry(name)

    def update_geometry(self, geom):
        self.add_geometry(geom, reset_bounding_box=False)


class InteractiveNBVSimulation:
    def __init__(self, args):
        self.args = args
        self.width = args.width
        self.depth = args.depth
        self.forest = create_forest(self.width, self.depth, args.trees, args.forest_seed)
        self.ground = create_ground(self.width, self.depth)
        self.targets = generate_random_targets(
            width=self.width, depth=self.depth, num_targets=args.targets,
            seed=args.target_seed, samples_per_axis=4)
        self.animal_meshes = [
            create_wildlife_model(t.center, t.dimensions) for t in self.targets
        ]
        # The sensor simulator sees forest, ground and wildlife surfaces.
        # The planner does not receive
        # this mesh/engine; it receives only the accumulated LiDARPointMap.
        sensor_mesh = self.forest.combined_mesh + self.ground
        for animal_mesh in self.animal_meshes:
            sensor_mesh += animal_mesh
        sensor_mesh.compute_vertex_normals()
        self.sensor_engine = VisibilityEngine(sensor_mesh,
                                               horizontal_fov_deg=args.hfov,
                                               vertical_fov_deg=args.vfov)
        self.camera = RGBSceneCamera(args.image_width, args.image_height, args.hfov)
        self._build_camera_scene()
        self.lidar = Mid360ReferenceLidar(self.sensor_engine, args.lidar_azimuth,
                                          args.lidar_elevation, args.lidar_range)
        self.lidar_map = LidarPointMap(self.width, self.depth, args.cell_size)
        self.detector = ImageBasedWildlifeDetector()
        self.start_pose = CameraPose(np.array([-self.width/2 + 1.0,
                                                -self.depth/2 + 1.0,
                                                args.altitude], dtype=float),
                                     0.0, -np.pi/2)
        self.pose = CameraPose(self.start_pose.position.copy(),
                               self.start_pose.yaw, self.start_pose.pitch)
        self.belief = GroundBeliefMap(self.width, self.depth, args.cell_size)
        # Planner constructor intentionally receives no target list or target geometry.
        self.planner = PerceptionDrivenNBVPlanner(
            self.belief, self.lidar_map,
            horizontal_fov_rad=np.deg2rad(args.hfov),
            vertical_fov_rad=np.deg2rad(args.vfov),
            step_size=args.step_size,
            bounds=(-self.width/2+1, self.width/2-1,
                    -self.depth/2+1, self.depth/2-1))
        self.planner.visited.add(self.planner._key(self.pose.position))
        self.tracks = TrackManager()
        self.evaluator = EvaluationOnly(self.targets)
        self.frame = 0
        self.paused = True
        self.show_truth = True
        self.show_lidar = True
        self.show_candidates = True
        self.show_belief = False
        self.show_camera = False
        self.speed = args.speed
        self.motion = None
        self.next_decision_at = 0.0
        self.vis = None
        self.drone = create_drone_model(self.pose.position)
        self.drone_center = self.pose.position.copy()
        self.drone_yaw = self.pose.yaw
        self.path = o3d.geometry.LineSet()
        self.path.points = o3d.utility.Vector3dVector([self.pose.position.copy()])
        self.path.lines = o3d.utility.Vector2iVector([])
        self.path.colors = o3d.utility.Vector3dVector([])
        self.lidar_cloud = o3d.geometry.PointCloud()
        self.belief_cloud = o3d.geometry.PointCloud()
        self._refresh_belief_cloud()
        self.candidate_geometries = []
        self.step_count = 0
        self.last_rgb = None
        self.mission_complete = False
        self.total_distance = 0.0
        self.last_detection_count = 0
        self.last_found = 0
        self.last_total = len(self.targets)
        self.last_nbv_score = 0.0
        self.last_information_gain = 0.0
        self.stagnant_observations = 0
        self.last_new_ground_cells = 0
        self.stop_reason = ""

    def _build_camera_scene(self):
        self.camera.add_mesh("ground", self.ground, color=(0.20, 0.17, 0.12))
        for i, mesh in enumerate(self.forest.tree_meshes):
            self.camera.add_mesh(f"tree_{i}", mesh)
        for i, mesh in enumerate(self.animal_meshes):
            self.camera.add_mesh(f"wildlife_{i}", mesh, color=(0.92, 0.04, 0.78), unlit=True)

    def _print_controls(self):
        print("\n" + "="*68)
        print("NBV FOR WILDLIFE DETECTION — INTERACTIVE SIMULATION")
        print("="*68)
        print("SPACE : start / pause     N : execute one NBV decision")
        print("G     : toggle ground-truth animal models")
        print("L     : toggle LiDAR point cloud")
        print("B     : toggle belief-map heat points")
        print("V     : toggle candidate viewpoints")
        print("C     : toggle RGB camera preview window")
        print("+/-   : simulation speed  R : reset")
        print("The planner receives only the belief map and accumulated LiDAR map.")
        print("="*68 + "\n")

    def _refresh_belief_cloud(self):
        self.belief_cloud.points = o3d.utility.Vector3dVector(self.belief.centers.copy())
        p = self.belief.probability
        # Blue = low target belief; red = high target belief.
        colors = np.column_stack([p, 0.15 + 0.25*(1.0-p), 1.0-p])
        self.belief_cloud.colors = o3d.utility.Vector3dVector(
            np.clip(colors, 0.0, 1.0))

    def _update_path(self, position):
        pts = np.asarray(self.path.points)
        pts = np.vstack([pts, np.asarray(position, dtype=float)])
        lines = np.asarray([[i, i+1] for i in range(len(pts)-1)], dtype=np.int32)
        self.path.points = o3d.utility.Vector3dVector(pts)
        self.path.lines = o3d.utility.Vector2iVector(lines)
        self.path.colors = o3d.utility.Vector3dVector(
            np.tile(np.array([[0.95, 0.78, 0.12]]), (len(lines), 1)))
        if self.vis:
            self.vis.update_geometry(self.path)

    def _update_candidates(self):
        if not self.vis:
            return
        for geom in self.candidate_geometries:
            self.vis.remove_geometry(geom, reset_bounding_box=False)
        self.candidate_geometries = []
        if not self.show_candidates:
            return
        for rank, item in enumerate(self.planner.last_candidates[:6]):
            p = item["pose"].position
            marker = o3d.geometry.TriangleMesh.create_sphere(radius=0.18 + 0.025*(6-rank))
            marker.paint_uniform_color([0.10, 0.78, 0.90])
            marker.translate(p)
            marker.compute_vertex_normals()
            self.candidate_geometries.append(marker)
            self.vis.add_geometry(marker, reset_bounding_box=False)

    def _observe_and_plan(self):
        if self.mission_complete:
            return
        # 1) Camera sees rendered pixels, not target objects.
        # The detector receives only the rendered RGB image and camera pose.
        rgb = self.camera.render(self.pose, camera_basis_from_yaw_pitch)
        detections = self.detector.detect(
            rgb, self.pose, camera_basis_from_yaw_pitch, self.args.hfov)
        self.last_rgb = draw_detections(rgb, detections)
        self.last_detection_count = len(detections)
        # 2) LiDAR returns update the drone's map. The planner sees only this map.
        lidar_points = self.lidar.capture(self.pose)
        new_voxels = self.lidar_map.update(lidar_points)
        # 3) Negative evidence is accepted only where LiDAR has measured ground
        # and the accumulated map does not indicate an intervening obstacle.
        observable = self.lidar_map.visible_ground_cells(
            self.pose, np.deg2rad(self.args.hfov), np.deg2rad(self.args.vfov),
            require_ground_coverage=True)
        previously_observed = self.belief.ever_observed.copy()
        self.belief.update(observable, detections)
        new_ground_cells = int(np.count_nonzero(
            self.belief.ever_observed & ~previously_observed))
        self.last_new_ground_cells = new_ground_cells
        self._refresh_belief_cloud()
        if self.vis and self.show_belief:
            self.vis.update_geometry(self.belief_cloud)
        self.lidar_cloud.points = o3d.utility.Vector3dVector(lidar_points)
        if self.vis and self.show_lidar:
            self.vis.update_geometry(self.lidar_cloud)
        # 4) Update image-derived tracks. Ground truth is consulted only by evaluator.
        self.tracks.update(detections)
        found, total = self.evaluator.evaluate(self.tracks.tracks)
        previous_found = self.last_found
        self.last_found, self.last_total = found, total
        new_animal_found = found > previous_found

        # Count progress from actual sensor/map updates, not planner scores.
        # Ignore tiny voxel changes caused by ray-sampling differences.
        # Repeated detections of an already tracked animal do not reset stagnation.
        meaningful_voxel_gain = new_voxels >= max(5, int(0.01 * len(lidar_points)))
        if meaningful_voxel_gain or new_ground_cells > 0 or new_animal_found:
            self.stagnant_observations = 0
        else:
            self.stagnant_observations += 1

        # 5) Enforce finite mission and no-progress stopping conditions. The final observation is
        # evaluated, but no further NBV action is requested after the budget.
        if self.step_count + 1 >= self.args.max_observations:
            self.frame += 1
            self.step_count += 1
            self.mission_complete = True
            self.paused = True
            print(f"MISSION COMPLETE: observation budget reached ({self.step_count}/"
                  f"{self.args.max_observations}). Unique animals detected: {found}/{total}.")
            self.stop_reason = "observation budget reached"
            self._update_dashboard()
            return
        if self.stagnant_observations >= self.args.no_progress_limit:
            self.frame += 1
            self.step_count += 1
            self.mission_complete = True
            self.paused = True
            self.stop_reason = (
                f"no measurable progress for {self.stagnant_observations} "
                "consecutive observations"
            )
            print(f"MISSION COMPLETE: {self.stop_reason}. "
                  f"Unique animals detected: {found}/{total}.")
            self._update_dashboard()
            return
        # 6) Planner chooses from current belief and map only.
        choice = self.planner.choose(self.pose)
        self.frame += 1
        self.step_count += 1
        entropy_mean = float(np.mean(self.belief.entropy()))
        print(
            f"Step {self.step_count:02d} | pose=({self.pose.position[0]:5.1f},"
            f"{self.pose.position[1]:5.1f},{self.pose.position[2]:4.1f}) "
            f"| image detections={len(detections):2d} | unique GT matched={found}/{total} "
            f"| belief entropy={entropy_mean:.3f} | LiDAR returns={len(lidar_points)} "
            f"| new map voxels={new_voxels} | mapped voxels={self.lidar_map.number_of_voxels}"
        )
        if choice is None:
            self.stop_reason = "planner found no candidate with positive unexplored-cell gain"
            print(f"MISSION COMPLETE: {self.stop_reason}.")
            self.mission_complete = True
            self.paused = True
            self._update_dashboard()
            return
        self.last_nbv_score = float(choice["score"])
        self.last_information_gain = float(choice["information_gain"])
        self._update_dashboard()
        self._update_candidates()
        self.motion = {
            "start": self.pose.position.copy(),
            "target": choice["pose"].position.copy(),
            "start_yaw": self.pose.yaw,
            "target_yaw": choice["pose"].yaw,
            "start_pitch": self.pose.pitch,
            "target_pitch": choice["pose"].pitch,
            "started": time.monotonic(),
            "duration": max(0.35, 0.85 / max(self.speed, 0.2)),
            "choice": choice,
        }
        print(f"   -> NBV score={choice['score']:.5f} | information gain="
              f"{choice['information_gain']:.2f} | geometry gain={choice['geometry_gain']} "
              f"| travel={choice['travel']:.1f}m")

    def _finish_motion(self):
        choice = self.motion["choice"]
        self.total_distance += float(np.linalg.norm(choice["pose"].position - self.pose.position))
        self.pose = CameraPose(choice["pose"].position.copy(),
                               choice["pose"].yaw, choice["pose"].pitch)
        self.planner.visited.add(self.planner._key(self.pose.position))
        self._update_path(self.pose.position)
        self.motion = None
        self.next_decision_at = time.monotonic() + 0.12
        if self.total_distance >= self.args.max_distance:
            self.mission_complete = True
            self.paused = True
            self.stop_reason = f"flight-distance budget reached ({self.total_distance:.1f} m)"
            print(f"MISSION COMPLETE: {self.stop_reason}.")
            self._update_dashboard()

    def _rotate_drone_to(self, yaw):
        delta = (float(yaw) - self.drone_yaw + np.pi) % (2*np.pi) - np.pi
        if abs(delta) > 1e-8:
            c, s = np.cos(delta), np.sin(delta)
            rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            self.drone.rotate(rotation, center=self.drone_center)
            self.drone_yaw = float(yaw)

    def _animate(self, vis):
        now = time.monotonic()
        if self.paused or self.mission_complete:
            return False
        if self.motion is None:
            if now >= self.next_decision_at:
                self._observe_and_plan()
                return True
            return False
        motion = self.motion
        alpha = min(1.0, (now - motion["started"]) / motion["duration"])
        new = motion["start"] * (1-alpha) + motion["target"] * alpha
        self.drone.translate(new - self.drone_center)
        self.drone_center = new.copy()
        yaw_delta = (motion["target_yaw"] - motion["start_yaw"] + np.pi) % (2*np.pi) - np.pi
        self._rotate_drone_to(motion["start_yaw"] + alpha * yaw_delta)
        vis.update_geometry(self.drone)
        if alpha >= 1.0:
            self._finish_motion()
        return True

    def _single_step(self, vis):
        if self.mission_complete or self.motion is not None:
            return
        self._observe_and_plan()
        if self.motion is not None:
            # A single-step command completes the selected leg immediately.
            target = self.motion["target"]
            self.drone.translate(target - self.drone_center)
            self.drone_center = target.copy()
            self._rotate_drone_to(self.motion["target_yaw"])
            vis.update_geometry(self.drone)
            self._finish_motion()

    def _toggle_truth(self, vis):
        self.show_truth = not self.show_truth
        for mesh in self.animal_meshes:
            if self.show_truth:
                vis.add_geometry(mesh, reset_bounding_box=False)
            else:
                vis.remove_geometry(mesh, reset_bounding_box=False)
        return False

    def _toggle_lidar(self, vis):
        self.show_lidar = not self.show_lidar
        if self.show_lidar:
            vis.add_geometry(self.lidar_cloud, reset_bounding_box=False)
        else:
            vis.remove_geometry(self.lidar_cloud, reset_bounding_box=False)
        return False

    def _toggle_belief(self, vis):
        self.show_belief = not self.show_belief
        if self.show_belief:
            vis.add_geometry(self.belief_cloud, reset_bounding_box=False)
        else:
            vis.remove_geometry(self.belief_cloud, reset_bounding_box=False)
        return False

    def _toggle_candidates(self, vis):
        self.show_candidates = not self.show_candidates
        self._update_candidates()
        return False

    def _toggle_camera(self, vis):
        # Camera preview remains available in self.last_rgb for later HUD integration.
        self.show_camera = not self.show_camera
        return False

    def _reset(self, vis):
        self.pose = CameraPose(self.start_pose.position.copy(),
                               self.start_pose.yaw, self.start_pose.pitch)
        self.drone.translate(self.pose.position - self.drone_center)
        self.drone_center = self.pose.position.copy()
        self._rotate_drone_to(self.start_pose.yaw)
        self.belief = GroundBeliefMap(self.width, self.depth, self.args.cell_size)
        self.lidar_map = LidarPointMap(self.width, self.depth, self.args.cell_size)
        self.planner = PerceptionDrivenNBVPlanner(
            self.belief, self.lidar_map,
            horizontal_fov_rad=np.deg2rad(self.args.hfov),
            vertical_fov_rad=np.deg2rad(self.args.vfov),
            step_size=self.args.step_size,
            bounds=(-self.width/2+1, self.width/2-1,
                    -self.depth/2+1, self.depth/2-1))
        self.planner.visited.add(self.planner._key(self.pose.position))
        self.tracks = TrackManager()
        self.evaluator = EvaluationOnly(self.targets)
        self.frame = self.step_count = 0
        self.motion = None
        self.mission_complete = False
        self.total_distance = 0.0
        self.last_detection_count = 0
        self.last_found = 0
        self.last_total = len(self.targets)
        self.last_nbv_score = self.last_information_gain = 0.0
        self.stagnant_observations = 0
        self.last_new_ground_cells = 0
        self.stop_reason = ""
        self.next_decision_at = time.monotonic()
        self.path.points = o3d.utility.Vector3dVector([self.pose.position.copy()])
        self.path.lines = o3d.utility.Vector2iVector([])
        self.path.colors = o3d.utility.Vector3dVector([])
        self.lidar_cloud.points = o3d.utility.Vector3dVector([])
        self._refresh_belief_cloud()
        self._update_candidates()
        if self.show_belief:
            vis.update_geometry(self.belief_cloud)
        vis.update_geometry(self.lidar_cloud)
        vis.update_geometry(self.drone)
        vis.update_geometry(self.path)
        print("Simulation state reset. Press SPACE to start.")
        self._update_dashboard()
        return False

    def _update_dashboard(self):
        """Refresh the in-window HUD labels; no separate dashboard window is created."""
        if not hasattr(self, "hud_labels"):
            return
        found_pct = 100.0 * self.last_found / max(self.last_total, 1)
        mapped_pct = 100.0 * self.lidar_map.coverage_fraction()
        entropy = float(np.mean(self.belief.entropy()))
        status = "MISSION COMPLETE" if self.mission_complete else ("PAUSED" if self.paused else "RUNNING")
        values = [
            f"STATUS: {status}",
            f"Observations: {self.step_count}/{self.args.max_observations}",
            f"Animals detected: {self.last_found}/{self.last_total} ({found_pct:.1f}%)",
            f"Image detections (current view): {self.last_detection_count}",
            f"Image-derived tracks: {len(self.tracks.tracks)}",
            f"Drone XYZ: {self.pose.position[0]:.1f}, {self.pose.position[1]:.1f}, {self.pose.position[2]:.1f} m",
            f"Distance travelled: {self.total_distance:.1f} m",
            f"LiDAR ground mapped: {mapped_pct:.1f}%",
            f"LiDAR voxels: {self.lidar_map.number_of_voxels}",
            f"Belief entropy: {entropy:.3f}",
            f"NBV score: {self.last_nbv_score:.4f}",
            f"Information gain: {self.last_information_gain:.3f}",
            f"New ground cells: {self.last_new_ground_cells}",
            f"No-progress counter: {self.stagnant_observations}/{self.args.no_progress_limit}",
            f"Stop reason: {self.stop_reason or '—'}",
            "SPACE start/pause | N next | R reset | ESC exit",
            "G truth | L LiDAR | B belief | V candidates",
        ]
        for label, value in zip(self.hud_labels, values):
            label.text = value
        if hasattr(self, "window"):
            self.window.post_redraw()

    def run(self):
        self._print_controls()
        gui = o3d.visualization.gui
        rendering = o3d.visualization.rendering
        app = gui.Application.instance
        app.initialize()
        window = app.create_window("NBV Wildlife Detection — Autonomous Drone Simulation", 1500, 950)
        self.window = window
        scene_widget = gui.SceneWidget()
        scene = rendering.Open3DScene(window.renderer)
        scene_widget.scene = scene
        scene.set_background([0.08, 0.10, 0.13, 1.0])
        scene_widget.scene.show_skybox(False)
        self.vis = Open3DGUIAdapter(window, scene_widget, scene)

        # Add all world geometry to the single 3D scene.
        self.vis.add_geometry(self.ground)
        for mesh in self.forest.tree_meshes:
            self.vis.add_geometry(mesh)
        for mesh in self.animal_meshes:
            self.vis.add_geometry(mesh)
        self.vis.add_geometry(self.drone)
        self.vis.add_geometry(self.path)
        self.vis.add_geometry(self.lidar_cloud)
        if self.show_belief:
            self.vis.add_geometry(self.belief_cloud)

        bounds = o3d.geometry.AxisAlignedBoundingBox(
            np.array([-self.width/2-2, -self.depth/2-2, 0.0]),
            np.array([self.width/2+2, self.depth/2+2, self.args.altitude+8]))
        scene_widget.setup_camera(60.0, bounds, [0.0, 0.0, 5.0])
        scene_widget.look_at([0.0, 0.0, 5.0], [self.width*0.85, self.depth*0.85, self.args.altitude*1.8], [0, 0, 1])
        window.add_child(scene_widget)

        # Compact translucent-style HUD anchored to the top-right of the SAME window.
        panel = gui.Vert(7, gui.Margins(12, 10, 12, 10))
        panel.add_child(gui.Label("NBV WILDLIFE MISSION"))
        self.hud_labels = []
        for _ in range(17):
            label = gui.Label("Initializing…")
            panel.add_child(label)
            self.hud_labels.append(label)
        panel.background_color = gui.Color(0.07, 0.09, 0.12, 0.94)
        window.add_child(panel)
        panel_width, panel_height = 360, 490

        def on_layout(_ctx):
            r = window.content_rect
            scene_widget.frame = r
            panel.frame = gui.Rect(r.x + r.width - panel_width - 18, r.y + 18,
                                   panel_width, panel_height)
        window.set_on_layout(on_layout)

        def on_key(event):
            if event.type != gui.KeyEvent.DOWN:
                return False
            key = event.key
            try:
                if key == gui.KeyName.ESCAPE:
                    self.paused = True
                    print("Exit requested. Closing simulation cleanly...")
                    app.quit()
                    return True
                if key == gui.KeyName.SPACE:
                    self._toggle_pause()
                    self._update_dashboard()
                    return True
                elif key in (ord('N'), ord('n')):
                    self._single_step(self.vis)
                elif key in (ord('G'), ord('g')):
                    self._toggle_truth(self.vis)
                elif key in (ord('L'), ord('l')):
                    self._toggle_lidar(self.vis)
                elif key in (ord('B'), ord('b')):
                    self._toggle_belief(self.vis)
                elif key in (ord('V'), ord('v')):
                    self._toggle_candidates(self.vis)
                elif key in (ord('R'), ord('r')):
                    self._reset(self.vis)
                elif key in (ord('+'), ord('=')):
                    self._change_speed(1.25)
                elif key in (ord('-'), ord('_')):
                    self._change_speed(0.8)
                else:
                    return False
                self._update_dashboard()
                return True
            except Exception:
                self.paused = True
                print("\nERROR while handling keyboard command:")
                traceback.print_exc()
                self._update_dashboard()
                return True
        window.set_on_key(on_key)

        self._update_dashboard()
        self.next_decision_at = time.monotonic()
        # Open3D 0.20 exposes periodic UI callbacks on Window, not Application.
        # Window.set_on_tick_event is invoked by the GUI event loop (roughly
        # every 10 ms). Returning True requests a redraw after scene/HUD updates.
        def tick():
            try:
                changed = self._animate(self.vis)
                if changed:
                    self._update_dashboard()
                return changed
            except Exception:
                self.paused = True
                print("\nERROR in simulation update:")
                traceback.print_exc()
                self._update_dashboard()
                return True
        window.set_on_tick_event(tick)
        print(f"Single-window simulation ready. Mission budget: "
              f"{self.args.max_observations} observations; "
              f"stop after {self.args.no_progress_limit} stagnant observations.")
        print("SPACE starts/pauses; ESC exits; Ctrl+C also stops from CMD.")
        print("HUD is embedded at the top-right of the 3D simulation window.")

        # run_one_tick() pumps the GUI while allowing Python to process Ctrl+C.
        try:
            while app.run_one_tick():
                time.sleep(0.005)
        except KeyboardInterrupt:
            print("\nCtrl+C received. Stopping simulation...")
        finally:
            self.paused = True
            try:
                self.camera.close()
            except Exception:
                print("\nERROR while releasing RGB renderer:")
                traceback.print_exc()

    def _toggle_pause(self):
        if self.mission_complete:
            print("Mission is complete. Press R to reset before starting again.")
            return False
        self.paused = not self.paused
        print("PAUSED" if self.paused else "RUNNING")
        return False

    def _change_speed(self, factor):
        self.speed = float(np.clip(self.speed * factor, 0.25, 4.0))
        print(f"Simulation speed: {self.speed:.2f}x")
        return False

    def _quit(self):
        self.paused = True
        return False


def parse_args():
    p = argparse.ArgumentParser(description="Interactive perception-driven NBV wildlife simulation")
    p.add_argument("--width", type=float, default=30.0)
    p.add_argument("--depth", type=float, default=30.0)
    p.add_argument("--trees", type=int, default=45)
    p.add_argument("--targets", type=int, default=8)
    p.add_argument("--forest-seed", type=int, default=42)
    p.add_argument("--target-seed", type=int, default=123)
    p.add_argument("--altitude", type=float, default=16.0)
    p.add_argument("--step-size", type=float, default=4.0)
    p.add_argument("--cell-size", type=float, default=1.0)
    p.add_argument("--hfov", type=float, default=60.0)
    p.add_argument("--vfov", type=float, default=45.0)
    p.add_argument("--image-width", type=int, default=640)
    p.add_argument("--image-height", type=int, default=480)
    p.add_argument("--lidar-azimuth", type=int, default=180)
    p.add_argument("--lidar-elevation", type=int, default=24)
    p.add_argument("--lidar-range", type=float, default=40.0)
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--max-observations", type=int, default=70,
                   help="Hard mission limit including the initial observation (default: 70)")
    p.add_argument("--no-progress-limit", type=int, default=8,
                   help="Stop after this many observations without new map cells, LiDAR voxels, or animals.")
    p.add_argument("--max-distance", type=float, default=300.0,
                   help="Hard flight-distance budget in metres.")
    return p.parse_args()


if __name__ == "__main__":
    InteractiveNBVSimulation(parse_args()).run()
