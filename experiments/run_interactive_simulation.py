"""Interactive 3-D simulation of the NBV wildlife-search drone (Open3D GUI).

  python experiments/run_interactive_simulation.py                # proposed belief-driven NBV
  python experiments/run_interactive_simulation.py --method lawnmower --seed 3
  python experiments/run_interactive_simulation.py --dry-run 5    # no window: logic check

The viewer wraps nbv_wildlife.simulation.DroneSimulation (the same code the
benchmark runs). Ground truth is used ONLY to draw the optional ground-truth
layer and the evaluator HUD lines; nothing flows back to the drone.
Keys: SPACE start/pause | N one step | R reset | +/- speed | G ground truth |
      L LiDAR | B belief | V candidates | C camera FOV | ESC exit
"""
from __future__ import annotations
import sys, time, argparse, traceback
from pathlib import Path
import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nbv_wildlife.camera_geometry import camera_basis_from_yaw_pitch
from nbv_wildlife.camera_perception import draw_detections
from nbv_wildlife.config import ExperimentConfig, validate
from nbv_wildlife.evaluation import EvaluationOracle
from nbv_wildlife.simulation import DroneSimulation
from nbv_wildlife.viewpoints import CameraPose
from nbv_wildlife.wildlife_models import create_drone_model
from nbv_wildlife.world import GroundTruthWorld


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
        cfg = ExperimentConfig()
        cfg.world.width, cfg.world.depth = args.width, args.depth
        cfg.world.trees_per_hectare = args.trees_per_hectare
        cfg.world.num_animals = args.animals
        cfg.observations = args.max_observations
        if args.calibration:
            import json
            cfg.belief.p_detect = float(json.loads(Path(args.calibration).read_text())["p_detect_ci95"][0])
        validate(cfg)
        self.cfg = cfg
        self.width, self.depth = cfg.world.width, cfg.world.depth
        self.world = GroundTruthWorld(cfg.world, args.forest_seed, args.forest_seed)
        self.ground = self.world.ground
        self.tree_meshes = [self.world.trunk_mesh, self.world.crown_mesh]
        self.animal_meshes = self.world.animal_meshes
        self.start_pose = self.world.start_pose()
        self.paused, self.show_truth, self.show_lidar = True, True, True
        self.show_candidates, self.show_belief, self.show_camera = True, False, True
        self.speed = args.speed
        self.vis = None
        self.drone = create_drone_model(self.start_pose.position)
        self.drone_center = self.start_pose.position.copy()
        self.drone_yaw = self.start_pose.yaw
        self.path = o3d.geometry.LineSet()
        self.lidar_cloud = o3d.geometry.PointCloud()
        self.belief_cloud = o3d.geometry.PointCloud()
        self.fov_lines = o3d.geometry.LineSet()
        self.next_marker = o3d.geometry.TriangleMesh.create_sphere(radius=0.6)
        self.next_marker.paint_uniform_color([0.1, 0.9, 0.2]); self.next_marker.compute_vertex_normals()
        self.next_center = np.zeros(3)
        self.candidate_geometries = []
        self._new_episode()

    # ------------------------------------------------------------------
    def _new_episode(self):
        self.sim = DroneSimulation(self.world, self.cfg, self.args.method, self.args.seed)
        self.oracle = EvaluationOracle(self.world, self.cfg)   # evaluator: display only
        self.pose = CameraPose(self.sim.pose.position.copy(), self.sim.pose.yaw, self.sim.pose.pitch)
        self.motion = None
        self.mission_complete = False
        self.stop_reason = ""
        self.step_count = 0
        self.last_found = 0
        self.last_detection_count = 0
        self.last_nbv_score = float("nan")
        self.last_information_gain = float("nan")
        self.next_decision_at = time.monotonic()
        self.last_rgb = None
        self.last_next = None
        self.path.points = o3d.utility.Vector3dVector([self.pose.position.copy()])
        self.path.lines = o3d.utility.Vector2iVector(np.zeros((0, 2), np.int32))
        self.path.colors = o3d.utility.Vector3dVector(np.zeros((0, 3)))
        self.lidar_cloud.points = o3d.utility.Vector3dVector(np.zeros((0, 3)))
        self._refresh_belief_cloud()
        self._refresh_fov()

    def _print_controls(self):
        print("\n" + "=" * 68)
        print("NBV FOR WILDLIFE DETECTION — INTERACTIVE SIMULATION")
        print("=" * 68)
        print("SPACE start/pause | N one step | R reset | +/- speed | ESC exit")
        print("G ground-truth animals | L LiDAR | B belief | V candidates | C camera FOV")
        print("The drone receives only images, LiDAR scans and its own estimates.")
        print("=" * 68 + "\n")

    def _refresh_belief_cloud(self):
        c = self.sim.belief.centers.copy(); c[:, 2] = 0.2
        p = self.sim.belief.ground
        self.belief_cloud.points = o3d.utility.Vector3dVector(c)
        colors = np.column_stack([p, 0.15 + 0.25 * (1.0 - p), 1.0 - p])   # blue low, red high
        self.belief_cloud.colors = o3d.utility.Vector3dVector(np.clip(colors, 0, 1))

    def _refresh_fov(self):
        pose = self.pose
        right, up, fwd = camera_basis_from_yaw_pitch(pose.yaw, pose.pitch)
        th, tv = self.sim.model.tan_h, self.sim.model.tan_v
        L = 30.0
        corners = [pose.position + L * (fwd + sx * th * right + sy * tv * up)
                   for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        pts = np.vstack([pose.position] + corners)
        lines = [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1]]
        self.fov_lines.points = o3d.utility.Vector3dVector(pts)
        self.fov_lines.lines = o3d.utility.Vector2iVector(lines)
        self.fov_lines.colors = o3d.utility.Vector3dVector(np.tile([[1.0, 0.6, 0.1]], (len(lines), 1)))

    def _update_path(self, position):
        pts = np.vstack([np.asarray(self.path.points), np.asarray(position, float)])
        lines = np.array([[i, i + 1] for i in range(len(pts) - 1)], dtype=np.int32)
        self.path.points = o3d.utility.Vector3dVector(pts)
        self.path.lines = o3d.utility.Vector2iVector(lines)
        self.path.colors = o3d.utility.Vector3dVector(np.tile([[0.95, 0.78, 0.12]], (len(lines), 1)))
        if self.vis:
            self.vis.update_geometry(self.path)

    def _update_candidates(self):
        if not self.vis:
            return
        for g in self.candidate_geometries:
            self.vis.remove_geometry(g, reset_bounding_box=False)
        self.candidate_geometries = []
        if not self.show_candidates:
            return
        for rank, cand in enumerate(getattr(self.sim.policy, "last_candidates", [])[:6]):
            m = o3d.geometry.TriangleMesh.create_sphere(radius=0.25 + 0.03 * (6 - rank))
            m.paint_uniform_color([0.10, 0.78, 0.90]); m.translate(cand.pose.position); m.compute_vertex_normals()
            self.candidate_geometries.append(m)
            self.vis.add_geometry(m, reset_bounding_box=False)

    # ------------------------------------------------------------------
    def _observe_and_plan(self):
        if self.mission_complete:
            return
        obs = self.sim.observe()
        self.oracle.update_visibility(self.sim.pose)                       # evaluator only
        self.oracle.update_coverage(self.sim.pose, self.sim.belief.centers)
        self.last_rgb = draw_detections(obs.image, obs.detections)
        self.last_detection_count = len(obs.detections)
        self.lidar_cloud.points = o3d.utility.Vector3dVector(obs.lidar_points)
        z = obs.lidar_points[:, 2] if len(obs.lidar_points) else np.zeros(0)
        t = np.clip(z / 16.0, 0, 1)
        self.lidar_cloud.colors = o3d.utility.Vector3dVector(np.column_stack([0.2 + 0.8 * t, 0.9 - 0.4 * t, 0.3 * np.ones_like(t)]))
        self._refresh_belief_cloud(); self._refresh_fov()
        if self.vis:
            if self.show_lidar: self.vis.update_geometry(self.lidar_cloud)
            if self.show_belief: self.vis.update_geometry(self.belief_cloud)
            if self.show_camera: self.vis.update_geometry(self.fov_lines)
        m = self.oracle.match(self.sim.tracks.positions, self.cfg.evaluation.match_radius_m)
        self.last_found = m["tp"]
        self.step_count = self.sim.step + 1
        print(f"Step {self.step_count:02d}/{self.cfg.observations} | pose=({self.pose.position[0]:6.1f},"
              f"{self.pose.position[1]:6.1f},{self.pose.position[2]:4.1f}) | image detections={len(obs.detections)} "
              f"| tracks={len(self.sim.tracks.positions)} | animals matched={m['tp']}/{len(self.world.animals)} "
              f"| belief entropy={self.sim.belief.mean_entropy():.3f} | LiDAR returns={obs.n_lidar_hits}")
        if self.step_count >= self.cfg.observations:
            self._complete("observation budget reached")
            return
        nxt, info = self.sim.plan()
        if nxt is None:
            self._complete("policy has no further viewpoint (route finished or no feasible candidate)")
            return
        self.last_nbv_score = float(info.get("score", float("nan")))
        self.last_information_gain = float(info.get("info_gain_bits", float("nan")))
        self.last_next = nxt
        self.next_marker.translate(nxt.position - self.next_center); self.next_center = nxt.position.copy()
        if self.vis: self.vis.update_geometry(self.next_marker)
        self._update_candidates()
        self.motion = dict(start=self.pose.position.copy(), target=nxt.position.copy(), start_yaw=self.pose.yaw,
                           target_yaw=nxt.yaw, pose=nxt, started=time.monotonic(),
                           duration=max(0.35, 0.85 / max(self.speed, 0.2)))
        print(f"   -> next view ({nxt.position[0]:.1f},{nxt.position[1]:.1f},{nxt.position[2]:.1f}) "
              f"pitch={np.rad2deg(nxt.pitch):.0f} | score={self.last_nbv_score:.3f} | IG={self.last_information_gain:.2f} bits")

    def _complete(self, reason):
        self.mission_complete, self.paused, self.stop_reason = True, True, reason
        print(f"MISSION COMPLETE: {reason}. Animals matched (evaluator): {self.last_found}/{len(self.world.animals)}.")

    def _finish_motion(self):
        pose = self.motion["pose"]
        self.oracle.check_path(self.sim.pose.position, pose.position)          # evaluator only
        self.sim.move_to(pose)
        self.pose = CameraPose(pose.position.copy(), pose.yaw, pose.pitch)
        self._update_path(self.pose.position)
        self._refresh_fov()
        self.motion = None
        self.next_decision_at = time.monotonic() + 0.12

    def _rotate_drone_to(self, yaw):
        delta = (float(yaw) - self.drone_yaw + np.pi) % (2 * np.pi) - np.pi
        if abs(delta) > 1e-8:
            c, s = np.cos(delta), np.sin(delta)
            self.drone.rotate(np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]), center=self.drone_center)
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
        mo = self.motion
        alpha = min(1.0, (now - mo["started"]) / mo["duration"])
        new = mo["start"] * (1 - alpha) + mo["target"] * alpha
        self.drone.translate(new - self.drone_center); self.drone_center = new.copy()
        yd = (mo["target_yaw"] - mo["start_yaw"] + np.pi) % (2 * np.pi) - np.pi
        self._rotate_drone_to(mo["start_yaw"] + alpha * yd)
        vis.update_geometry(self.drone)
        if alpha >= 1.0:
            self._finish_motion()
        return True

    def _single_step(self, vis):
        if self.mission_complete or self.motion is not None:
            return
        self._observe_and_plan()
        if self.motion is not None:
            target = self.motion["target"]
            self.drone.translate(target - self.drone_center); self.drone_center = target.copy()
            self._rotate_drone_to(self.motion["target_yaw"])
            vis.update_geometry(self.drone)
            self._finish_motion()

    def _toggle_layer(self, vis, flag, geoms):
        setattr(self, flag, not getattr(self, flag))
        for g in geoms:
            (vis.add_geometry if getattr(self, flag) else vis.remove_geometry)(g, reset_bounding_box=False)
        return False

    def _toggle_truth(self, vis):   return self._toggle_layer(vis, "show_truth", self.animal_meshes)
    def _toggle_lidar(self, vis):   return self._toggle_layer(vis, "show_lidar", [self.lidar_cloud])
    def _toggle_belief(self, vis):  return self._toggle_layer(vis, "show_belief", [self.belief_cloud])
    def _toggle_fov(self, vis):     return self._toggle_layer(vis, "show_camera", [self.fov_lines])

    def _toggle_candidates(self, vis):
        self.show_candidates = not self.show_candidates
        self._update_candidates()
        return False

    def _reset(self, vis):
        self.drone.translate(self.start_pose.position - self.drone_center)
        self.drone_center = self.start_pose.position.copy()
        self._rotate_drone_to(self.start_pose.yaw)
        self.next_marker.translate(self.start_pose.position - self.next_center); self.next_center = self.start_pose.position.copy()
        self._new_episode()
        for g in (self.drone, self.path, self.lidar_cloud, self.fov_lines, self.next_marker):
            vis.update_geometry(g)
        if self.show_belief:
            vis.update_geometry(self.belief_cloud)
        self._update_candidates()
        print("Simulation reset. Press SPACE to start.")
        self._update_dashboard()
        return False

    # ------------------------------------------------------------------
    def _hud_lines(self):
        s, c = self.sim, self.cfg
        total = len(self.world.animals)      # evaluator/debug display only
        status = "MISSION COMPLETE" if self.mission_complete else ("PAUSED" if self.paused else "RUNNING")
        nxt = self.last_next
        nxt_txt = "—" if nxt is None else f"({nxt.position[0]:.0f}, {nxt.position[1]:.0f}, {nxt.position[2]:.0f}) pitch {np.rad2deg(nxt.pitch):.0f}°"
        return [
            f"STATUS: {status}   method: {self.args.method}",
            f"Step: {self.step_count}/{c.observations}   remaining: {max(0, c.observations - self.step_count)}",
            f"Drone XYZ: {self.pose.position[0]:.1f}, {self.pose.position[1]:.1f}, {self.pose.position[2]:.1f} m",
            f"Heading (yaw): {np.rad2deg(self.pose.yaw):.0f}°   camera pitch: {np.rad2deg(self.pose.pitch):.0f}°",
            f"Next viewpoint: {nxt_txt}",
            f"Image detections (this view): {self.last_detection_count}",
            f"Drone tracks: {len(s.tracks.positions)}",
            f"Animals matched / total (EVALUATOR): {self.last_found}/{total}",
            f"Detection percentage (EVALUATOR): {100.0 * self.last_found / max(total, 1):.1f}%",
            f"Distance travelled: {s.distance:.1f} m",
            f"NBV score: {self.last_nbv_score:.3f}",
            f"Information gain (bits): {self.last_information_gain:.2f}",
            f"Belief uncertainty (mean entropy): {s.belief.mean_entropy():.3f}",
            f"LiDAR map known: {100 * s.occ.known_fraction():.1f}%",
            f"True coverage (EVALUATOR): {100 * float(self.oracle.coverage_mask.mean()) if self.oracle.coverage_mask is not None else 0:.1f}%",
            f"Collisions (EVALUATOR): {self.oracle.collisions}",
            f"Stop reason: {self.stop_reason or '—'}",
            "SPACE start/pause | N step | R reset | ESC exit",
            "G truth | L LiDAR | B belief | V candidates | C FOV",
        ]

    def _update_dashboard(self):
        if not hasattr(self, "hud_labels"):
            return
        for label, value in zip(self.hud_labels, self._hud_lines()):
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
        for mesh in self.tree_meshes:
            self.vis.add_geometry(mesh)
        for mesh in self.animal_meshes:
            self.vis.add_geometry(mesh)
        self.vis.add_geometry(self.drone)
        self.vis.add_geometry(self.path)
        self.vis.add_geometry(self.fov_lines)
        self.vis.add_geometry(self.next_marker)
        self.vis.add_geometry(self.lidar_cloud)
        if self.show_belief:
            self.vis.add_geometry(self.belief_cloud)

        bounds = o3d.geometry.AxisAlignedBoundingBox(
            np.array([-self.width/2-2, -self.depth/2-2, 0.0]),
            np.array([self.width/2+2, self.depth/2+2, self.cfg.world.altitude_m+8]))
        scene_widget.setup_camera(60.0, bounds, [0.0, 0.0, 5.0])
        scene_widget.look_at([0.0, 0.0, 5.0], [self.width*0.85, self.depth*0.85, self.cfg.world.altitude_m*1.8], [0, 0, 1])
        window.add_child(scene_widget)

        # Compact translucent-style HUD anchored to the top-right of the SAME window.
        panel = gui.Vert(7, gui.Margins(12, 10, 12, 10))
        panel.add_child(gui.Label("NBV WILDLIFE MISSION"))
        self.hud_labels = []
        for _ in range(len(self._hud_lines())):
            label = gui.Label("Initializing…")
            panel.add_child(label)
            self.hud_labels.append(label)
        panel.background_color = gui.Color(0.07, 0.09, 0.12, 0.94)
        window.add_child(panel)
        panel_width, panel_height = 380, 36 + 27 * len(self._hud_lines())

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
                elif key in (ord('C'), ord('c')):
                    self._toggle_fov(self.vis)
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
        print(f"Single-window simulation ready. Method: {self.args.method}. "
              f"Observation budget: {self.cfg.observations}.")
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
            pass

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
    p.add_argument("--method", default="proposed_nbv",
                   choices=["proposed_nbv", "proposed_nbv_suppress", "geometry_nbv", "visibility_nbv", "random", "lawnmower", "grid"])
    p.add_argument("--width", type=float, default=80.0)
    p.add_argument("--depth", type=float, default=80.0)
    p.add_argument("--trees-per-hectare", type=float, default=450.0)
    p.add_argument("--animals", type=int, default=16)
    p.add_argument("--forest-seed", type=int, default=1000)
    p.add_argument("--seed", type=int, default=1000, help="policy RNG seed")
    p.add_argument("--max-observations", type=int, default=30)
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--calibration", default=None, help="configs/calibration.json to set the detector model")
    p.add_argument("--dry-run", type=int, default=0, metavar="N",
                   help="run N steps without opening a window (logic check, prints the HUD)")
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    app = InteractiveNBVSimulation(a)
    if a.dry_run:
        for _ in range(a.dry_run):
            app._observe_and_plan()
            if app.motion is not None:
                app._finish_motion()
            if app.mission_complete:
                break
        print("\n".join(app._hud_lines()))
    else:
        app.run()
