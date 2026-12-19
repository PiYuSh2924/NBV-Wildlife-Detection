from __future__ import annotations
import os, sys, csv, json, argparse
import numpy as np
import open3d as o3d

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(__file__))

from nbv_wildlife.environment import create_forest, create_ground
from nbv_wildlife.targets import generate_random_targets
from nbv_wildlife.viewpoints import CameraPose, generate_neighbor_positions
from nbv_wildlife.visibility import VisibilityEngine
from nbv_wildlife.wildlife_models import create_wildlife_model
from nbv_wildlife.sensor_pipeline import RGBSceneCamera, Mid360ReferenceLidar
from nbv_wildlife.camera_perception import ImageBasedWildlifeDetector
from nbv_wildlife.belief import GroundBeliefMap
from nbv_wildlife.planner_perception import PerceptionDrivenNBVPlanner
from nbv_wildlife.lidar_mapping import LidarPointMap
from nbv_wildlife.camera_geometry import camera_basis_from_yaw_pitch


class TrackManager:
    def __init__(self, radius=2.5):
        self.radius, self.tracks = radius, []
    def update(self, detections):
        for d in detections:
            p = d.estimated_ground_position
            if self.tracks:
                distances = [np.linalg.norm(t[:2]-p[:2]) for t in self.tracks]
                k = int(np.argmin(distances))
                if distances[k] <= self.radius:
                    self.tracks[k] = 0.65*self.tracks[k] + 0.35*p
                    continue
            self.tracks.append(np.asarray(p).copy())


def score_tracks(tracks, targets, radius=3.0):
    # Evaluator-only one-to-one matching. It never feeds back into planning.
    remaining = set(range(len(targets)))
    matched = 0
    for p in tracks:
        options = [(np.linalg.norm(p[:2]-targets[i].center[:2]), i) for i in remaining]
        if options:
            d, i = min(options)
            if d <= radius:
                matched += 1
                remaining.remove(i)
    return matched


def make_scene(args):
    forest = create_forest(args.width, args.depth, args.trees, args.forest_seed)
    ground = create_ground(args.width, args.depth)
    targets = generate_random_targets(args.width, args.depth, args.targets,
                                      args.target_seed, samples_per_axis=4)
    animal_meshes = [create_wildlife_model(t.center, t.dimensions) for t in targets]
    sensor_mesh = forest.combined_mesh + ground
    for animal_mesh in animal_meshes:
        sensor_mesh += animal_mesh
    sensor_mesh.compute_vertex_normals()
    engine = VisibilityEngine(sensor_mesh, args.hfov, args.vfov)
    camera = RGBSceneCamera(args.image_width, args.image_height, args.hfov)
    camera.add_mesh("ground", ground, color=(0.20, 0.17, 0.12))
    for i, mesh in enumerate(forest.tree_meshes):
        camera.add_mesh(f"tree_{i}", mesh)
    for i, mesh in enumerate(animal_meshes):
        camera.add_mesh(f"animal_{i}", mesh, color=(0.92, 0.04, 0.78), unlit=True)
    return forest, targets, engine, camera


def route_lawnmower(args, start):
    coords = []
    xs = np.linspace(-args.width/2+2, args.width/2-2, 4)
    ys = np.linspace(-args.depth/2+2, args.depth/2-2, 4)
    for j, y in enumerate(ys):
        row = list(xs if j % 2 == 0 else xs[::-1])
        coords.extend([[x, y, args.altitude] for x in row])
    return [start] + [np.asarray(p) for p in coords if np.linalg.norm(np.asarray(p)-start)>0.1]


def run_method(name, args, targets, engine, camera, rng):
    start = CameraPose(np.array([-args.width/2+1, -args.depth/2+1, args.altitude]),
                       0.0, -np.pi/2)
    belief = GroundBeliefMap(args.width, args.depth, args.cell_size)
    detector = ImageBasedWildlifeDetector()
    lidar = Mid360ReferenceLidar(engine, args.lidar_azimuth, args.lidar_elevation,
                                 args.lidar_range)
    tracks = TrackManager()
    lidar_map = LidarPointMap(args.width, args.depth, args.cell_size)
    planner = PerceptionDrivenNBVPlanner(belief, lidar_map,
        horizontal_fov_rad=np.deg2rad(args.hfov),
        vertical_fov_rad=np.deg2rad(args.vfov), step_size=args.step_size,
        bounds=(-args.width/2+1, args.width/2-1, -args.depth/2+1, args.depth/2-1))
    pose = start
    lawn = route_lawnmower(args, start.position)
    obs_rows = []
    for step in range(args.observations):
        rgb = camera.render(pose, camera_basis_from_yaw_pitch)
        detections = detector.detect(rgb, pose, camera_basis_from_yaw_pitch, args.hfov)
        points = lidar.capture(pose)
        lidar_map.update(points)
        observable = lidar_map.visible_ground_cells(
            pose, np.deg2rad(args.hfov), np.deg2rad(args.vfov),
            require_ground_coverage=True)
        belief.update(observable, detections)
        tracks.update(detections)
        # Evaluator-only value; never used by any policy.
        matched = score_tracks(tracks.tracks, targets)
        obs_rows.append({"step": step, "detections_in_frame": len(detections),
                         "unique_targets_detected": matched,
                         "belief_entropy": float(np.mean(belief.entropy())),
                         "mapped_ground_coverage": lidar_map.coverage_fraction(),
                         "mapped_voxels": lidar_map.number_of_voxels,
                         "lidar_returns": int(len(points))})
        if step == args.observations-1:
            break
        if name == "proposed_perception_nbv":
            choice = planner.choose(pose)
            if choice is None:
                break
            planner.visited.add(planner._key(pose.position))
            pose = choice["pose"]
        elif name == "geometry_only_nbv":
            best = None
            for pos in generate_neighbor_positions(pose.position, args.step_size,
                    (-args.width/2+1,args.width/2-1,-args.depth/2+1,args.depth/2-1),8):
                heading = np.arctan2(pos[1]-pose.position[1], pos[0]-pose.position[0])
                for yawoff in (-np.pi/4,0,np.pi/4):
                    candidate = CameraPose(pos.copy(), heading+yawoff, -np.pi/3)
                    predicted = lidar_map.visible_ground_cells(
                        candidate, np.deg2rad(args.hfov), np.deg2rad(args.vfov),
                        require_ground_coverage=False)
                    gain = int(np.sum(predicted & (~belief.ever_observed)))
                    score = gain/max(len(belief.centers),1) - 0.03*np.linalg.norm(pos-pose.position)/args.step_size
                    if best is None or score > best[0]:
                        best = (score,candidate)
            if best is None: break
            pose = best[1]
        elif name == "random":
            x = rng.uniform(-args.width/2+1,args.width/2-1)
            y = rng.uniform(-args.depth/2+1,args.depth/2-1)
            pose = CameraPose(np.array([x,y,args.altitude]), rng.uniform(-np.pi,np.pi),
                              rng.choice([-np.pi/2,-np.pi/3,-np.pi/4]))
        elif name == "lawnmower":
            idx = min(step+1,len(lawn)-1)
            p = lawn[idx]
            yaw = 0.0 if idx % 2 == 0 else np.pi
            pose = CameraPose(np.asarray(p),yaw,-np.pi/2)
    return {"method":name, "observations_completed":len(obs_rows),
            "unique_targets_detected":score_tracks(tracks.tracks,targets),
            "total_targets":len(targets),
            "detection_recall_proxy":score_tracks(tracks.tracks,targets)/max(len(targets),1),
            "final_mapped_ground_coverage":obs_rows[-1]["mapped_ground_coverage"],
            "final_mapped_voxels":obs_rows[-1]["mapped_voxels"],
            "final_mean_belief_entropy":obs_rows[-1]["belief_entropy"],
            "mean_lidar_returns":float(np.mean([r["lidar_returns"] for r in obs_rows])),
            "history":obs_rows}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--width",type=float,default=30.0); p.add_argument("--depth",type=float,default=30.0)
    p.add_argument("--trees",type=int,default=45); p.add_argument("--targets",type=int,default=8)
    p.add_argument("--forest-seed",type=int,default=42); p.add_argument("--target-seed",type=int,default=123)
    p.add_argument("--altitude",type=float,default=16.0); p.add_argument("--step-size",type=float,default=5.0)
    p.add_argument("--cell-size",type=float,default=1.0); p.add_argument("--hfov",type=float,default=60.0)
    p.add_argument("--vfov",type=float,default=45.0); p.add_argument("--image-width",type=int,default=640)
    p.add_argument("--image-height",type=int,default=480); p.add_argument("--lidar-azimuth",type=int,default=180)
    p.add_argument("--lidar-elevation",type=int,default=24); p.add_argument("--lidar-range",type=float,default=40.0)
    p.add_argument("--observations",type=int,default=12); p.add_argument("--seed",type=int,default=2026)
    args=p.parse_args()
    forest,targets,engine,camera=make_scene(args)
    results=[]
    for i,name in enumerate(["random","lawnmower","geometry_only_nbv","proposed_perception_nbv"]):
        print(f"Running {name} ...")
        results.append(run_method(name,args,targets,engine,camera,np.random.default_rng(args.seed+i)))
        print(f"  detected {results[-1]['unique_targets_detected']}/{len(targets)} "
              f"proxy targets; LiDAR ground-map coverage={results[-1]['final_mapped_ground_coverage']:.3%}")
    out=os.path.join(ROOT,"outputs","perception_benchmarks")
    os.makedirs(out,exist_ok=True)
    summary=[{k:v for k,v in r.items() if k!="history"} for r in results]
    with open(os.path.join(out,"summary.json"),"w",encoding="utf8") as f:
        json.dump({"protocol":{"forest_seed":args.forest_seed,"target_seed":args.target_seed,
             "observations_budget":args.observations,"note":"Synthetic image-colour detector proxy; not real detector accuracy."},
             "results":summary},f,indent=2)
    with open(os.path.join(out,"history.csv"),"w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=["method","step","detections_in_frame",
            "unique_targets_detected","belief_entropy","mapped_ground_coverage","mapped_voxels","lidar_returns"])
        writer.writeheader()
        for result in results:
            for row in result["history"]:
                writer.writerow({"method":result["method"],**row})
    try:
        import matplotlib.pyplot as plt
        names=[r["method"] for r in results]
        vals=[r["detection_recall_proxy"] for r in results]
        fig,ax=plt.subplots(figsize=(9,5))
        ax.bar(names,vals); ax.set_ylabel("Matched proxy targets / total")
        ax.set_ylim(0,1); ax.set_title("Perception-driven NBV benchmark (synthetic proxy)")
        ax.tick_params(axis="x",rotation=18); fig.tight_layout()
        fig.savefig(os.path.join(out,"detection_recall.png"),dpi=160); plt.close(fig)
        fig,ax=plt.subplots(figsize=(9,5))
        for r in results:
            ax.plot([x["step"]+1 for x in r["history"]],
                    [x["unique_targets_detected"] for x in r["history"]],marker="o",label=r["method"])
        ax.set_xlabel("Observation"); ax.set_ylabel("Unique proxy targets matched")
        ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(out,"detection_progress.png"),dpi=160)
        plt.close(fig)
    except Exception as exc:
        print("Plot generation skipped:",exc)
    camera.close()
    print("Benchmark outputs:",out)


if __name__=="__main__":
    main()
