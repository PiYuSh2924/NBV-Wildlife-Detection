from __future__ import annotations
import numpy as np
import open3d as o3d


class RGBSceneCamera:
    """Off-screen RGB camera rendering the actual scene meshes."""
    REFERENCE = {
        "model": "Basler ace 2 a2A2464-115g5cBAS",
        "resolution_pixels": [2448, 2048],
        "sensor_type": "OmniVision OG05C",
        "shutter": "global",
        "published_frame_rate_fps_default": 106.9,
        "published_frame_rate_fps_performance_mode": 114.4,
        "pixel_size_um": 3.45,
        "simulation_resolution_pixels": [640, 480],
        "simulation_horizontal_fov_deg": 60.0,
        "note": "Lens is not selected; simulation FOV is configurable and is not a lens specification."
    }

    def __init__(self, width=640, height=480, horizontal_fov_deg=60.0,
                 near=0.1, far=100.0):
        self.width, self.height = int(width), int(height)
        self.horizontal_fov_deg = float(horizontal_fov_deg)
        self.near, self.far = float(near), float(far)
        self.renderer = o3d.visualization.rendering.OffscreenRenderer(
            self.width, self.height)
        self.scene = self.renderer.scene
        self.scene.set_background([0.48, 0.58, 0.66, 1.0])
        self.scene.set_lighting(
            o3d.visualization.rendering.Open3DScene.LightingProfile.NO_SHADOWS,
            [0.0, -6.0, 12.0])
        self.materials = {}

    def add_mesh(self, name, mesh, color=None, unlit=False):
        material = o3d.visualization.rendering.MaterialRecord()
        material.shader = "defaultUnlit" if unlit else "defaultLit"
        if color is not None:
            material.base_color = [float(color[0]), float(color[1]),
                                   float(color[2]), 1.0]
        else:
            material.base_color = [1.0, 1.0, 1.0, 1.0]
        self.scene.add_geometry(name, mesh, material)
        self.materials[name] = material

    def render(self, pose, camera_basis):
        right, up, forward = camera_basis(pose.yaw, pose.pitch)
        eye = np.asarray(pose.position, dtype=float)
        center = eye + forward
        self.scene.camera.look_at(center, eye, up)
        self.scene.camera.set_projection(
            self.horizontal_fov_deg,
            self.width / self.height,
            self.near,
            self.far,
            o3d.visualization.rendering.Camera.FovType.Horizontal,
        )
        image = np.asarray(self.renderer.render_to_image()).copy()
        if image.ndim == 3 and image.shape[2] == 4:
            image = image[:, :, :3]
        return image

    def close(self):
        """Release Python references in the order required by OffscreenRenderer.

        The scene is owned by the renderer. Drop the scene wrapper and material
        references before dropping the renderer itself; otherwise Filament can
        attempt to destroy a background MaterialInstance while its Renderable
        is still alive.
        """
        self.materials.clear()
        scene = self.scene
        self.scene = None
        del scene

        renderer = self.renderer
        self.renderer = None
        del renderer


class Mid360ReferenceLidar:
    """
    Simplified ray-cast LiDAR using the Mid-360 reference envelope.
    Native published point rate is recorded as metadata; this simulation
    uses a lower configurable ray count for interactive speed.
    """
    REFERENCE = {
        "model": "Livox Mid-360",
        "horizontal_fov_deg": 360.0,
        "vertical_fov_deg": 59.0,
        "published_vertical_fov_limits_deg": [-7.0, 52.0],
        "simulation_mount_pitch_deg": -30.0,
        "published_point_rate_points_per_second": 200000,
        "published_frame_rate_hz": 10,
        "laser_wavelength_nm": 905,
        "laser_safety_class": "Class 1",
        "angular_precision_deg_1sigma": 0.15,
        "power_w_average": 6.5,
        "weight_g": 265,
        "ip_rating": "IP67",
        "published_range_m_at_10_percent_reflectivity": 40,
        "published_range_m_at_80_percent_reflectivity": 70,
        "published_range_precision_m_at_10m": 0.02,
        "simulation_note": "Ray density is reduced for interactive simulation; no vendor noise model is claimed."
    }

    def __init__(self, engine, azimuth_samples=180, elevation_samples=24,
                 max_range=40.0):
        self.engine = engine
        self.azimuth_samples = int(azimuth_samples)
        self.elevation_samples = int(elevation_samples)
        self.max_range = float(max_range)

    def capture(self, pose):
        az = np.linspace(-np.pi, np.pi, self.azimuth_samples, endpoint=False)
        # Manufacturer vertical scan limits are -7 to +52 degrees.
        # Apply an explicit 30-degree downward mounting pitch approximation.
        el = np.deg2rad(np.linspace(-7.0, 52.0, self.elevation_samples))
        aa, ee = np.meshgrid(az, el)
        local = np.stack([
            np.cos(ee) * np.cos(aa),
            np.cos(ee) * np.sin(aa),
            np.sin(ee)
        ], axis=-1).reshape(-1, 3)
        # Use drone yaw/pitch basis to orient the scan. Roll is omitted.
        yaw = float(pose.yaw)
        cy, sy = np.cos(yaw), np.sin(yaw)
        cp, sp = np.cos(np.deg2rad(30.0)), np.sin(np.deg2rad(30.0))
        rotation_y = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=float)
        rotation_z = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=float)
        rotation = rotation_z @ rotation_y
        directions = (rotation @ local.T).T.astype(np.float32)
        origins = np.repeat(np.asarray(pose.position, dtype=np.float32)[None, :],
                            len(directions), axis=0)
        rays = np.concatenate([origins, directions], axis=1)
        result = self.engine.scene.cast_rays(
            o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32))
        distances = result["t_hit"].numpy()
        valid = np.isfinite(distances) & (distances > 0) & (distances <= self.max_range)
        points = origins[valid] + directions[valid] * distances[valid, None]
        return points.astype(float)
