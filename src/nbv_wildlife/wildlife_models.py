from __future__ import annotations
import numpy as np
import open3d as o3d


def _ellipsoid(center, scale, color, resolution=14):
    mesh = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=resolution)
    mesh.vertices = o3d.utility.Vector3dVector(np.asarray(mesh.vertices) * np.asarray(scale, dtype=float))
    mesh.translate(np.asarray(center, dtype=float))
    mesh.paint_uniform_color(list(color))
    mesh.compute_vertex_normals()
    return mesh


def create_wildlife_model(center, dimensions, color=(0.92, 0.04, 0.78)):
    """Stylized quadruped proxy. It is a visual target, not a species model."""
    c = np.asarray(center, dtype=float)
    length, width, height = np.asarray(dimensions, dtype=float)
    # All components share one saturated color so image segmentation can find
    # the rendered proxy. This is a synthetic detector benchmark marker.
    parts = []
    base_z = c[2] - height * 0.5
    body_z = base_z + height * 0.57
    parts.append(_ellipsoid([c[0], c[1], body_z],
                            [length * 0.43, width * 0.34, height * 0.27], color))
    head_x = c[0] + length * 0.39
    head_z = base_z + height * 0.77
    parts.append(_ellipsoid([head_x, c[1], head_z],
                            [length * 0.16, width * 0.17, height * 0.18], color))
    neck = o3d.geometry.TriangleMesh.create_cylinder(
        radius=max(width * 0.085, 0.06), height=height * 0.30, resolution=10)
    neck.rotate(o3d.geometry.get_rotation_matrix_from_xyz([0, np.pi / 5, 0]), center=[0, 0, 0])
    neck.translate([c[0] + length * 0.30, c[1], base_z + height * 0.64])
    neck.paint_uniform_color(list(color))
    neck.compute_vertex_normals()
    parts.append(neck)
    for dx in (-length * 0.27, length * 0.25):
        for dy in (-width * 0.21, width * 0.21):
            leg = o3d.geometry.TriangleMesh.create_cylinder(
                radius=max(width * 0.055, 0.045), height=height * 0.48, resolution=8)
            leg.translate([c[0] + dx, c[1] + dy, base_z + height * 0.24])
            leg.paint_uniform_color(list(color))
            leg.compute_vertex_normals()
            parts.append(leg)
    tail = _ellipsoid([c[0] - length * 0.46, c[1], base_z + height * 0.60],
                      [length * 0.10, width * 0.07, height * 0.07], color, 10)
    parts.append(tail)
    merged = o3d.geometry.TriangleMesh()
    for part in parts:
        merged += part
    merged.compute_vertex_normals()
    return merged


def create_drone_model(center):
    """Simple quadrotor visualization mesh; not an aerodynamic CAD model."""
    c = np.asarray(center, dtype=float)
    parts = []

    body = o3d.geometry.TriangleMesh.create_box(width=0.72, height=0.48, depth=0.16)
    body.translate(c + np.array([-0.36, -0.24, -0.08]))
    body.paint_uniform_color([0.08, 0.16, 0.24])
    body.compute_vertex_normals()
    parts.append(body)

    arm_x = o3d.geometry.TriangleMesh.create_box(width=1.35, height=0.075, depth=0.07)
    arm_x.translate(c + np.array([-0.675, -0.0375, -0.035]))
    arm_x.paint_uniform_color([0.24, 0.28, 0.32])
    arm_x.compute_vertex_normals()
    parts.append(arm_x)

    arm_y = o3d.geometry.TriangleMesh.create_box(width=0.075, height=1.05, depth=0.07)
    arm_y.translate(c + np.array([-0.0375, -0.525, -0.035]))
    arm_y.paint_uniform_color([0.24, 0.28, 0.32])
    arm_y.compute_vertex_normals()
    parts.append(arm_y)

    for dx in (-0.53, 0.53):
        for dy in (-0.42, 0.42):
            motor = o3d.geometry.TriangleMesh.create_cylinder(
                radius=0.095, height=0.10, resolution=12)
            motor.translate(c + np.array([dx, dy, 0.02]))
            motor.paint_uniform_color([0.12, 0.14, 0.17])
            motor.compute_vertex_normals()
            parts.append(motor)

            prop = o3d.geometry.TriangleMesh.create_cylinder(
                radius=0.25, height=0.018, resolution=20)
            prop.translate(c + np.array([dx, dy, 0.12]))
            prop.paint_uniform_color([0.58, 0.62, 0.66])
            prop.compute_vertex_normals()
            parts.append(prop)

    camera = o3d.geometry.TriangleMesh.create_sphere(radius=0.105, resolution=12)
    camera.translate(c + np.array([0.30, 0.0, -0.12]))
    camera.paint_uniform_color([0.03, 0.04, 0.05])
    camera.compute_vertex_normals()
    parts.append(camera)

    merged = o3d.geometry.TriangleMesh()
    for part in parts:
        merged += part
    merged.compute_vertex_normals()
    return merged
