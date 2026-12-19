"""Quick dependency and off-screen renderer smoke test."""
import sys
import numpy as np
import open3d as o3d
import cv2


def main():
    print("Python:", sys.version.split()[0])
    print("Open3D:", o3d.__version__)
    print("NumPy:", np.__version__)
    print("OpenCV:", cv2.__version__)
    if not hasattr(o3d.visualization, "rendering"):
        raise RuntimeError("This Open3D build does not expose visualization.rendering")
    renderer = o3d.visualization.rendering.OffscreenRenderer(320, 240)
    mesh = o3d.geometry.TriangleMesh.create_sphere(radius=1.0)
    mesh.compute_vertex_normals()
    material = o3d.visualization.rendering.MaterialRecord()
    material.shader = "defaultUnlit"
    material.base_color = [0.9, 0.1, 0.8, 1.0]
    renderer.scene.add_geometry("test_sphere", mesh, material)
    renderer.scene.camera.look_at([0, 0, 0], [0, 0, 4], [0, 1, 0])
    renderer.scene.camera.set_projection(
        60.0, 320/240, 0.1, 20.0,
        o3d.visualization.rendering.Camera.FovType.Horizontal)
    image = np.asarray(renderer.render_to_image())
    if image.size == 0 or image.max() == 0:
        raise RuntimeError("Off-screen renderer returned an empty/black image")
    print("Off-screen renderer: PASS", image.shape, image.dtype)
    print("Open3D interactive visualizer:", hasattr(o3d.visualization, "VisualizerWithKeyCallback"))
    print("Environment ready. Run experiments\\run_interactive_simulation.py")


if __name__ == "__main__":
    main()
