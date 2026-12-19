from __future__ import annotations
import numpy as np


def camera_basis_from_yaw_pitch(yaw, pitch):
    """Pure camera-orientation math; does not expose the environment or sensor scene."""
    forward = np.array([
        np.cos(pitch) * np.cos(yaw),
        np.cos(pitch) * np.sin(yaw),
        np.sin(pitch),
    ], dtype=float)
    forward /= np.linalg.norm(forward)
    right = np.array([np.sin(yaw), -np.cos(yaw), 0.0], dtype=float)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    up /= np.linalg.norm(up)
    return right, up, forward


def intrinsics(width, height, hfov_deg):
    """Pinhole intrinsics (fx, fy, cx, cy) with square pixels."""
    fx = width / (2.0 * np.tan(np.deg2rad(hfov_deg) / 2.0))
    return fx, fx, (width - 1) / 2.0, (height - 1) / 2.0


def vertical_fov_rad(width, height, hfov_deg):
    return 2.0 * np.arctan(np.tan(np.deg2rad(hfov_deg) / 2.0) * height / width)
