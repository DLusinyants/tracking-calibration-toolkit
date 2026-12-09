"""Synthetic tracking data with realistic noise, for demos and tests."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from . import transforms as tf
from .registration import paired_point

# Four-sphere arrays with distinct inter-marker distances (mm), similar in size
# to commercial passive arrays.
PROBE_ARRAY = np.array([[0, 0, 0], [50, 0, 0], [0, 85, 0], [32, 40, 20]], float)
ROBOT_ARRAY = np.array([[0, 0, 0], [70, 0, 0], [0, 45, 0], [55, 60, 10]], float)
PATIENT_REF = np.array([[0, 0, 0], [60, 0, 0], [0, 95, 0], [-25, 50, 15]], float)


def observe(geometry: np.ndarray, pose: np.ndarray, rng, noise_mm: float) -> np.ndarray:
    """Marker centres as a camera would see them: posed, noisy, shuffled."""
    pts = tf.apply(pose, geometry) + rng.normal(0, noise_mm, geometry.shape)
    return pts[rng.permutation(len(pts))]


def tracked_pose(geometry, pose, rng, noise_mm):
    """Pose the camera would report for an array (registration of noisy markers)."""
    noisy = tf.apply(pose, geometry) + rng.normal(0, noise_mm, geometry.shape)
    return paired_point(geometry, noisy)


def pivot_poses(tip_in_tool, pivot_world, rng, n=40, cone_deg=35.0, noise_mm=0.1,
                geometry=PROBE_ARRAY):
    """Poses of a probe array swivelled around a divot, as reported by the camera."""
    poses = []
    for _ in range(n):
        # Random tilt within a cone around +z plus a random spin about the shaft.
        tilt = Rotation.from_rotvec(rng.normal(size=3) * np.deg2rad(cone_deg) / 2)
        R = tilt.as_matrix()
        t = pivot_world - R @ tip_in_tool
        poses.append(tracked_pose(geometry, tf.make(R, t), rng, noise_mm))
    return poses


def hand_eye_data(X_true, rng, n=15, noise_mm=0.1, joint_noise_deg=0.0,
                  geometry=ROBOT_ARRAY):
    """Flange poses (robot) and array poses (camera) for n robot stations."""
    Y = tf.make(Rotation.from_euler("xyz", [180, 0, 30], degrees=True).as_matrix(),
                [1500.0, 200.0, 900.0])   # base -> camera (fixed, unknown to the solver)
    flange, array = [], []
    for _ in range(n):
        R = Rotation.from_rotvec(rng.normal(size=3) * 0.6).as_matrix()
        F = tf.make(R, rng.uniform([300, -300, 200], [700, 300, 600]))
        if joint_noise_deg:
            dR = Rotation.from_rotvec(rng.normal(0, np.deg2rad(joint_noise_deg), 3)).as_matrix()
            F_meas = tf.make(F[:3, :3] @ dR, F[:3, 3])
        else:
            F_meas = F
        M_true = tf.inv(Y) @ F @ X_true          # array -> camera
        flange.append(F_meas)
        array.append(tracked_pose(geometry, M_true, rng, noise_mm))
    return flange, array
