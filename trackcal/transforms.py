"""4x4 homogeneous rigid transforms."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def make(R: np.ndarray, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def inv(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    return make(R.T, -R.T @ t)


def apply(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.atleast_2d(pts)
    return pts @ T[:3, :3].T + T[:3, 3]


def random(rng: np.random.Generator, max_angle_deg: float = 180.0,
           max_translation: float = 100.0) -> np.ndarray:
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    angle = np.deg2rad(rng.uniform(-max_angle_deg, max_angle_deg))
    R = Rotation.from_rotvec(axis * angle).as_matrix()
    return make(R, rng.uniform(-max_translation, max_translation, 3))


def rotation_error_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """Angle of the rotation taking Ra to Rb."""
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return float(np.rad2deg(np.arccos(np.clip(c, -1.0, 1.0))))
