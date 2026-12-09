"""Hand-eye calibration: where is the marker array on the robot's flange?

A marker array is bolted to the robot end effector and watched by a fixed
optical camera. With flange poses F_i (from robot kinematics) and array poses
M_i (from the camera), the unknown flange-to-array transform X satisfies

    (F_i^-1 F_j) X = X (M_i^-1 M_j)          i.e.  A X = X B

This module solves it two independent ways, the Park & Martin (1994) and
Tsai & Lenz (1989) closed forms, and can also call OpenCV's implementation
when the installed build provides ``cv2.calibrateHandEye``.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import sqrtm
from scipy.spatial.transform import Rotation

from . import transforms as tf


def motion_pairs(flange_poses, array_poses):
    """Relative motions (A_k, B_k) between consecutive stations."""
    A, B = [], []
    for k in range(len(flange_poses) - 1):
        A.append(tf.inv(flange_poses[k]) @ flange_poses[k + 1])
        B.append(tf.inv(array_poses[k]) @ array_poses[k + 1])
    return A, B


def park_martin(A_list, B_list) -> np.ndarray:
    """Solve AX = XB for X (4x4)."""
    M = np.zeros((3, 3))
    for A, B in zip(A_list, B_list):
        alpha = Rotation.from_matrix(A[:3, :3]).as_rotvec()
        beta = Rotation.from_matrix(B[:3, :3]).as_rotvec()
        M += np.outer(beta, alpha)
    R = np.real(sqrtm(np.linalg.inv(M.T @ M))) @ M.T
    # Project onto SO(3) to clean up numerical drift.
    U, _, Vt = np.linalg.svd(R)
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt

    return tf.make(R, _translation(R, A_list, B_list))


def _skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def _translation(R, A_list, B_list):
    C = np.vstack([A[:3, :3] - np.eye(3) for A in A_list])
    d = np.concatenate([R @ B[:3, 3] - A[:3, 3] for A, B in zip(A_list, B_list)])
    t, *_ = np.linalg.lstsq(C, d, rcond=None)
    return t


def tsai_lenz(A_list, B_list) -> np.ndarray:
    """Solve AX = XB with Tsai & Lenz's modified-Rodrigues formulation."""
    def mod_rodrigues(R):
        rv = Rotation.from_matrix(R).as_rotvec()
        th = np.linalg.norm(rv)
        return np.zeros(3) if th < 1e-12 else 2.0 * np.sin(th / 2.0) * rv / th

    S, d = [], []
    for A, B in zip(A_list, B_list):
        pa, pb = mod_rodrigues(A[:3, :3]), mod_rodrigues(B[:3, :3])
        S.append(_skew(pa + pb))
        d.append(pb - pa)
    p_prime, *_ = np.linalg.lstsq(np.vstack(S), np.concatenate(d), rcond=None)
    p = 2.0 * p_prime / np.sqrt(1.0 + p_prime @ p_prime)
    n2 = p @ p
    R = (1 - n2 / 2) * np.eye(3) + 0.5 * (np.outer(p, p) + np.sqrt(4 - n2) * _skew(p))
    return tf.make(R, _translation(R, A_list, B_list))


def opencv_available() -> bool:
    try:
        import cv2
        return hasattr(cv2, "calibrateHandEye")
    except ImportError:
        return False


def opencv_hand_eye(flange_poses, array_poses, method: str = "TSAI") -> np.ndarray:
    """Same problem via cv2.calibrateHandEye (methods: TSAI, PARK, HORAUD, ANDREFF, DANIILIDIS).

    OpenCV's eye-in-hand formulation is gripper->base and target->camera; with a
    fixed camera and an array on the flange we pass the inverted camera poses,
    which turns it into the same AX = XB problem.
    """
    import cv2

    if not hasattr(cv2, "calibrateHandEye"):
        raise RuntimeError("this OpenCV build has no calibrateHandEye; use park_martin or tsai_lenz")
    methods = {"TSAI": cv2.CALIB_HAND_EYE_TSAI, "PARK": cv2.CALIB_HAND_EYE_PARK,
               "HORAUD": cv2.CALIB_HAND_EYE_HORAUD, "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
               "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS}
    R_g2b = [F[:3, :3] for F in flange_poses]
    t_g2b = [F[:3, 3] for F in flange_poses]
    cam = [tf.inv(M) for M in array_poses]       # camera expressed in array frame
    R_t2c = [C[:3, :3] for C in cam]
    t_t2c = [C[:3, 3] for C in cam]
    R, t = cv2.calibrateHandEye(R_g2b, t_g2b, R_t2c, t_t2c, method=methods[method])
    return tf.make(R, t.ravel())


def residuals(X, A_list, B_list):
    """Per-motion rotation (deg) and translation (mm) residuals of AX - XB."""
    rot, trans = [], []
    for A, B in zip(A_list, B_list):
        L, Rr = A @ X, X @ B
        rot.append(tf.rotation_error_deg(L[:3, :3], Rr[:3, :3]))
        trans.append(np.linalg.norm(L[:3, 3] - Rr[:3, 3]))
    return np.array(rot), np.array(trans)
