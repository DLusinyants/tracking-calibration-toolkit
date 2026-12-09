"""Paired-point rigid registration and its error statistics.

* FRE (fiducial registration error): RMS residual at the fiducials after fitting.
* TRE (target registration error): error at a point of interest that was not
  used in the fit, which is what matters clinically.

Fitzpatrick, West & Maurer (1998) give the expected TRE from fiducial
localisation error (FLE) and the fiducial layout:

    TRE^2(r) ~= FLE^2 / N * (1 + 1/3 * sum_k d_k^2 / f_k^2)

where d_k is the target's distance from principal axis k of the fiducial
configuration and f_k is the RMS distance of the fiducials from that axis.
"""

from __future__ import annotations

import numpy as np

from . import _native
from . import transforms as tf


def paired_point(source: np.ndarray, target: np.ndarray, backend: str = "numpy") -> np.ndarray:
    """Least-squares rigid transform T with T(source) ~= target.

    ``backend="numpy"`` uses the SVD method (Arun / Umeyama); ``"native"`` uses
    the C++ core's closed-form quaternion method (Horn). Both give the same answer.
    """
    source, target = np.asarray(source, float), np.asarray(target, float)
    if source.shape != target.shape or source.shape[0] < 3:
        raise ValueError("need at least 3 paired points of the same shape")
    if backend == "native":
        return _native.paired_point(source, target)[0]
    if backend != "numpy":
        raise ValueError(f"unknown backend {backend!r}")
    cs, ct = source.mean(axis=0), target.mean(axis=0)
    H = (source - cs).T @ (target - ct)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])   # no reflections
    R = Vt.T @ D @ U.T
    return tf.make(R, ct - R @ cs)


def fre(T: np.ndarray, source: np.ndarray, target: np.ndarray) -> float:
    """RMS fiducial registration error (same units as the points)."""
    d = tf.apply(T, source) - target
    return float(np.sqrt((d ** 2).sum(axis=1).mean()))


def predicted_tre(fiducials: np.ndarray, targets: np.ndarray, fle_rms: float) -> np.ndarray:
    """Expected RMS TRE at each target for isotropic fiducial localisation error."""
    fiducials = np.asarray(fiducials, float)
    targets = np.atleast_2d(targets).astype(float)
    n = len(fiducials)
    c = fiducials.mean(axis=0)
    X = fiducials - c
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    axes = Vt                                            # principal axes (rows)

    def dist_to_axis(p, a):
        p = np.atleast_2d(p)
        along = p @ a
        return np.sqrt(np.maximum((p ** 2).sum(axis=1) - along ** 2, 0.0))

    f2 = np.array([np.mean(dist_to_axis(X, a) ** 2) for a in axes])
    d2 = np.stack([dist_to_axis(targets - c, a) ** 2 for a in axes], axis=1)
    return np.sqrt(fle_rms ** 2 / n * (1.0 + (d2 / f2).sum(axis=1) / 3.0))
