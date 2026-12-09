"""Identify a rigid marker array among unlabelled points from an optical tracker.

An optical tracker reports sphere centres with no labels. Each array on a tool
or patient reference has a unique set of inter-marker distances, so the
labelling is the permutation whose distance matrix best matches the array's
known geometry. The array's pose then follows from paired-point registration.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations

import numpy as np

from . import _native
from .registration import fre, paired_point


def distance_matrix(pts: np.ndarray) -> np.ndarray:
    d = pts[:, None, :] - pts[None, :, :]
    return np.linalg.norm(d, axis=-1)


@dataclass
class MarkerArray:
    name: str
    geometry: np.ndarray            # (N, 3) marker positions in the array's own frame, mm

    def min_distance_difference(self) -> float:
        """Smallest gap between any two inter-marker distances. Arrays need this to
        be well above tracking noise (a few mm) to be told apart reliably."""
        d = distance_matrix(self.geometry)
        iu = np.triu_indices(len(d), 1)
        vals = np.sort(d[iu])
        return float(np.min(np.diff(vals))) if len(vals) > 1 else np.inf


@dataclass
class Detection:
    name: str
    pose: np.ndarray                # array frame -> camera frame
    indices: tuple                  # detected point index for each geometry marker
    fre_mm: float


def identify(points: np.ndarray, array: MarkerArray, max_fre_mm: float = 1.0,
             backend: str = "numpy") -> Detection | None:
    """Find ``array`` among ``points``. Returns None if no labelling fits well enough.

    ``backend="native"`` runs the C++ depth-first search, which prunes labellings
    as soon as a distance mismatch exceeds the best found so far. It is much
    faster when the camera sees many spheres.
    """
    points = np.asarray(points, float)
    if backend == "native":
        hit = _native.identify(points, array.geometry, max_fre_mm)
        return None if hit is None else Detection(array.name, hit[1], hit[0], hit[2])
    if backend != "numpy":
        raise ValueError(f"unknown backend {backend!r}")
    n = len(array.geometry)
    if len(points) < n:
        return None
    ref = distance_matrix(array.geometry)
    best = None
    for perm in permutations(range(len(points)), n):
        cand = points[list(perm)]
        cost = np.abs(distance_matrix(cand) - ref).max()
        if best is None or cost < best[0]:
            best = (cost, perm)
    perm = best[1]
    matched = points[list(perm)]
    T = paired_point(array.geometry, matched)
    err = fre(T, array.geometry, matched)
    if err > max_fre_mm:
        return None
    return Detection(array.name, T, tuple(perm), err)
