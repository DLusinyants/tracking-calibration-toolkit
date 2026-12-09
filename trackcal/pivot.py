"""Pivot calibration: find a tracked tool's tip relative to its marker array.

The tool tip is held in a divot and the tool is swivelled around it. For every
tracked pose (R_i, t_i) of the array, the tip stays at the same world point:

    R_i @ p_tip + t_i = p_pivot

Stacking all poses gives the linear system [R_i  -I] [p_tip; p_pivot] = -t_i,
solved by least squares.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PivotResult:
    tip_in_tool: np.ndarray      # tip offset in the marker-array frame (mm)
    pivot_in_world: np.ndarray   # divot location in camera frame (mm)
    rms_mm: float                # RMS residual; a good calibration is well under 0.5 mm


def pivot_calibration(poses: list[np.ndarray]) -> PivotResult:
    if len(poses) < 3:
        raise ValueError("need at least 3 poses")
    A, b = [], []
    for T in poses:
        A.append(np.hstack([T[:3, :3], -np.eye(3)]))
        b.append(-T[:3, 3])
    A, b = np.vstack(A), np.concatenate(b)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    resid = (A @ x - b).reshape(-1, 3)
    rms = float(np.sqrt((resid ** 2).sum(axis=1).mean()))
    return PivotResult(x[:3], x[3:], rms)
