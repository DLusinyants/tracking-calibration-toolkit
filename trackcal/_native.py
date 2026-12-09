"""ctypes binding to the C++ core in ``cpp/`` (built with CMake, see README).

``available()`` is False until the library is built; the Python functions
then use their NumPy implementations.
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_NAMES = {"win32": ["trackcal_native.dll", "libtrackcal_native.dll"],
          "darwin": ["libtrackcal_native.dylib"]}.get(sys.platform, ["libtrackcal_native.so"])
_lib = None
_D = ctypes.POINTER(ctypes.c_double)


def _load():
    global _lib
    if _lib is not None:
        return _lib
    for path in [os.environ.get("TRACKCAL_NATIVE_LIB", "")] + [str(_HERE / n) for n in _NAMES]:
        if path and Path(path).is_file():
            lib = ctypes.CDLL(path)
            lib.tc_paired_point.argtypes = [_D, _D, ctypes.c_int, _D, _D]
            lib.tc_pivot_calibration.argtypes = [_D, ctypes.c_int, _D, _D, _D]
            lib.tc_identify.argtypes = [_D, ctypes.c_int, _D, ctypes.c_int, ctypes.c_double,
                                        ctypes.POINTER(ctypes.c_int), _D, _D]
            lib.tc_version.restype = ctypes.c_char_p
            _lib = lib
            return lib
    return None


def available() -> bool:
    return _load() is not None


def version() -> str | None:
    lib = _load()
    return lib.tc_version().decode() if lib else None


def _arr(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64)


def _p(a: np.ndarray):
    return a.ctypes.data_as(_D)


def _require():
    lib = _load()
    if lib is None:
        raise RuntimeError("native library not built; see README 'C++ core'")
    return lib


def paired_point(source, target):
    lib = _require()
    s, t = _arr(source), _arr(target)
    T, fre = np.empty(16), ctypes.c_double()
    if lib.tc_paired_point(_p(s), _p(t), len(s), _p(T), ctypes.byref(fre)) != 0:
        raise ValueError("paired-point registration failed (need >= 3 paired points)")
    return T.reshape(4, 4), fre.value


def pivot_calibration(poses):
    lib = _require()
    P = _arr(np.stack(poses))
    tip, pivot, rms = np.empty(3), np.empty(3), ctypes.c_double()
    if lib.tc_pivot_calibration(_p(P), len(P), _p(tip), _p(pivot), ctypes.byref(rms)) != 0:
        raise ValueError("pivot calibration failed (degenerate poses?)")
    return tip, pivot, rms.value


def identify(points, geometry, max_fre_mm=1.0):
    """Returns (indices, pose, fre) or None if the array isn't found."""
    lib = _require()
    pts, geo = _arr(points), _arr(geometry)
    idx = (ctypes.c_int * len(geo))()
    T, fre = np.empty(16), ctypes.c_double()
    rc = lib.tc_identify(_p(pts), len(pts), _p(geo), len(geo), float(max_fre_mm), idx, _p(T),
                         ctypes.byref(fre))
    if rc == 1:
        raise ValueError("identification failed")
    if rc == 2:
        return None
    return tuple(idx), T.reshape(4, 4), fre.value
