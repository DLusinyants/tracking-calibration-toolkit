"""Time marker identification in a crowded scene: Python vs the C++ core.

    python examples/benchmark_native.py
"""

from __future__ import annotations

import time

import numpy as np

from trackcal import MarkerArray, identify, simulate
from trackcal import _native
from trackcal import transforms as tf


def main() -> None:
    if not _native.available():
        raise SystemExit("C++ library not built: cmake -S cpp -B build && cmake --build build --config Release")
    rng = np.random.default_rng(0)
    arrays = [MarkerArray("probe", simulate.PROBE_ARRAY), MarkerArray("robot", simulate.ROBOT_ARRAY),
              MarkerArray("patient", simulate.PATIENT_REF)]
    print(_native.version())
    print(f"{'points in view':>15} {'python ms':>10} {'C++ ms':>8} {'speed-up':>9} {'same answer':>12}")
    for strays in (0, 4, 8, 12):
        cloud = np.vstack([simulate.observe(a.geometry, tf.random(rng, 60, 300), rng, 0.1) for a in arrays]
                          + [rng.uniform(-400, 400, (strays, 3))])
        t0 = time.perf_counter()
        py = [identify(cloud, a) for a in arrays]
        t1 = time.perf_counter()
        for _ in range(20):
            cc = [identify(cloud, a, backend="native") for a in arrays]
        t2 = time.perf_counter()
        same = all(p.indices == c.indices for p, c in zip(py, cc))
        tp, tc = (t1 - t0) * 1e3, (t2 - t1) / 20 * 1e3
        print(f"{len(cloud):>15} {tp:>10.1f} {tc:>8.3f} {tp / tc:>8.0f}x {str(same):>12}")


if __name__ == "__main__":
    main()
