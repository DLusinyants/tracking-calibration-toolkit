"""Write simulated pivot poses in tracker export format (tx,ty,tz,qw,qx,qy,qz)
for the C++ command-line tool:

    python examples/make_pivot_csv.py results/pivot_poses.csv
    ./build/pivot_calibrate results/pivot_poses.csv
"""

import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from trackcal import simulate

out = Path(sys.argv[1] if len(sys.argv) > 1 else "results/pivot_poses.csv")
out.parent.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)
poses = simulate.pivot_poses(np.array([2.0, -3.0, -180.0]), np.array([100.0, 50.0, -1200.0]), rng,
                             noise_mm=0.12)
with out.open("w") as f:
    f.write("# tx,ty,tz,qw,qx,qy,qz  (true tip 2,-3,-180 mm; true pivot 100,50,-1200 mm)\n")
    for T in poses:
        x, y, z, w = Rotation.from_matrix(T[:3, :3]).as_quat()
        f.write(",".join(f"{v:.6f}" for v in (*T[:3, 3], w, x, y, z)) + "\n")
print(f"wrote {len(poses)} poses to {out}")
