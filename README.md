# Tracking Calibration Toolkit

The calibration chain behind optical surgical navigation:

1. working out which tracked spheres belong to which tool,
2. where a probe's tip is,
3. where the marker array sits on the robot, and
4. how accurately the patient has been registered.

Each step is validated against tracker data with known ground truth and realistic noise.

## What it does

| Module | Purpose |
|---|---|
| `trackcal/markers.py` | Identifies marker arrays in an unlabelled point cloud by matching inter-marker distance signatures, then computes each array's pose |
| `trackcal/registration.py` | Paired-point rigid registration (SVD, no reflections), fiducial registration error, and Fitzpatrick's predicted target registration error |
| `trackcal/pivot.py` | Pivot calibration: least-squares tip offset of a tracked probe swivelled in a divot |
| `trackcal/handeye.py` | Robot hand-eye calibration (AX = XB) with two independent closed forms, Park-Martin and Tsai-Lenz, plus OpenCV's when the build includes it |
| `trackcal/simulate.py` | Synthetic arrays, pivot sweeps and robot stations with tracking and joint noise |
| `cpp/include/trackcal/core.hpp` | Header-only C++17 core: Horn quaternion registration (Jacobi eigensolver), pivot calibration (Cholesky), pruned marker-identification search |
| `cpp/pivot_cli.cpp` | `pivot_calibrate` command-line tool that reads tracker CSV exports |

## Sample report

`examples/calibration_report.py` runs the whole chain and writes a pass/fail
report. With 0.12 mm marker noise:

```
## 2. Probe pivot calibration
- Tip offset: [1.84, -2.97, -180.29] mm (true [2.0, -3.0, -180.0])
- RMS residual: 0.580 mm — PASS
- Tip error vs ground truth: 0.330 mm — PASS

## 3. Robot hand-eye calibration (AX = XB)
| method      | rotation err (deg) | translation err (mm) |
| Park-Martin | 0.0633             | 0.087                |
| Tsai-Lenz   | 0.0582             | 0.081                |

## 4. Patient fiducial registration
| target depth (mm) | measured RMS TRE (mm) | predicted (Fitzpatrick) |
| 30                | 0.120                 | 0.117                   |
| 50                | 0.144                 | 0.139                   |
| 70                | 0.172                 | 0.167                   |
```

Simulated TRE over 500 trials matches the analytical prediction to within a
few hundredths of a millimetre. It also shows error growing with distance from
the fiducials, which is why reference arrays go close to the surgical level.
The full report is in [docs/sample_report.md](docs/sample_report.md).

## C++ core

The registration, pivot calibration and marker identification are also
implemented as a dependency-free, header-only C++17 library. It is exposed to
Python through a C ABI (`ctypes`), and the tests check that it gives the same
answers as the NumPy versions.

```bash
cmake -S cpp -B build
cmake --build build --config Release     # library goes into trackcal/
ctest --test-dir build -C Release        # C++ unit tests
python examples/benchmark_native.py
```

Pass `backend="native"` to `paired_point`, `pivot_calibration` or `identify`.

Marker identification with three arrays plus stray reflections in view:

```
 points in view  python ms   C++ ms  speed-up  same answer
             12      291.2    0.065     4471x         True
             16      765.5    0.062    12274x         True
             20     2340.2    0.076    30931x         True
             24     5667.3    0.076    74432x         True
```

Most of that gain comes from the algorithm rather than the language. The C++
version prunes a labelling as soon as one distance mismatch exceeds the best
found so far, while the Python version scores every permutation. It's the
difference between a search that keeps up with a 60 Hz tracker and one that
doesn't once reflections appear.

### Command-line pivot calibration

```bash
python examples/make_pivot_csv.py results/pivot_poses.csv   # or use a real tracker export
./build/pivot_calibrate results/pivot_poses.csv
```
```
poses          : 40
tip in tool    : 1.919 -2.823 -179.907 mm
pivot in world : 99.881 50.167 -1199.926 mm
RMS residual   : 0.600 mm  (PASS)
```

The CSV format is one pose per line, either `tx,ty,tz,qw,qx,qy,qz` or 16
numbers for a row-major 4x4 matrix.

## Usage

```bash
pip install -r requirements.txt
python examples/calibration_report.py --noise 0.12 --out results
pytest
```

```python
from trackcal import pivot_calibration, simulate
import numpy as np

rng = np.random.default_rng(0)
poses = simulate.pivot_poses(tip_in_tool=np.array([0, 0, -180.0]),
                             pivot_world=np.array([0, 0, -1000.0]), rng=rng)
print(pivot_calibration(poses))
```

## Notes

- Units are millimetres throughout. Transforms are 4x4 homogeneous matrices.
- The OpenCV comparison test is skipped automatically if the installed OpenCV
  build doesn't include `calibrateHandEye`.

## Next steps

- Read real tracker output (for example NDI Polaris TSV exports).
- Add iterative refinement (nonlinear least squares) after the closed-form
  hand-eye solution.
- Model anisotropic fiducial localisation error. Cameras are less accurate
  along the viewing direction.

## License

MIT
