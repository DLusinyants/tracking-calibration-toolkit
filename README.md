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
