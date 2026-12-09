# Tracking calibration report

Marker localisation noise: 0.12 mm (1 sigma per axis)

## 1. Marker array identification

| array | min distance gap (mm) | FRE (mm) | rotation err (deg) | translation err (mm) |
|---|---|---|---|---|
| probe | 1.8 | 0.075 | 0.365 | 0.132 |
| robot | 1.2 | 0.185 | 0.088 | 0.165 |
| patient | 2.1 | 0.150 | 0.054 | 0.104 |

## 2. Probe pivot calibration

- Tip offset: [1.84, -2.97, -180.29] mm (true [2.0, -3.0, -180.0])
- RMS residual: 0.580 mm — PASS
- Tip error vs ground truth: 0.330 mm — PASS

## 3. Robot hand-eye calibration (AX = XB)

| method | rotation err (deg) | translation err (mm) | mean residual (mm) | status |
|---|---|---|---|---|
| Park-Martin | 0.0633 | 0.087 | 0.970 | PASS |
| Tsai-Lenz | 0.0582 | 0.081 | 0.959 | PASS |

## 4. Patient fiducial registration

Single-trial FRE: 0.222 mm. TRE over 500 trials:

| target depth below fiducials (mm) | measured RMS TRE (mm) | predicted (Fitzpatrick) | status |
|---|---|---|---|
| 30 | 0.120 | 0.117 | PASS |
| 50 | 0.144 | 0.139 | PASS |
| 70 | 0.172 | 0.167 | PASS |
