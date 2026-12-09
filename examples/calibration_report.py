"""Run the full calibration chain on simulated tracker data and write a report.

1. Identify marker arrays in an unlabelled point cloud.
2. Pivot-calibrate a navigated probe.
3. Hand-eye calibrate the robot's end-effector array (Park-Martin vs Tsai-Lenz,
   plus OpenCV when available).
4. Register patient fiducials and compare measured vs predicted TRE.

    python examples/calibration_report.py --out results
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from trackcal import (MarkerArray, fre, identify, motion_pairs, opencv_hand_eye,
                      paired_point, park_martin, pivot_calibration, predicted_tre,
                      residuals, simulate, tsai_lenz, opencv_available)
from trackcal import transforms as tf

TOL = {"pivot_rms_mm": 0.75, "probe_tip_err_mm": 0.5, "hand_eye_rot_deg": 0.2,
       "hand_eye_trans_mm": 1.0, "tre_mm": 2.0}


def status(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results")
    ap.add_argument("--noise", type=float, default=0.12, help="marker localisation noise, mm")
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# Tracking calibration report", "",
             f"Marker localisation noise: {args.noise} mm (1 sigma per axis)", ""]

    # 1. Marker identification ------------------------------------------------
    arrays = [MarkerArray("probe", simulate.PROBE_ARRAY),
              MarkerArray("robot", simulate.ROBOT_ARRAY),
              MarkerArray("patient", simulate.PATIENT_REF)]
    poses = {a.name: tf.random(rng, 60, 400) for a in arrays}
    cloud = np.vstack([simulate.observe(a.geometry, poses[a.name], rng, args.noise) for a in arrays])
    cloud = cloud[rng.permutation(len(cloud))]
    lines += ["## 1. Marker array identification", "",
              "| array | min distance gap (mm) | FRE (mm) | rotation err (deg) | translation err (mm) |",
              "|---|---|---|---|---|"]
    for a in arrays:
        det = identify(cloud, a)
        rot = tf.rotation_error_deg(det.pose[:3, :3], poses[a.name][:3, :3])
        tr = np.linalg.norm(det.pose[:3, 3] - poses[a.name][:3, 3])
        lines.append(f"| {a.name} | {a.min_distance_difference():.1f} | {det.fre_mm:.3f} | "
                     f"{rot:.3f} | {tr:.3f} |")

    # 2. Pivot calibration -----------------------------------------------------
    tip_true = np.array([2.0, -3.0, -180.0])
    pivot_true = np.array([100.0, 50.0, -1200.0])
    pres = pivot_calibration(simulate.pivot_poses(tip_true, pivot_true, rng, noise_mm=args.noise))
    tip_err = np.linalg.norm(pres.tip_in_tool - tip_true)
    lines += ["", "## 2. Probe pivot calibration", "",
              f"- Tip offset: {np.round(pres.tip_in_tool, 2).tolist()} mm "
              f"(true {tip_true.tolist()})",
              f"- RMS residual: {pres.rms_mm:.3f} mm — {status(pres.rms_mm < TOL['pivot_rms_mm'])}",
              f"- Tip error vs ground truth: {tip_err:.3f} mm — "
              f"{status(tip_err < TOL['probe_tip_err_mm'])}"]

    # 3. Hand-eye calibration --------------------------------------------------
    X_true = tf.make(tf.random(rng, 40, 0)[:3, :3], [20.0, -15.0, 95.0])
    F, M = simulate.hand_eye_data(X_true, rng, n=15, noise_mm=args.noise, joint_noise_deg=0.01)
    A, B = motion_pairs(F, M)
    lines += ["", "## 3. Robot hand-eye calibration (AX = XB)", "",
              "| method | rotation err (deg) | translation err (mm) | mean residual (mm) | status |",
              "|---|---|---|---|---|"]
    solutions = {"Park-Martin": park_martin(A, B), "Tsai-Lenz": tsai_lenz(A, B)}
    if opencv_available():
        for m in ("TSAI", "PARK", "HORAUD", "DANIILIDIS"):
            solutions[f"OpenCV {m}"] = opencv_hand_eye(F, M, m)
    for name, X in solutions.items():
        r = tf.rotation_error_deg(X[:3, :3], X_true[:3, :3])
        t = np.linalg.norm(X[:3, 3] - X_true[:3, 3])
        _, tres = residuals(X, A, B)
        ok = r < TOL["hand_eye_rot_deg"] and t < TOL["hand_eye_trans_mm"]
        lines.append(f"| {name} | {r:.4f} | {t:.3f} | {tres.mean():.3f} | {status(ok)} |")

    # 4. Patient registration and TRE ------------------------------------------
    fid_ct = np.array([[0, 0, 0], [80, 10, 5], [10, 120, -5], [90, 110, 10], [45, 60, 40]], float)
    targets_ct = np.array([[40, 50, -30], [45, 60, -50], [50, 70, -70]], float)  # deep targets
    T_true = tf.random(rng, 30, 200)
    trials, measured = 500, []
    for _ in range(trials):
        fid_world = tf.apply(T_true, fid_ct) + rng.normal(0, args.noise, fid_ct.shape)
        T = paired_point(fid_ct, fid_world)
        measured.append(np.linalg.norm(tf.apply(T, targets_ct) - tf.apply(T_true, targets_ct), axis=1))
    measured = np.sqrt((np.array(measured) ** 2).mean(axis=0))
    fle_rms = args.noise * np.sqrt(3)
    predicted = predicted_tre(fid_ct, targets_ct, fle_rms)
    one = paired_point(fid_ct, tf.apply(T_true, fid_ct) + rng.normal(0, args.noise, fid_ct.shape))
    lines += ["", "## 4. Patient fiducial registration", "",
              f"Single-trial FRE: {fre(one, fid_ct, tf.apply(T_true, fid_ct)):.3f} mm. "
              f"TRE over {trials} trials:", "",
              "| target depth below fiducials (mm) | measured RMS TRE (mm) | predicted (Fitzpatrick) | status |",
              "|---|---|---|---|"]
    for tgt, m, p in zip(targets_ct, measured, predicted):
        lines.append(f"| {-tgt[2]:.0f} | {m:.3f} | {p:.3f} | {status(m < TOL['tre_mm'])} |")

    report = "\n".join(lines) + "\n"
    (out / "report.md").write_text(report)
    print(report)
    print(f"report written to {out / 'report.md'}")


if __name__ == "__main__":
    main()
