import numpy as np
import pytest

from trackcal import (MarkerArray, fre, identify, motion_pairs, opencv_available,
                      opencv_hand_eye, paired_point, park_martin, pivot_calibration,
                      predicted_tre, simulate, tsai_lenz)
from trackcal import transforms as tf


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_paired_point_exact(rng):
    src = rng.uniform(-50, 50, (6, 3))
    T = tf.random(rng)
    est = paired_point(src, tf.apply(T, src))
    assert np.allclose(est, T, atol=1e-9)
    assert fre(est, src, tf.apply(T, src)) < 1e-9


def test_paired_point_never_reflects(rng):
    src = rng.uniform(-50, 50, (4, 3))
    mirrored = src * np.array([-1, 1, 1])
    est = paired_point(src, mirrored)
    assert np.linalg.det(est[:3, :3]) == pytest.approx(1.0)


def test_identify_finds_each_array_in_a_mixed_cloud(rng):
    arrays = [MarkerArray("probe", simulate.PROBE_ARRAY), MarkerArray("robot", simulate.ROBOT_ARRAY)]
    poses = [tf.random(rng, 60, 300) for _ in arrays]
    cloud = np.vstack([simulate.observe(a.geometry, p, rng, 0.1) for a, p in zip(arrays, poses)])
    for a, p in zip(arrays, poses):
        det = identify(cloud, a)
        assert det is not None
        assert tf.rotation_error_deg(det.pose[:3, :3], p[:3, :3]) < 0.5
        assert np.linalg.norm(det.pose[:3, 3] - p[:3, 3]) < 0.5


def test_identify_rejects_wrong_geometry(rng):
    pts = simulate.observe(simulate.PROBE_ARRAY, tf.random(rng), rng, 0.05)
    assert identify(pts, MarkerArray("robot", simulate.ROBOT_ARRAY), max_fre_mm=1.0) is None


def test_pivot_calibration_recovers_tip(rng):
    tip = np.array([1.0, -2.0, -170.0])
    pivot = np.array([0.0, 0.0, -1000.0])
    res = pivot_calibration(simulate.pivot_poses(tip, pivot, rng, noise_mm=0.05))
    assert np.linalg.norm(res.tip_in_tool - tip) < 0.5
    assert np.linalg.norm(res.pivot_in_world - pivot) < 0.5
    assert res.rms_mm < 0.3


def test_park_martin_noise_free_is_exact(rng):
    X = tf.random(rng, 60, 100)
    F, M = simulate.hand_eye_data(X, rng, n=10, noise_mm=0.0)
    est = park_martin(*motion_pairs(F, M))
    assert np.allclose(est, X, atol=1e-6)


def test_tsai_lenz_noise_free_is_exact(rng):
    X = tf.random(rng, 60, 100)
    F, M = simulate.hand_eye_data(X, rng, n=10, noise_mm=0.0)
    assert np.allclose(tsai_lenz(*motion_pairs(F, M)), X, atol=1e-6)


def test_two_closed_forms_agree_under_noise(rng):
    X = tf.random(rng, 60, 100)
    F, M = simulate.hand_eye_data(X, rng, n=12, noise_mm=0.1)
    A, B = motion_pairs(F, M)
    pm, tl = park_martin(A, B), tsai_lenz(A, B)
    assert tf.rotation_error_deg(pm[:3, :3], tl[:3, :3]) < 0.1
    assert np.linalg.norm(pm[:3, 3] - tl[:3, 3]) < 1.0
    assert tf.rotation_error_deg(pm[:3, :3], X[:3, :3]) < 0.2


@pytest.mark.skipif(not opencv_available(), reason="OpenCV build lacks calibrateHandEye")
def test_park_martin_agrees_with_opencv(rng):
    X = tf.random(rng, 60, 100)
    F, M = simulate.hand_eye_data(X, rng, n=12, noise_mm=0.1)
    ours = park_martin(*motion_pairs(F, M))
    cv = opencv_hand_eye(F, M, "PARK")
    assert tf.rotation_error_deg(ours[:3, :3], cv[:3, :3]) < 0.05
    assert np.linalg.norm(ours[:3, 3] - cv[:3, 3]) < 0.5


def test_predicted_tre_grows_away_from_fiducials():
    fid = np.array([[0, 0, 0], [80, 0, 0], [0, 80, 0], [80, 80, 0]], float)
    near = predicted_tre(fid, [[40, 40, 0]], 0.2)[0]
    far = predicted_tre(fid, [[40, 40, -200]], 0.2)[0]
    assert far > near > 0
    # At the centroid TRE ~ FLE / sqrt(N).
    assert near == pytest.approx(0.2 / 2, rel=1e-6)


from trackcal import _native

native = pytest.mark.skipif(not _native.available(), reason="C++ library not built (see README)")


@native
def test_native_paired_point_matches_numpy(rng):
    src = rng.uniform(-50, 50, (6, 3))
    dst = tf.apply(tf.random(rng), src) + rng.normal(0, 0.2, (6, 3))
    assert np.allclose(paired_point(src, dst, "native"), paired_point(src, dst), atol=1e-9)


@native
def test_native_pivot_matches_numpy(rng):
    poses = simulate.pivot_poses(np.array([1.0, -2, -170]), np.array([0, 0, -1000.0]), rng)
    a, b = pivot_calibration(poses), pivot_calibration(poses, "native")
    assert np.allclose(a.tip_in_tool, b.tip_in_tool, atol=1e-7)
    assert np.allclose(a.pivot_in_world, b.pivot_in_world, atol=1e-7)
    assert a.rms_mm == pytest.approx(b.rms_mm, abs=1e-9)


@native
def test_native_identify_matches_numpy(rng):
    arrays = [MarkerArray("probe", simulate.PROBE_ARRAY), MarkerArray("robot", simulate.ROBOT_ARRAY),
              MarkerArray("patient", simulate.PATIENT_REF)]
    cloud = np.vstack([simulate.observe(a.geometry, tf.random(rng, 60, 300), rng, 0.1) for a in arrays])
    for a in arrays:
        d_py, d_cc = identify(cloud, a), identify(cloud, a, backend="native")
        assert d_py.indices == d_cc.indices
        assert np.allclose(d_py.pose, d_cc.pose, atol=1e-9)
