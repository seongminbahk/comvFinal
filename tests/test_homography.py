import numpy as np

from src.homography import (apply_homography, dlt, iterations_needed, normalize_points, ransac,
                            reprojection_error)
from tests.conftest import call


def test_apply_homography_identity():
    pts = np.array([[0.0, 0.0], [10.0, 5.0]])
    assert np.allclose(apply_homography(np.eye(3), pts), pts)


def test_reprojection_error_exact_and_shifted(H_true):
    src = np.array([[100, 100], [500, 120], [300, 400], [50, 450], [600, 300]], float)
    dst = apply_homography(H_true, src)
    cp = np.c_[src, dst]
    assert reprojection_error(H_true, cp) < 1e-9
    cp_shift = cp.copy()
    cp_shift[:, 2] += 3.0
    assert np.isclose(reprojection_error(H_true, cp_shift), 3.0)


def test_iterations_needed():
    # w = 0.5, p = 0.99, s = 4 -> log(0.01) / log(1 - 1/16) = 71.4
    assert np.isclose(iterations_needed(0.5), 71.36, atol=0.01)
    assert iterations_needed(1.0) == 1.0


def test_normalize_points(rng):
    pts = rng.uniform(0, 1280, (50, 2))
    n, T = call(normalize_points, pts)
    assert np.allclose(n.mean(0), 0, atol=1e-9)
    assert np.isclose(np.linalg.norm(n, axis=1).mean(), np.sqrt(2))
    assert np.allclose(apply_homography(T, pts), n)


def test_dlt_recovers_H(rng, H_true):
    src = rng.uniform(0, 1280, (20, 2))
    dst = apply_homography(H_true, src)
    for normalize in (True, False):
        H = call(dlt, src, dst, normalize=normalize)
        assert np.allclose(H / H[2, 2], H_true, atol=1e-6)


def test_ransac_rejects_outliers(rng, H_true):
    src = rng.uniform(0, 1280, (200, 2))
    dst = apply_homography(H_true, src) + rng.normal(0, 0.5, (200, 2))
    bad = rng.choice(200, 60, replace=False)
    dst[bad] = rng.uniform(0, 1280, (60, 2))
    r = call(ransac, src, dst, n_iter=500, tau=3.0, seed=0)
    good = np.ones(200, bool)
    good[bad] = False
    assert r.inliers[good].mean() > 0.95
    assert r.inliers[bad].mean() < 0.05
    test_pts = rng.uniform(0, 1280, (10, 2))
    assert np.abs(apply_homography(r.H, test_pts) - apply_homography(H_true, test_pts)).max() < 2.0


def test_ransac_is_reproducible(rng, H_true):
    src = rng.uniform(0, 1280, (100, 2))
    dst = apply_homography(H_true, src)
    dst[:30] = rng.uniform(0, 1280, (30, 2))
    a = call(ransac, src, dst, seed=3)
    b = ransac(src, dst, seed=3)
    assert np.array_equal(a.inliers, b.inliers)
