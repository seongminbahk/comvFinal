"""Chaining, warping and blending."""
import numpy as np

from src.blend import alpha_map, blend_pair
from src.chain import canvas_bounds, chain_homographies
from src.homography import apply_homography
from src.warp import count_holes, footprint, sample, warp_forward, warp_inverse
from tests.conftest import call


def shift(dx, dy=0.0):
    return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], float)


def test_chain_homographies():
    pair = [shift(-100), shift(-100), shift(-100)]          # frame i -> i+1 moves content left
    H = call(chain_homographies, pair, 1)
    assert np.allclose(H[1], np.eye(3))
    assert np.allclose(H[0], shift(-100))
    assert np.allclose(H[2], shift(100))
    assert np.allclose(H[3], shift(200))


def test_canvas_bounds_covers_all_frames():
    H = [shift(-100), np.eye(3), shift(100)]
    T, (h, w) = call(canvas_bounds, H, [(50, 200)] * 3)
    corners = np.array([[0, 0], [199, 0], [0, 49], [199, 49]], float)
    for Hi in H:
        c = apply_homography(T @ Hi, corners)
        assert (c >= -1e-6).all() and (c[:, 0] <= w - 1 + 1e-6).all() and (c[:, 1] <= h - 1 + 1e-6).all()


def test_warp_inverse_identity(rng):
    img = rng.uniform(size=(30, 40, 3))
    for method in ("bilinear", "nearest"):
        out, mask = call(warp_inverse, img, np.eye(3), (30, 40), method)
        assert mask.all()
        assert np.allclose(out, img)


def test_warp_inverse_integer_shift(rng):
    img = rng.uniform(size=(30, 40))
    out, mask = call(warp_inverse, img, shift(5, 3), (40, 50), "bilinear")
    assert np.allclose(out[3:33, 5:45], img)
    assert not mask[:3].any() and not mask[:, :5].any()


def test_forward_warp_has_holes_when_enlarging(rng):
    img = rng.uniform(size=(20, 20))
    S = np.diag([2.0, 2.0, 1.0])
    _, mask = call(warp_forward, img, S, (40, 40), "nearest")
    footprint = np.zeros((40, 40), bool)
    footprint[:39, :39] = True
    assert count_holes(mask, footprint) > 0


def test_inverse_warp_fills_inner_footprint(rng):
    img = rng.uniform(size=(20, 30, 3))
    H = np.array([[2.1, 0.2, 7.0], [0.1, 1.8, 4.0], [0.001, 0.0005, 1.0]])
    fp = footprint(H, img.shape, (80, 120), border=0)
    assert fp.sum() > 0 and fp.sum() < footprint(H, img.shape, (80, 120)).sum()
    for method in ("nearest", "bilinear"):
        _, mask = warp_inverse(img, H, (80, 120), method)
        assert count_holes(mask, fp) == 0
    _, mask = warp_forward(img, H, (80, 120), "nearest")
    assert count_holes(mask, fp) > 0


def test_sample_bilinear_midpoint():
    img = np.array([[0.0, 1.0], [2.0, 3.0]])
    vals, ok = sample(img, np.array([0.5, 2.0]), np.array([0.5, 0.0]), "bilinear")
    assert np.isclose(vals[0], 1.5) and ok.tolist() == [True, False]


def test_count_holes():
    footprint = np.ones((3, 3), bool)
    mask = footprint.copy()
    mask[1, 1] = False
    assert count_holes(mask, footprint) == 1


def test_alpha_map_hard_seam_and_ramp():
    m1 = np.zeros((10, 300), bool); m1[:, :200] = True
    m2 = np.zeros((10, 300), bool); m2[:, 100:] = True
    a0 = call(alpha_map, m1, m2, 0)
    assert set(np.unique(a0[m1 | m2])) <= {0.0, 1.0}
    assert (a0[:, :100] == 1).all() and (a0[:, 200:] == 0).all()
    a = alpha_map(m1, m2, 50)
    row = a[0, 100:200]
    assert np.all(np.diff(row) <= 1e-12) and row[0] == 1 and row[-1] == 0
    whole = alpha_map(m1, m2, None)
    assert 0 < whole[0, 150] < 1


def test_blend_pair_union_mask(rng):
    img = rng.uniform(size=(10, 300, 3))
    m1 = np.zeros((10, 300), bool); m1[:, :200] = True
    m2 = np.zeros((10, 300), bool); m2[:, 100:] = True
    out, m = call(blend_pair, img, m1, img, m2, 50)
    assert (m == (m1 | m2)).all()
    assert np.allclose(out[m], img[m])                       # identical inputs blend to themselves
