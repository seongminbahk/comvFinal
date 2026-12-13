"""Detection, description and matching. The scoring follows tools/test_pairs.py."""
import numpy as np

from src.describe import BASELINE, DescriptorOptions, sift_describe
from src.detect import gaussian_blur, harris, sift_detect
from src.match import match_ratio
from tests.conftest import call
from tools.test_pairs import correct_matches, downscaled_copy, rotated_copy


def test_gaussian_blur_keeps_mean_and_constant():
    img = np.full((40, 50), 0.3)
    out = call(gaussian_blur, img, 2.0)
    assert out.shape == img.shape
    assert np.allclose(out, 0.3)


def test_harris_finds_square_corners():
    img = np.zeros((100, 100))
    img[30:70, 30:70] = 1.0
    kps = call(harris, img)
    corners = np.array([[30, 30], [69, 30], [30, 69], [69, 69]], float)
    d = np.linalg.norm(kps.xy[:, None] - corners[None], axis=2).min(0)
    assert (d < 3).all(), d


def test_sift_detect_points_inside_image(textured):
    kps = call(sift_detect, textured)
    assert len(kps) > 50
    h, w = textured.shape
    assert ((kps.xy >= 0) & (kps.xy <= [w - 1, h - 1])).all()
    assert (kps.sigma > 0).all()


def test_descriptor_shape_and_unit_length(textured):
    kps = call(sift_detect, textured)
    xy, desc = call(sift_describe, textured, kps, BASELINE)
    assert desc.shape == (len(xy), 128)
    assert np.allclose(np.linalg.norm(desc, axis=1), 1.0, atol=1e-5)


def test_match_ratio_self(rng):
    d = rng.normal(size=(30, 128))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    m = call(match_ratio, d, d, 0.75)
    assert np.array_equal(m[:, 0], m[:, 1])
    assert len(match_ratio(d, d, None)) == 30


def _score(img, copy, T, opts, **det):
    xa, da = call(sift_describe, img, call(sift_detect, img, **det), opts)
    xb, db = sift_describe(copy, sift_detect(copy, **det), opts)
    return correct_matches(xa, xb, match_ratio(da, db, 0.75), T)


def test_sift_matches_downscaled_copy(textured):
    """Integration: the lecture version matches a 2x copy (octave-aligned, so its fixed window fits).
    Random rectangles repeat the same corners, so precision is modest for the baseline."""
    small, T = downscaled_copy((textured * 255).astype(np.uint8), 2.0)
    ok = _score(textured, small.astype(np.float64) / 255.0, T, BASELINE)
    assert ok.sum() >= 50 and ok.mean() > 0.3, (ok.sum(), ok.mean())


def test_improvements_help_on_rotation(textured):
    """With every E1b improvement on, a 30-degree copy matches better than with the baseline."""
    rot, T = rotated_copy((textured * 255).astype(np.uint8), 30)
    rot = rot.astype(np.float64) / 255.0
    all_on = DescriptorOptions(True, True, True, True, True, 0.2)
    base = _score(textured, rot, T, BASELINE)
    best = _score(textured, rot, T, all_on, refine=True, edge_ratio=10)
    assert best.mean() > base.mean(), (base.mean(), best.mean())
