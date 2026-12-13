import numpy as np

from src.experiments import checkpoint_homographies, correct_by_homography
from src.homography import apply_homography


def test_correct_by_homography(H_true):
    xa = np.array([[100.0, 100.0], [300.0, 200.0], [500.0, 400.0]])
    xb = apply_homography(H_true, xa)
    xb[2] += 10.0                                            # one wrong partner
    ok = correct_by_homography(xa, xb, np.array([[0, 0], [1, 1], [2, 2]]), H_true, tol=3.0)
    assert ok.tolist() == [True, True, False]
    assert correct_by_homography(xa, xb, np.zeros((0, 2), int), H_true).shape == (0,)


def test_checkpoint_homographies_cover_every_pair():
    gt = checkpoint_homographies()
    assert set(gt) == {f"{i}-{i + 1}" for i in range(13)}
    assert all(np.isclose(H[2, 2], 1.0) for H in gt.values())


def test_in_front_detects_corners_past_90_degrees():
    from src.experiments import in_front
    K = np.array([[1000.0, 0, 640], [0, 1000.0, 360], [0, 0, 1]])

    def rot_y(deg):
        t = np.radians(deg)
        return np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
    shape = (720, 1280)                          # half field of view ~ 32.6 degrees
    assert in_front(K @ rot_y(40) @ np.linalg.inv(K), shape)
    assert not in_front(K @ rot_y(65) @ np.linalg.inv(K), shape)


def test_best_shift_and_coverage(rng):
    from src.experiments import best_shift, coverage
    from src.detect import gaussian_blur
    a = gaussian_blur(rng.uniform(size=(80, 120)), 3.0)     # smooth, like a real image region
    b = np.roll(a, (7, -11), axis=(0, 1))          # b[y + 7, x - 11] = a[y, x]
    valid = np.zeros_like(a, bool); valid[20:60, 30:90] = True
    dx, dy, at_border = best_shift(a, b, valid, rng=16, coarse=4)
    assert (dx, dy, at_border) == (-11, 7, False)
    assert coverage(np.array([[1.0, 1.0], [2.0, 2.0]]), (40, 80)) == 1 / 32
