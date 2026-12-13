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
