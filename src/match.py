"""Step 3 — nearest-neighbour matching with Lowe's ratio test."""
import numpy as np


def pairwise_sq_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """||a_i - b_j||^2 = ||a_i||^2 + ||b_j||^2 - 2 a_i . b_j, for all pairs at once."""
    a = a.astype(np.float64); b = b.astype(np.float64)
    d = (a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2.0 * a @ b.T
    return np.maximum(d, 0.0)


def match_ratio(desc_a: np.ndarray, desc_b: np.ndarray, ratio: float | None = 0.75) -> np.ndarray:
    """(K, 2) integer index pairs (i into desc_a, j into desc_b).

    For each descriptor in A, find the nearest and second-nearest in B by Euclidean distance and keep
    the match when d1 < ratio * d2. ratio=None turns the test off (every nearest neighbour is kept: E2).
    """
    if len(desc_a) == 0 or len(desc_b) == 0:
        return np.zeros((0, 2), int)
    d2 = pairwise_sq_distances(desc_a, desc_b)
    i = np.arange(len(desc_a))
    if ratio is None or len(desc_b) < 2:
        return np.c_[i, d2.argmin(1)]
    two = np.argpartition(d2, 1, axis=1)[:, :2]
    first = np.where(d2[i, two[:, 0]] <= d2[i, two[:, 1]], two[:, 0], two[:, 1])
    second = np.where(first == two[:, 0], two[:, 1], two[:, 0])
    keep = np.sqrt(d2[i, first]) < ratio * np.sqrt(d2[i, second])
    return np.c_[i[keep], first[keep]]
