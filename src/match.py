"""Step 3 — nearest-neighbour matching with Lowe's ratio test."""
import numpy as np


def match_ratio(desc_a: np.ndarray, desc_b: np.ndarray, ratio: float | None = 0.75) -> np.ndarray:
    """(K, 2) integer index pairs (i into desc_a, j into desc_b).

    For each descriptor in A, find the nearest and second-nearest in B by Euclidean distance and keep
    the match when d1 < ratio * d2. ratio=None turns the test off (every nearest neighbour is kept: E2).
    """
    raise NotImplementedError
