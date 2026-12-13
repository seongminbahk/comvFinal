"""Step 4 — homography: DLT (Ah = 0) inside RANSAC.

Convention: H maps points of the first image to the second, x2 ~ H x1.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class RansacResult:
    H: np.ndarray            # 3x3, H[2, 2] = 1
    inliers: np.ndarray      # (K,) bool
    n_iter: int              # iterations run
    best_sample: np.ndarray  # (4,) indices of the best 4-point sample


def apply_homography(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """(N, 2) -> (N, 2)."""
    pts = np.asarray(pts, dtype=np.float64)
    q = np.c_[pts, np.ones(len(pts))] @ np.asarray(H, dtype=np.float64).T
    return q[:, :2] / q[:, 2:3]


def reprojection_error(H: np.ndarray, checkpoints: np.ndarray) -> float:
    """Mean distance in pixels between H applied to (x, y) and the marked (x', y').
    checkpoints: (N, 4) rows [x, y, x', y'] as saved in checkpoints.json."""
    cp = np.asarray(checkpoints, dtype=np.float64).reshape(-1, 4)
    return float(np.linalg.norm(apply_homography(H, cp[:, :2]) - cp[:, 2:], axis=1).mean())


def normalize_points(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hartley normalisation: centroid to the origin, mean distance sqrt(2).
    Returns (normalised points (N, 2), the 3x3 similarity T that produced them)."""
    raise NotImplementedError


def dlt(src: np.ndarray, dst: np.ndarray, normalize: bool = True) -> np.ndarray:
    """Least-squares H from N >= 4 correspondences: SVD of the 2N x 9 matrix A, h = last right
    singular vector. With normalize, H = T_dst^-1 H_n T_src."""
    raise NotImplementedError


def ransac(src: np.ndarray, dst: np.ndarray, n_iter: int = 500, tau: float = 3.0,
           refit: bool = True, normalize: bool = True, seed: int | None = 0,
           adaptive: bool = False, confidence: float = 0.99) -> RansacResult:
    """RANSAC over 4-point samples; inliers have forward transfer error < tau px.
    refit=False returns the best 4-point model (E3), refit=True refits on all its inliers.
    adaptive stops early once N = log(1-p) / log(1-w^4) is reached (iterations needed, E2)."""
    raise NotImplementedError


def iterations_needed(inlier_ratio: float, confidence: float = 0.99, sample_size: int = 4) -> float:
    """N = log(1 - p) / log(1 - w^s)."""
    w = float(np.clip(inlier_ratio, 1e-9, 1.0))
    if w >= 1.0:
        return 1.0
    return float(np.log(1.0 - confidence) / np.log(1.0 - w ** sample_size))
