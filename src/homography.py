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
    pts = np.asarray(pts, dtype=np.float64)
    c = pts.mean(0)
    d = np.linalg.norm(pts - c, axis=1).mean()
    s = np.sqrt(2.0) / d if d > 0 else 1.0
    T = np.array([[s, 0.0, -s * c[0]], [0.0, s, -s * c[1]], [0.0, 0.0, 1.0]])
    return (pts - c) * s, T


def build_A(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """2N x 9 matrix of x' ~ H x: for each pair, the two rows of x' (h3 . x) - (h1 . x) = 0 and
    y' (h3 . x) - (h2 . x) = 0 written for h = (h11 ... h33)."""
    x, y = src[:, 0], src[:, 1]
    u, v = dst[:, 0], dst[:, 1]
    z, o = np.zeros_like(x), np.ones_like(x)
    r1 = np.stack([-x, -y, -o, z, z, z, u * x, u * y, u], 1)
    r2 = np.stack([z, z, z, -x, -y, -o, v * x, v * y, v], 1)
    return np.concatenate([r1, r2])


def dlt(src: np.ndarray, dst: np.ndarray, normalize: bool = True) -> np.ndarray:
    """Least-squares H from N >= 4 correspondences: SVD of the 2N x 9 matrix A, h = last right
    singular vector. With normalize, H = T_dst^-1 H_n T_src.

    Without normalisation the columns of A differ in size by ~1e5 (x x' ~ 1e5 against 1), so the
    smallest singular vector is dominated by the large entries and the fit is poorly conditioned."""
    src = np.asarray(src, dtype=np.float64); dst = np.asarray(dst, dtype=np.float64)
    if normalize:
        ns, Ts = normalize_points(src)
        nd, Td = normalize_points(dst)
        H = np.linalg.inv(Td) @ dlt(ns, nd, normalize=False) @ Ts
    else:
        _, _, Vt = np.linalg.svd(build_A(src, dst))
        H = Vt[-1].reshape(3, 3)
    return H / H[2, 2] if abs(H[2, 2]) > 1e-15 else H


def transfer_error(H: np.ndarray, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """|H src - dst| per point (inf where the point maps to infinity)."""
    q = np.c_[src, np.ones(len(src))] @ H.T
    with np.errstate(divide="ignore", invalid="ignore"):
        e = np.linalg.norm(q[:, :2] / q[:, 2:3] - dst, axis=1)
    return np.where(np.isfinite(e), e, np.inf)


def ransac(src: np.ndarray, dst: np.ndarray, n_iter: int = 500, tau: float = 3.0,
           refit: bool = True, normalize: bool = True, seed: int | None = 0,
           adaptive: bool = False, confidence: float = 0.99) -> RansacResult:
    """RANSAC over 4-point samples; inliers have forward transfer error < tau px.
    refit=False returns the best 4-point model (E3), refit=True refits on all its inliers.
    adaptive stops early once N = log(1-p) / log(1-w^4) is reached (iterations needed, E2).

    The best sample is the one with most inliers; ties go to the smaller summed inlier error.
    The returned inliers are those of the returned H."""
    src = np.asarray(src, dtype=np.float64); dst = np.asarray(dst, dtype=np.float64)
    n = len(src)
    if n < 4:
        return RansacResult(np.eye(3), np.zeros(n, bool), 0, np.zeros(0, int))
    rng = np.random.default_rng(seed)
    best = (-1, np.inf, None, None)                      # (count, error, H, sample)
    needed, it = n_iter, 0
    while it < min(n_iter, needed):
        it += 1
        sample = rng.choice(n, 4, replace=False)
        H = dlt(src[sample], dst[sample], normalize)
        if not np.all(np.isfinite(H)) or abs(np.linalg.det(H)) < 1e-10:
            continue                                     # degenerate (e.g. three collinear points)
        e = transfer_error(H, src, dst)
        inl = e < tau
        count, err = int(inl.sum()), float(e[inl].sum())
        if count > best[0] or (count == best[0] and err < best[1]):
            best = (count, err, H, sample)
            if adaptive:
                needed = iterations_needed(count / n, confidence)
    _, _, H, sample = best
    if H is None:
        return RansacResult(np.eye(3), np.zeros(n, bool), it, np.zeros(0, int))
    inl = transfer_error(H, src, dst) < tau
    if refit and inl.sum() >= 4:
        H = dlt(src[inl], dst[inl], normalize)
        inl = transfer_error(H, src, dst) < tau
    return RansacResult(H, inl, it, sample)


def iterations_needed(inlier_ratio: float, confidence: float = 0.99, sample_size: int = 4) -> float:
    """N = log(1 - p) / log(1 - w^s)."""
    w = float(np.clip(inlier_ratio, 1e-9, 1.0))
    if w >= 1.0:
        return 1.0
    return float(np.log(1.0 - confidence) / np.log(1.0 - w ** sample_size))
