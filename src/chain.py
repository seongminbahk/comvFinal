"""Step 5 — chaining pairwise homographies into one reference frame, and the canvas."""
import numpy as np


def chain_homographies(pair_H: list[np.ndarray], ref: int) -> list[np.ndarray]:
    """pair_H[i] maps frame i to frame i+1 (len = n_frames - 1).
    Returns H_to_ref[i] mapping frame i into frame `ref` (identity at ref):
    frames left of ref use products of pair_H, frames right of ref use products of their inverses.

        i < ref:  H_i = H_{ref-1} ... H_{i+1} H_i          (forward along the chain)
        i > ref:  H_i = H_{ref}^-1 ... H_{i-1}^-1          (backward along the chain)

    Each product adds the error of one more pairwise estimate, so frames far from the
    reference accumulate the most error (E7, E8)."""
    n = len(pair_H) + 1
    if not 0 <= ref < n:
        raise ValueError(f"reference {ref} outside 0..{n - 1}")
    H = [None] * n
    H[ref] = np.eye(3)
    for i in range(ref - 1, -1, -1):
        H[i] = H[i + 1] @ pair_H[i]
    for i in range(ref + 1, n):
        H[i] = H[i - 1] @ np.linalg.inv(pair_H[i - 1])
    return [h / h[2, 2] for h in H]


def frame_corners(shape: tuple[int, ...]) -> np.ndarray:
    """The four corner pixel centres of an image, (4, 2)."""
    h, w = shape[:2]
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)


def map_points(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    q = np.c_[pts, np.ones(len(pts))] @ H.T
    return q[:, :2] / q[:, 2:3]


def canvas_bounds(H_to_ref: list[np.ndarray], shapes: list[tuple[int, int]],
                  max_pixels: float = 60e6) -> tuple[np.ndarray, tuple[int, int]]:
    """Maps the four corners of every frame; returns (T, (height, width)) where T is the
    translation that moves the reference coordinates onto a canvas starting at (0, 0).
    Raises if the canvas would be absurdly large (a corner mapped near infinity)."""
    pts = np.concatenate([map_points(H, frame_corners(s)) for H, s in zip(H_to_ref, shapes)])
    lo, hi = np.floor(pts.min(0)), np.ceil(pts.max(0))
    w, h = int(hi[0] - lo[0]) + 1, int(hi[1] - lo[1]) + 1
    if not np.all(np.isfinite(pts)) or w * h > max_pixels:
        raise ValueError(f"canvas {w} x {h} is too large: a homography maps a frame near infinity")
    T = np.array([[1.0, 0.0, -lo[0]], [0.0, 1.0, -lo[1]], [0.0, 0.0, 1.0]])
    return T, (h, w)


def polygon_area(pts: np.ndarray) -> float:
    """Shoelace formula."""
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def area_stretch(H: np.ndarray, shape: tuple[int, int]) -> float:
    """Area of the warped frame divided by its original area (E8)."""
    c = frame_corners(shape)
    return polygon_area(map_points(H, c)) / polygon_area(c)
