"""Step 1 — key-point detection: Harris (fixed scale) and the SIFT detector (DoG extrema).

Coordinate convention (shared with tools/test_pairs.py): pixel centres sit at integer
coordinates, (x, y) = (column, row). A point found at (x_o, y_o) in octave o, where each octave
keeps every second pixel of the previous one, lies at (2**o * x_o, 2**o * y_o) in the input image.
If you double the image first (Lowe 2004), account for that offset as well.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Keypoints:
    """N key-points. xy is in input-image pixels; sigma is the scale in input-image pixels."""
    xy: np.ndarray                                    # (N, 2) float, (x, y)
    sigma: np.ndarray                                 # (N,) float
    octave: np.ndarray = field(default=None)          # (N,) int, -1 for Harris
    layer: np.ndarray = field(default=None)           # (N,) int / float (sub-layer after refinement)
    response: np.ndarray = field(default=None)        # (N,) float

    def __len__(self):
        return len(self.xy)


# ── shared filters (written by hand: library calls that replace a step are not allowed) ──

def gaussian_kernel1d(sigma: float) -> np.ndarray:
    """Normalised 1-D Gaussian, radius ceil(3 sigma)."""
    raise NotImplementedError


def convolve_separable(img: np.ndarray, k_row: np.ndarray, k_col: np.ndarray) -> np.ndarray:
    """2-D convolution with a separable kernel, reflect padding."""
    raise NotImplementedError


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    raise NotImplementedError


def image_gradients(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(Ix, Iy) by central differences."""
    raise NotImplementedError


# ── Harris ──

def harris(gray: np.ndarray, sigma=1.5, k=0.04, rel_threshold=0.01, nms_radius=5,
           max_points=2000) -> Keypoints:
    """Harris corners at one fixed scale.

    R = det(M) - k trace(M)^2, M = G_sigma * [[Ix^2, IxIy], [IxIy, Iy^2]];
    keep R > rel_threshold * max(R), non-maximum suppression in a (2r+1)^2 window,
    at most max_points by R. sigma of the returned key-points is fixed (used by the descriptor).
    """
    raise NotImplementedError


# ── SIFT detector ──

def build_gaussian_pyramid(gray: np.ndarray, n_octaves=4, n_scales=3, sigma0=1.6) -> list[list[np.ndarray]]:
    """n_octaves x (n_scales + 3) Gaussian images; sigma doubles across n_scales layers."""
    raise NotImplementedError


def build_dog_pyramid(gauss: list[list[np.ndarray]]) -> list[list[np.ndarray]]:
    """Differences of adjacent Gaussian layers: n_octaves x (n_scales + 2)."""
    raise NotImplementedError


def find_scale_space_extrema(dog: list[list[np.ndarray]], contrast_threshold=0.03,
                             n_scales=3) -> list[tuple[int, int, int, int]]:
    """(octave, layer, row, col) of 26-neighbour maxima/minima with |D| above the threshold."""
    raise NotImplementedError


def sift_detect(gray: np.ndarray, n_octaves=4, n_scales=3, sigma0=1.6, contrast_threshold=0.03,
                refine=False, edge_ratio=None) -> Keypoints:
    """DoG key-points. `refine` (sub-pixel Taylor fit) and `edge_ratio` (Hessian test)
    are E1b improvements: off by default so that the lecture version is the baseline."""
    raise NotImplementedError
