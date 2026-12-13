"""Step 7 — blending the overlap with an alpha map."""
import numpy as np


def alpha_map(mask1: np.ndarray, mask2: np.ndarray, band: float | None) -> np.ndarray:
    """alpha for I1 over the canvas: 1 where only I1, 0 where only I2; in the overlap, falls linearly
    from 1 to 0 across a band of `band` px centred at the middle of the overlap.
    band=0 is a hard seam, band=None uses the whole overlap (as in class)."""
    raise NotImplementedError


def blend_pair(img1: np.ndarray, mask1: np.ndarray, img2: np.ndarray, mask2: np.ndarray,
               band: float | None) -> tuple[np.ndarray, np.ndarray]:
    """alpha * I1 + (1 - alpha) * I2. Returns (blended, union mask)."""
    raise NotImplementedError
