"""Step 6 — warping a frame onto the canvas."""
import numpy as np


def warp_inverse(img: np.ndarray, H: np.ndarray, canvas_shape: tuple[int, int],
                 method: str = "bilinear") -> tuple[np.ndarray, np.ndarray]:
    """For every canvas pixel p, sample img at H^-1 p (method: 'bilinear' or 'nearest').
    H maps img coordinates to canvas coordinates. Returns (warped (h, w[, c]), valid mask (h, w))."""
    raise NotImplementedError


def warp_forward(img: np.ndarray, H: np.ndarray, canvas_shape: tuple[int, int],
                 method: str = "nearest") -> tuple[np.ndarray, np.ndarray]:
    """For every img pixel q, write it at H q ('nearest': round; 'bilinear': splat with weights).
    Returns (warped, mask of written pixels)."""
    raise NotImplementedError


def count_holes(mask: np.ndarray, footprint: np.ndarray) -> int:
    """Pixels inside the frame's footprint (the warped quadrilateral) that received no value (E5)."""
    return int(np.count_nonzero(footprint & ~mask))
