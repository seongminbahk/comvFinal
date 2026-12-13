"""Step 7 — blending the overlap with an alpha map.

The panorama grows sideways, so the overlap of two frames is crossed along x (or along y if the
frames sit above each other). In each row of the overlap, alpha falls linearly from 1 to 0 across a
band of `band` px centred at the middle of that row's overlap; I1 keeps alpha = 1 on its own side.
"""
import numpy as np


def _side_axis(mask1, mask2):
    """Axis along which the frames are side by side, and whether I1 is on the low side."""
    only1, only2 = mask1 & ~mask2, mask2 & ~mask1
    if not only1.any() or not only2.any():
        return 1, True
    c1 = np.array(np.nonzero(only1)).mean(1)                 # (row, col)
    c2 = np.array(np.nonzero(only2)).mean(1)
    axis = 1 if abs(c1[1] - c2[1]) >= abs(c1[0] - c2[0]) else 0
    return axis, c1[axis] < c2[axis]


def alpha_map(mask1: np.ndarray, mask2: np.ndarray, band: float | None) -> np.ndarray:
    """alpha for I1 over the canvas: 1 where only I1, 0 where only I2; in the overlap, falls linearly
    from 1 to 0 across a band of `band` px centred at the middle of the overlap.
    band=0 is a hard seam, band=None uses the whole overlap (as in class)."""
    alpha = mask1.astype(np.float64)
    overlap = mask1 & mask2
    if not overlap.any():
        return alpha
    axis, one_low = _side_axis(mask1, mask2)
    ov = overlap if axis == 1 else overlap.T                  # rows cross the overlap along columns
    a = alpha if axis == 1 else alpha.T                        # view: writes go to alpha
    cols = np.arange(ov.shape[1], dtype=np.float64)
    rows = np.nonzero(ov.any(1))[0]
    for r in rows:
        xs = np.nonzero(ov[r])[0]
        lo, hi = xs[0], xs[-1]
        if band is None:
            t = (cols[xs] - lo) / max(hi - lo, 1)              # 0 at the I1 side ... 1 at the I2 side
            val = 1.0 - t
        else:
            centre = 0.5 * (lo + hi)
            if band <= 0:
                val = (cols[xs] < centre).astype(np.float64)
                val[cols[xs] == centre] = 1.0 if one_low else 0.0
            else:
                val = np.clip(0.5 - (cols[xs] - centre) / band, 0.0, 1.0)
        a[r, xs] = val if one_low else 1.0 - val
    return alpha


def blend_pair(img1: np.ndarray, mask1: np.ndarray, img2: np.ndarray, mask2: np.ndarray,
               band: float | None) -> tuple[np.ndarray, np.ndarray]:
    """alpha * I1 + (1 - alpha) * I2. Returns (blended, union mask)."""
    a = alpha_map(mask1, mask2, band)
    if img1.ndim == 3:
        a = a[..., None]
    out = (a * img1 + (1.0 - a) * img2).astype(np.float32)
    union = mask1 | mask2
    out[~union] = 0
    return out, union
