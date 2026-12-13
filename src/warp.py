"""Step 6 — warping a frame onto the canvas.

H maps image coordinates to canvas coordinates. Pixel centres sit at integer coordinates.
Outputs are full-canvas float32 arrays, computed only inside the frame's bounding box.
"""
import numpy as np

from .chain import frame_corners, map_points


def _bbox(H, img_shape, canvas_shape, margin=1):
    """Canvas rows/cols that can receive the frame."""
    c = map_points(H, frame_corners(img_shape))
    h, w = canvas_shape
    x0, y0 = np.clip(np.floor(c.min(0)) - margin, 0, [w - 1, h - 1]).astype(int)
    x1, y1 = np.clip(np.ceil(c.max(0)) + margin, 0, [w - 1, h - 1]).astype(int)
    return x0, x1, y0, y1


def _empty(img, canvas_shape):
    shape = canvas_shape + img.shape[2:]
    return np.zeros(shape, np.float32), np.zeros(canvas_shape, bool)


def _inverse_coords(H, img_shape, canvas_shape):
    """(x0, x1, y0, y1, sx, sy): source coordinates of every canvas pixel in the bounding box."""
    x0, x1, y0, y1 = _bbox(H, img_shape, canvas_shape)
    xs, ys = np.meshgrid(np.arange(x0, x1 + 1, dtype=np.float64), np.arange(y0, y1 + 1, dtype=np.float64))
    Hi = np.linalg.inv(H)
    d = Hi[2, 0] * xs + Hi[2, 1] * ys + Hi[2, 2]
    sx = (Hi[0, 0] * xs + Hi[0, 1] * ys + Hi[0, 2]) / d
    sy = (Hi[1, 0] * xs + Hi[1, 1] * ys + Hi[1, 2]) / d
    return x0, x1, y0, y1, sx, sy


def footprint(H: np.ndarray, img_shape: tuple[int, ...], canvas_shape: tuple[int, int],
              border: float = 0.5) -> np.ndarray:
    """Canvas pixels whose pre-image lies inside the frame: the region a hole-free warp must fill
    (E5). border=0.5 includes the half-pixel rim that nearest sampling covers; border=0 keeps only
    pre-images between pixel centres, where bilinear sampling is defined too."""
    h, w = img_shape[:2]
    x0, x1, y0, y1, sx, sy = _inverse_coords(H, img_shape, canvas_shape)
    out = np.zeros(canvas_shape, bool)
    out[y0:y1 + 1, x0:x1 + 1] = ((sx >= -border) & (sx <= w - 1 + border) & (sy >= -border)
                                 & (sy <= h - 1 + border))
    if border > 0:                                       # half-open rim: x = w - 0.5 rounds outside
        out[y0:y1 + 1, x0:x1 + 1] &= (sx < w - 1 + border) & (sy < h - 1 + border)
    return out


def sample(img: np.ndarray, sx: np.ndarray, sy: np.ndarray, method: str = "bilinear"
           ) -> tuple[np.ndarray, np.ndarray]:
    """Values of img at (sx, sy) and a mask of the positions where the method is defined."""
    h, w = img.shape[:2]
    if method == "nearest":
        rx, ry = np.round(sx).astype(int), np.round(sy).astype(int)
        valid = (rx >= 0) & (rx < w) & (ry >= 0) & (ry < h)
        return img[np.clip(ry, 0, h - 1), np.clip(rx, 0, w - 1)], valid
    if method == "bilinear":
        valid = (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)
        ix = np.clip(np.floor(sx).astype(int), 0, w - 2)
        iy = np.clip(np.floor(sy).astype(int), 0, h - 2)
        fx, fy = sx - ix, sy - iy
        if img.ndim == 3:
            fx, fy = fx[..., None], fy[..., None]
        vals = ((1 - fx) * (1 - fy) * img[iy, ix] + fx * (1 - fy) * img[iy, ix + 1]
                + (1 - fx) * fy * img[iy + 1, ix] + fx * fy * img[iy + 1, ix + 1])
        return vals, valid
    raise ValueError(method)


def warp_inverse(img: np.ndarray, H: np.ndarray, canvas_shape: tuple[int, int],
                 method: str = "bilinear") -> tuple[np.ndarray, np.ndarray]:
    """For every canvas pixel p, sample img at H^-1 p (method: 'bilinear' or 'nearest').
    H maps img coordinates to canvas coordinates. Returns (warped (h, w[, c]), valid mask (h, w)).

    Every canvas pixel asks the source for a value, so no pixel is left unvisited: no holes."""
    out, mask = _empty(img, canvas_shape)
    x0, x1, y0, y1, sx, sy = _inverse_coords(H, img.shape, canvas_shape)
    vals, valid = sample(img, sx, sy, method)
    region = out[y0:y1 + 1, x0:x1 + 1]
    region[valid] = vals[valid]
    mask[y0:y1 + 1, x0:x1 + 1] = valid
    return out, mask


def warp_forward(img: np.ndarray, H: np.ndarray, canvas_shape: tuple[int, int],
                 method: str = "nearest") -> tuple[np.ndarray, np.ndarray]:
    """For every img pixel q, write it at H q ('nearest': round; 'bilinear': splat with weights).
    Returns (warped, mask of written pixels).

    Pixels are pushed from the source, so where the warp enlarges the image some canvas pixels
    receive nothing (holes), and where it shrinks several source pixels land on one."""
    h, w = img.shape[:2]
    ch, cw = canvas_shape
    ys, xs = np.mgrid[0:h, 0:w]
    p = map_points(H, np.c_[xs.ravel(), ys.ravel()].astype(np.float64))
    vals = img.reshape(h * w, -1).astype(np.float64)
    nc = vals.shape[1]
    acc = np.zeros((ch * cw, nc))
    wsum = np.zeros(ch * cw)
    if method == "nearest":
        rx, ry = np.round(p[:, 0]).astype(int), np.round(p[:, 1]).astype(int)
        ok = (rx >= 0) & (rx < cw) & (ry >= 0) & (ry < ch)
        idx = ry[ok] * cw + rx[ok]
        acc[idx] = vals[ok]                                  # later pixels overwrite earlier ones
        wsum[idx] = 1.0
    elif method == "bilinear":
        fx0, fy0 = np.floor(p[:, 0]).astype(int), np.floor(p[:, 1]).astype(int)
        fx, fy = p[:, 0] - fx0, p[:, 1] - fy0
        for dx, dy, wt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                           (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            cx, cy = fx0 + dx, fy0 + dy
            ok = (cx >= 0) & (cx < cw) & (cy >= 0) & (cy < ch) & (wt > 0)
            idx = cy[ok] * cw + cx[ok]
            for c in range(nc):
                acc[:, c] += np.bincount(idx, vals[ok, c] * wt[ok], minlength=ch * cw)
            wsum += np.bincount(idx, wt[ok], minlength=ch * cw)
        acc[wsum > 0] /= wsum[wsum > 0, None]
    else:
        raise ValueError(method)
    out = acc.reshape((ch, cw) + img.shape[2:]).astype(np.float32)
    return out, (wsum > 0).reshape(ch, cw)


def count_holes(mask: np.ndarray, footprint: np.ndarray) -> int:
    """Pixels inside the frame's footprint (the warped quadrilateral) that received no value (E5)."""
    return int(np.count_nonzero(footprint & ~mask))
