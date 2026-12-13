"""Step 2 — the SIFT descriptor.

Lecture version (baseline): dominant orientation from a 36-bin gradient histogram, a 16x16 window
turned to that orientation, 4x4 cells of 8-bin histograms (128-D), normalised to unit length.
The window is 16x16 samples, one per pixel of the Gaussian image the key-point was found in
(so its size follows the octave, 2**o input pixels per sample, but not the scale within it).

Each improvement for E1b is a flag in DescriptorOptions, all off in BASELINE, so that
"add one at a time" and "remove each from the final version" are just different option sets.
Cite the source of every improvement in the report (Lowe, IJCV 2004, section numbers below).
"""
from dataclasses import dataclass, replace

import numpy as np

from .detect import Keypoints, image_gradients

GRID = (np.arange(16) - 7.5)                   # sample offsets of the 16x16 window, in samples


@dataclass(frozen=True)
class DescriptorOptions:
    scale_window: bool = False         # window of 12 sigma (4 cells of 3 sigma) instead of 16 px (Lowe sec. 6.1)
    gaussian_weight: bool = False      # Gaussian weight: sigma 1.5 x scale for orientation (sec. 5),
                                       # half the window width for the descriptor (sec. 6.1)
    multi_orientation: bool = False    # extra key-point for every peak above 80% of the maximum (sec. 5)
    orientation_interp: bool = False   # parabola through the peak and its two neighbours (sec. 5)
    trilinear: bool = False            # trilinear interpolation into (cell x, cell y, angle) bins (sec. 6.1)
    clip: float | None = None          # clip at 0.2, then renormalise: non-linear illumination (sec. 6.1)


BASELINE = DescriptorOptions()
# Chosen by E1b (results/E1b/stats.json "final"): the improvements that raised the total of correct
# matches without lowering mean precision by more than 0.02. refine, edge_ratio and gaussian_weight
# were rejected by that rule; see the report for the trade-offs.
FINAL = DescriptorOptions(scale_window=True, multi_orientation=True, orientation_interp=True,
                          trilinear=True, clip=0.2)


def with_option(opts: DescriptorOptions, **changes) -> DescriptorOptions:
    return replace(opts, **changes)


def bilinear(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """img sampled at real-valued (x, y); callers keep the points inside the image."""
    h, w = img.shape
    x0 = np.clip(np.floor(x).astype(int), 0, w - 2)
    y0 = np.clip(np.floor(y).astype(int), 0, h - 2)
    fx, fy = x - x0, y - y0
    return ((1 - fx) * (1 - fy) * img[y0, x0] + fx * (1 - fy) * img[y0, x0 + 1]
            + (1 - fx) * fy * img[y0 + 1, x0] + fx * fy * img[y0 + 1, x0 + 1])


def _sample_step(sigma_oct: np.ndarray, opts: DescriptorOptions) -> np.ndarray:
    """Distance between window samples in octave pixels."""
    return 0.75 * sigma_oct if opts.scale_window else np.ones_like(sigma_oct)


def _orientations(ix, iy, xo, yo, step, sigma_oct, opts):
    """36-bin histograms over the (unrotated) 16x16 window -> list of (point index, angle)."""
    u, v = np.meshgrid(GRID, GRID)                           # (16, 16): u along x, v along y
    sx = xo[:, None] + step[:, None] * u.ravel()             # (N, 256)
    sy = yo[:, None] + step[:, None] * v.ravel()
    gx, gy = bilinear(ix, sx, sy), bilinear(iy, sx, sy)
    mag = np.hypot(gx, gy)
    if opts.gaussian_weight:
        sw = 1.5 * sigma_oct / step                          # 1.5 sigma, in samples
        mag = mag * np.exp(-(u.ravel() ** 2 + v.ravel() ** 2)[None] / (2 * sw[:, None] ** 2))
    ang = np.mod(np.arctan2(gy, gx), 2 * np.pi)
    b = np.minimum((ang / (2 * np.pi) * 36).astype(int), 35)
    n = len(xo)
    hist = np.bincount((np.arange(n)[:, None] * 36 + b).ravel(), mag.ravel(), minlength=n * 36).reshape(n, 36)

    out_idx, out_theta = [], []
    left, right = np.roll(hist, 1, axis=1), np.roll(hist, -1, axis=1)
    if opts.multi_orientation:
        peaks = (hist > left) & (hist > right) & (hist >= 0.8 * hist.max(1, keepdims=True))
    else:
        peaks = np.zeros_like(hist, bool)
        peaks[np.arange(n), hist.argmax(1)] = True
    pi, pb = np.nonzero(peaks)
    pos = pb + 0.5                                            # bin centre
    if opts.orientation_interp:
        l, c, r = left[pi, pb], hist[pi, pb], right[pi, pb]
        den = l - 2 * c + r
        pos = pos + np.where(np.abs(den) > 1e-12, 0.5 * (l - r) / np.where(den == 0, 1, den), 0.0)
    return pi, np.mod(pos * (2 * np.pi / 36), 2 * np.pi)


def _descriptors(ix, iy, xo, yo, step, theta, opts):
    """128-D descriptors of the 16x16 window turned by theta."""
    u, v = np.meshgrid(GRID, GRID)
    u, v = u.ravel()[None], v.ravel()[None]                  # (1, 256)
    c, s = np.cos(theta)[:, None], np.sin(theta)[:, None]
    sx = xo[:, None] + step[:, None] * (u * c - v * s)
    sy = yo[:, None] + step[:, None] * (u * s + v * c)
    gx, gy = bilinear(ix, sx, sy), bilinear(iy, sx, sy)
    mag = np.hypot(gx, gy)
    if opts.gaussian_weight:
        mag = mag * np.exp(-(u ** 2 + v ** 2) / (2 * 8.0 ** 2))
    ang = np.mod(np.arctan2(gy, gx) - theta[:, None], 2 * np.pi)
    n = len(xo)
    rows = np.broadcast_to(np.arange(n)[:, None], mag.shape)
    desc = np.zeros(n * 128)
    if not opts.trilinear:
        cx = np.broadcast_to(((u + 8) // 4).astype(int), mag.shape)
        cy = np.broadcast_to(((v + 8) // 4).astype(int), mag.shape)
        ob = np.minimum((ang / (np.pi / 4)).astype(int), 7)
        idx = rows * 128 + (cy * 4 + cx) * 8 + ob
        desc += np.bincount(idx.ravel(), mag.ravel(), minlength=n * 128)
    else:
        fx = np.broadcast_to((u + 6) / 4, mag.shape)           # cell centres at u = -6, -2, 2, 6
        fy = np.broadcast_to((v + 6) / 4, mag.shape)
        fo = ang / (np.pi / 4) - 0.5                           # angle-bin centres at 22.5 + 45 k
        x0, y0, o0 = np.floor(fx).astype(int), np.floor(fy).astype(int), np.floor(fo).astype(int)
        dx, dy, do = fx - x0, fy - y0, fo - o0
        for ax_, wx in ((0, 1 - dx), (1, dx)):
            for ay_, wy in ((0, 1 - dy), (1, dy)):
                for ao_, wo in ((0, 1 - do), (1, do)):
                    xc, yc, oc = x0 + ax_, y0 + ay_, np.mod(o0 + ao_, 8)
                    ok = (xc >= 0) & (xc < 4) & (yc >= 0) & (yc < 4)
                    idx = rows * 128 + (yc * 4 + xc) * 8 + oc
                    desc += np.bincount(idx[ok], (mag * wx * wy * wo)[ok], minlength=n * 128)
    desc = desc.reshape(n, 128)
    desc /= np.linalg.norm(desc, axis=1, keepdims=True) + 1e-12
    if opts.clip is not None:
        desc = np.minimum(desc, opts.clip)
        desc /= np.linalg.norm(desc, axis=1, keepdims=True) + 1e-12
    return desc


def dominant_orientations(gray: np.ndarray, kps: Keypoints, opts: DescriptorOptions = BASELINE
                          ) -> tuple[Keypoints, np.ndarray]:
    """36-bin histogram of gradient orientation around each key-point.
    Returns the key-points (repeated when multi_orientation keeps several peaks) and their angles in radians.
    Points whose window would leave the image are dropped."""
    groups = _groups(gray, kps, opts)
    idx_all, th_all = [], []
    for sel, ix, iy, xo, yo, step, so in groups:
        pi, th = _orientations(ix, iy, xo, yo, step, so, opts)
        idx_all.append(sel[pi]); th_all.append(th)
    idx = np.concatenate(idx_all) if idx_all else np.zeros(0, int)
    th = np.concatenate(th_all) if th_all else np.zeros(0)
    return kps.subset(idx), th


def _groups(gray, kps, opts):
    """Splits key-points by the Gaussian image they use; yields per-group arrays in octave pixels."""
    pyr = kps.pyramid
    if pyr is None:
        raise ValueError("Keypoints carry no pyramid: use sift_detect or harris")
    layer = np.clip(np.round(kps.layer).astype(int), 0, len(pyr[0]) - 1)
    out, cache = [], {}
    for o, l in sorted(set(zip(kps.octave.tolist(), layer.tolist()))):
        sel = np.nonzero((kps.octave == o) & (layer == l))[0]
        img = pyr[o][l]
        if (o, l) not in cache:
            cache[(o, l)] = image_gradients(img)
        ix, iy = cache[(o, l)]
        scale = 2.0 ** o
        xo, yo, so = kps.xy[sel, 0] / scale, kps.xy[sel, 1] / scale, kps.sigma[sel] / scale
        step = _sample_step(so, opts)
        rad = step * 8 * np.sqrt(2) + 1                       # rotated window must stay inside
        h, w = img.shape
        inside = (xo - rad >= 0) & (xo + rad <= w - 1) & (yo - rad >= 0) & (yo + rad <= h - 1)
        if inside.any():
            out.append((sel[inside], ix, iy, xo[inside], yo[inside], step[inside], so[inside]))
    return out


def sift_describe(gray: np.ndarray, kps: Keypoints, opts: DescriptorOptions = BASELINE,
                  return_theta: bool = False):
    """(xy (M, 2), descriptors (M, 128) float32 of unit length) [, orientations (M,) in radians].

    M may differ from len(kps): points too close to the border are dropped and
    multi_orientation may add points. xy is returned so that matches index into it.
    """
    xy_all, d_all, th_all = [], [], []
    for sel, ix, iy, xo, yo, step, so in _groups(gray, kps, opts):
        pi, th = _orientations(ix, iy, xo, yo, step, so, opts)
        d_all.append(_descriptors(ix, iy, xo[pi], yo[pi], step[pi], th, opts))
        xy_all.append(kps.xy[sel[pi]])
        th_all.append(th)
    if not xy_all:
        out = (np.zeros((0, 2)), np.zeros((0, 128), np.float32))
        return out + (np.zeros(0),) if return_theta else out
    out = (np.concatenate(xy_all), np.concatenate(d_all).astype(np.float32))
    return out + (np.concatenate(th_all),) if return_theta else out
