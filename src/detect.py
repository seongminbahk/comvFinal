"""Step 1 — key-point detection: Harris (fixed scale) and the SIFT detector (DoG extrema).

Coordinate convention (shared with tools/test_pairs.py): pixel centres sit at integer
coordinates, (x, y) = (column, row). A point found at (x_o, y_o) in octave o, where each octave
keeps every second pixel of the previous one (img[::2, ::2]), lies at (2**o * x_o, 2**o * y_o)
in the input image. The image is not doubled first, so no further offset is needed.
"""
from dataclasses import dataclass, field

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

CAMERA_SIGMA = 0.5          # blur assumed to be already present in the input (Lowe 2004, sec. 3.3)


@dataclass
class Keypoints:
    """N key-points. xy is in input-image pixels; sigma is the scale in input-image pixels.

    octave/layer say which Gaussian image the point came from (octave -1 = Harris, which uses the
    input blurred to the base scale). `pyramid` keeps the Gaussian images so that the descriptor
    samples gradients at the scale the point was found, without building them twice.
    """
    xy: np.ndarray                                    # (N, 2) float, (x, y)
    sigma: np.ndarray                                 # (N,) float, in input pixels
    octave: np.ndarray = field(default=None)          # (N,) int
    layer: np.ndarray = field(default=None)           # (N,) float (fractional after refinement)
    response: np.ndarray = field(default=None)        # (N,) float, |D| or Harris R
    pyramid: list = field(default=None, repr=False)   # Gaussian pyramid [octave][layer]
    sigma0: float = 1.6
    n_scales: int = 3

    def __len__(self):
        return len(self.xy)

    def subset(self, idx) -> "Keypoints":
        pick = lambda a: None if a is None else a[idx]
        return Keypoints(self.xy[idx], self.sigma[idx], pick(self.octave), pick(self.layer),
                         pick(self.response), self.pyramid, self.sigma0, self.n_scales)


# ── shared filters (written by hand: library calls that replace a step are not allowed) ──

def gaussian_kernel1d(sigma: float) -> np.ndarray:
    """Normalised 1-D Gaussian, radius ceil(3 sigma)."""
    r = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def _convolve1d(img: np.ndarray, k: np.ndarray, axis: int) -> np.ndarray:
    """Convolution along one axis with reflect padding. The Gaussian is symmetric, so
    correlation and convolution coincide; the kernel is flipped anyway for other kernels."""
    r = len(k) // 2
    pad = [(0, 0)] * img.ndim
    pad[axis] = (r, r)
    p = np.pad(img, pad, mode="reflect")
    out = np.zeros_like(img, dtype=np.float64)
    n = img.shape[axis]
    for t, w in enumerate(k[::-1]):
        sl = [slice(None)] * img.ndim
        sl[axis] = slice(t, t + n)
        out += w * p[tuple(sl)]
    return out


def convolve_separable(img: np.ndarray, k_row: np.ndarray, k_col: np.ndarray) -> np.ndarray:
    """2-D convolution with a separable kernel: k_row along x (columns), k_col along y (rows)."""
    return _convolve1d(_convolve1d(img, k_row, axis=1), k_col, axis=0)


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return img.astype(np.float64, copy=True)
    k = gaussian_kernel1d(sigma)
    return convolve_separable(img, k, k)


def image_gradients(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(Ix, Iy) by central differences, one-sided at the border."""
    p = np.pad(img, 1, mode="edge")
    ix = 0.5 * (p[1:-1, 2:] - p[1:-1, :-2])
    iy = 0.5 * (p[2:, 1:-1] - p[:-2, 1:-1])
    return ix, iy


def max_filter(img: np.ndarray, radius: int) -> np.ndarray:
    """Maximum over a (2r+1) x (2r+1) window (separable), -inf outside the image."""
    p = np.pad(img, radius, mode="constant", constant_values=-np.inf)
    w = 2 * radius + 1
    return sliding_window_view(sliding_window_view(p, w, axis=1).max(-1), w, axis=0).max(-1)


# ── Harris ──

def harris_response(gray: np.ndarray, sigma=1.5, k=0.04, sigma_d=1.0) -> np.ndarray:
    """R = det(M) - k trace(M)^2 with M = G_sigma * [[Ix^2, IxIy], [IxIy, Iy^2]],
    gradients taken after a small blur sigma_d (derivative scale)."""
    ix, iy = image_gradients(gaussian_blur(gray, sigma_d))
    sxx = gaussian_blur(ix * ix, sigma)
    syy = gaussian_blur(iy * iy, sigma)
    sxy = gaussian_blur(ix * iy, sigma)
    return sxx * syy - sxy ** 2 - k * (sxx + syy) ** 2


def harris(gray: np.ndarray, sigma=1.5, k=0.04, rel_threshold=0.001, nms_radius=5,
           max_points=2000, border=8, descriptor_sigma=1.6) -> Keypoints:
    """Harris corners at one fixed scale.

    Keep R > rel_threshold * max(R) that are the maximum of their (2r+1)^2 window, away from the
    border, at most max_points by R. Every point gets the same scale `descriptor_sigma`, so the
    descriptor uses the same fixed window everywhere: this is what "fixed scale" means in E1a.
    """
    R = harris_response(gray, sigma, k)
    keep = (R > rel_threshold * R.max()) & (R == max_filter(R, nms_radius))
    keep[:border] = keep[-border:] = False
    keep[:, :border] = keep[:, -border:] = False
    ys, xs = np.nonzero(keep)
    order = np.argsort(-R[ys, xs])[:max_points]
    ys, xs = ys[order], xs[order]
    n = len(xs)
    base = gaussian_blur(gray, np.sqrt(max(descriptor_sigma ** 2 - CAMERA_SIGMA ** 2, 0.0)))
    return Keypoints(xy=np.c_[xs, ys].astype(np.float64), sigma=np.full(n, descriptor_sigma),
                     octave=np.zeros(n, int), layer=np.zeros(n), response=R[ys, xs],
                     pyramid=[[base]], sigma0=descriptor_sigma, n_scales=1)


# ── SIFT detector ──

def n_octaves_for(shape, n_octaves: int, min_size: int = 16) -> int:
    """No more octaves than the image can hold (smallest side >= min_size)."""
    return max(1, min(n_octaves, int(np.log2(min(shape) / min_size)) + 1))


def build_gaussian_pyramid(gray: np.ndarray, n_octaves=4, n_scales=3, sigma0=1.6) -> list[list[np.ndarray]]:
    """n_octaves x (n_scales + 3) Gaussian images; sigma doubles across n_scales layers.

    Layer i of every octave has scale sigma0 * 2**(i / n_scales) relative to that octave's grid.
    Each layer is blurred incrementally from the previous one (Gaussians compose in variance),
    and the next octave starts from layer n_scales (scale 2 sigma0) subsampled by 2.
    """
    k = 2.0 ** (1.0 / n_scales)
    sig = [sigma0 * k ** i for i in range(n_scales + 3)]
    inc = [np.sqrt(sig[i] ** 2 - sig[i - 1] ** 2) for i in range(1, n_scales + 3)]
    base = gaussian_blur(gray, np.sqrt(sigma0 ** 2 - CAMERA_SIGMA ** 2))
    pyr = []
    for _ in range(n_octaves_for(gray.shape, n_octaves)):
        octave = [base]
        for s in inc:
            octave.append(gaussian_blur(octave[-1], s))
        pyr.append(octave)
        base = octave[n_scales][::2, ::2]
    return pyr


def build_dog_pyramid(gauss: list[list[np.ndarray]]) -> list[np.ndarray]:
    """Differences of adjacent Gaussian layers, one (n_scales + 2, H, W) stack per octave."""
    return [np.stack([o[i + 1] - o[i] for i in range(len(o) - 1)]) for o in gauss]


def find_scale_space_extrema(dog: list[np.ndarray], contrast_threshold=0.03,
                             n_scales=3) -> list[tuple[int, int, int, int]]:
    """(octave, layer, row, col) of 26-neighbour maxima/minima with |D| above the threshold.

    Only the n_scales middle layers are searched (each needs a layer above and below), and
    border pixels are skipped (each needs 8 spatial neighbours).
    """
    out = []
    for o, D in enumerate(dog):
        # 3x3x3 max/min: spatial 3x3 first, then across the three adjacent layers
        mx = sliding_window_view(sliding_window_view(D, 3, axis=2).max(-1), 3, axis=1).max(-1)
        mn = sliding_window_view(sliding_window_view(D, 3, axis=2).min(-1), 3, axis=1).min(-1)
        mx = sliding_window_view(mx, 3, axis=0).max(-1)            # (L-2, H-2, W-2)
        mn = sliding_window_view(mn, 3, axis=0).min(-1)
        c = D[1:-1, 1:-1, 1:-1]
        ext = ((c == mx) & (c > contrast_threshold)) | ((c == mn) & (c < -contrast_threshold))
        ls, rs, cs = np.nonzero(ext)
        out.extend(zip([o] * len(ls), (ls + 1).tolist(), (rs + 1).tolist(), (cs + 1).tolist()))
    return out


def _derivatives(D, l, r, c):
    """Gradient (3,) and Hessian (3, 3) of D in (x, y, s) at integer positions, vectorised over points."""
    g = np.stack([0.5 * (D[l, r, c + 1] - D[l, r, c - 1]),
                  0.5 * (D[l, r + 1, c] - D[l, r - 1, c]),
                  0.5 * (D[l + 1, r, c] - D[l - 1, r, c])], axis=-1)
    v = D[l, r, c]
    dxx = D[l, r, c + 1] - 2 * v + D[l, r, c - 1]
    dyy = D[l, r + 1, c] - 2 * v + D[l, r - 1, c]
    dss = D[l + 1, r, c] - 2 * v + D[l - 1, r, c]
    dxy = 0.25 * (D[l, r + 1, c + 1] - D[l, r + 1, c - 1] - D[l, r - 1, c + 1] + D[l, r - 1, c - 1])
    dxs = 0.25 * (D[l + 1, r, c + 1] - D[l + 1, r, c - 1] - D[l - 1, r, c + 1] + D[l - 1, r, c - 1])
    dys = 0.25 * (D[l + 1, r + 1, c] - D[l + 1, r - 1, c] - D[l - 1, r + 1, c] + D[l - 1, r - 1, c])
    H = np.stack([np.stack([dxx, dxy, dxs], -1), np.stack([dxy, dyy, dys], -1),
                  np.stack([dxs, dys, dss], -1)], axis=-2)
    return v, g, H


def refine_extrema(D, l, r, c, n_scales, contrast_threshold, n_iter=5):
    """Sub-pixel/sub-scale position by fitting a quadratic (Taylor expansion) to D (Lowe 2004, sec. 4).

    offset = -H^-1 g; while any component exceeds 0.5 the sample point moves to the neighbour.
    Returns (l, r, c, offset (N, 3) in (x, y, s), refined |D|) for the points that converge.
    """
    L, Hh, W = D.shape
    l, r, c = l.copy(), r.copy(), c.copy()
    alive = np.ones(len(l), bool)
    off = np.zeros((len(l), 3))
    for _ in range(n_iter):
        idx = np.nonzero(alive)[0]
        if len(idx) == 0:
            break
        v, g, H = _derivatives(D, l[idx], r[idx], c[idx])
        det = np.linalg.det(H)
        ok = np.abs(det) > 1e-12
        o = np.zeros((len(idx), 3))
        o[ok] = -np.linalg.solve(H[ok], g[ok][..., None])[..., 0]
        alive[idx[~ok]] = False
        off[idx] = o
        moving = ok & (np.abs(o) > 0.5).any(1)
        if not moving.any():
            break
        m = idx[moving]
        step = np.round(off[m]).astype(int)
        c[m] += step[:, 0]; r[m] += step[:, 1]; l[m] += step[:, 2]
        inside = (l[m] >= 1) & (l[m] <= n_scales) & (r[m] >= 1) & (r[m] < Hh - 1) & (c[m] >= 1) & (c[m] < W - 1)
        alive[m[~inside]] = False
    idx = np.nonzero(alive)[0]
    v, g, _ = _derivatives(D, l[idx], r[idx], c[idx])
    conv = (np.abs(off[idx]) <= 0.5).all(1)
    val = v + 0.5 * (g * off[idx]).sum(1)
    keep = conv & (np.abs(val) > contrast_threshold)
    k = idx[keep]
    return l[k], r[k], c[k], off[k], np.abs(val[keep])


def edge_mask(D, l, r, c, edge_ratio):
    """Rejects edge-like points: tr(H)^2 / det(H) < (r + 1)^2 / r for the 2x2 spatial Hessian."""
    v = D[l, r, c]
    dxx = D[l, r, c + 1] - 2 * v + D[l, r, c - 1]
    dyy = D[l, r + 1, c] - 2 * v + D[l, r - 1, c]
    dxy = 0.25 * (D[l, r + 1, c + 1] - D[l, r + 1, c - 1] - D[l, r - 1, c + 1] + D[l, r - 1, c - 1])
    tr, det = dxx + dyy, dxx * dyy - dxy ** 2
    return (det > 0) & (tr ** 2 * edge_ratio < (edge_ratio + 1) ** 2 * det)


def sift_detect(gray: np.ndarray, n_octaves=4, n_scales=3, sigma0=1.6, contrast_threshold=0.01,
                refine=False, edge_ratio=None) -> Keypoints:
    """DoG key-points. `refine` (sub-pixel Taylor fit) and `edge_ratio` (Hessian test, Lowe uses 10)
    are E1b improvements: off by default so that the lecture version is the baseline."""
    gauss = build_gaussian_pyramid(gray, n_octaves, n_scales, sigma0)
    dog = build_dog_pyramid(gauss)
    ext = np.array(find_scale_space_extrema(dog, contrast_threshold, n_scales), dtype=int).reshape(-1, 4)
    xy, sig, octs, lays, resp = [], [], [], [], []
    for o, D in enumerate(dog):
        e = ext[ext[:, 0] == o]
        l, r, c = e[:, 1], e[:, 2], e[:, 3]
        if refine and len(l):
            l, r, c, off, val = refine_extrema(D, l, r, c, n_scales, contrast_threshold)
        else:
            off, val = np.zeros((len(l), 3)), np.abs(D[l, r, c])
        if edge_ratio is not None and len(l):
            keep = edge_mask(D, l, r, c, edge_ratio)
            l, r, c, off, val = l[keep], r[keep], c[keep], off[keep], val[keep]
        scale = 2.0 ** o
        xy.append(np.c_[(c + off[:, 0]) * scale, (r + off[:, 1]) * scale])
        layer = l + off[:, 2]
        lays.append(layer)
        sig.append(sigma0 * 2.0 ** (layer / n_scales) * scale)
        octs.append(np.full(len(l), o))
        resp.append(val)
    cat = lambda a, shape: np.concatenate(a) if a else np.zeros(shape)
    return Keypoints(xy=cat(xy, (0, 2)), sigma=cat(sig, 0), octave=cat(octs, 0).astype(int),
                     layer=cat(lays, 0), response=cat(resp, 0), pyramid=gauss,
                     sigma0=sigma0, n_scales=n_scales)
