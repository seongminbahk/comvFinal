"""Glue: runs the steps in order. Each step lives in its own module, one function per step."""
from dataclasses import dataclass, field

import numpy as np

from . import config
from .blend import blend_pair
from .chain import canvas_bounds, chain_homographies
from .describe import FINAL, DescriptorOptions, sift_describe
from .detect import harris, sift_detect
from .homography import RansacResult, ransac
from .match import match_ratio
from .warp import warp_inverse


@dataclass
class PipelineConfig:
    detector: str = "sift"                                  # "sift" | "harris"
    descriptor: DescriptorOptions = FINAL
    ratio: float | None = config.RATIO
    n_iter: int = config.RANSAC["n_iter"]
    tau: float = config.RANSAC["tau"]
    refit: bool = True
    normalize: bool = True
    warp_method: str = "bilinear"
    band: float | None = config.BLEND_BAND
    ref: str | int = "middle"                               # "first" | "middle" | index
    seed: int = config.SEED
    detector_kwargs: dict = field(default_factory=dict)


def detect_and_describe(gray: np.ndarray, cfg: PipelineConfig) -> tuple[np.ndarray, np.ndarray]:
    if cfg.detector == "harris":
        kps = harris(gray, **{**config.HARRIS, **cfg.detector_kwargs})
    else:
        kps = sift_detect(gray, **{**config.SIFT, **cfg.detector_kwargs})
    return sift_describe(gray, kps, cfg.descriptor)


def pairwise_homographies(grays: list[np.ndarray], cfg: PipelineConfig
                          ) -> tuple[list[RansacResult], list[dict]]:
    """H for each adjacent pair (frame i -> frame i+1) and per-pair statistics."""
    feats = [detect_and_describe(g, cfg) for g in grays]
    results, stats = [], []
    for i in range(len(grays) - 1):
        (xa, da), (xb, db) = feats[i], feats[i + 1]
        m = match_ratio(da, db, cfg.ratio)
        r = ransac(xa[m[:, 0]], xb[m[:, 1]], n_iter=cfg.n_iter, tau=cfg.tau,
                   refit=cfg.refit, normalize=cfg.normalize, seed=cfg.seed + i)
        results.append(r)
        stats.append({"pair": f"{i}-{i + 1}", "keypoints": [len(xa), len(xb)], "matches": len(m),
                      "inliers": int(r.inliers.sum()),
                      "inlier_ratio": float(r.inliers.mean()) if len(m) else 0.0})
    return results, stats


def resolve_ref(ref: str | int, n: int) -> int:
    if ref == "first":
        return 0
    if ref == "middle":
        return n // 2
    return int(ref)


def build_panorama(colors: list[np.ndarray], grays: list[np.ndarray], cfg: PipelineConfig) -> dict:
    """Returns {"panorama", "mask", "H_to_canvas", "pair_stats", "ref"}."""
    results, pair_stats = pairwise_homographies(grays, cfg)
    ref = resolve_ref(cfg.ref, len(grays))
    H_to_ref = chain_homographies([r.H for r in results], ref)
    T, (h, w) = canvas_bounds(H_to_ref, [g.shape for g in grays])
    H_to_canvas = [T @ H for H in H_to_ref]

    # start from the reference frame and add the others outward, so each blend has one overlap
    order = [ref] + [i for k in range(1, len(grays)) for i in (ref - k, ref + k) if 0 <= i < len(grays)]
    pano = mask = None
    for i in order:
        warped, valid = warp_inverse(colors[i], H_to_canvas[i], (h, w), cfg.warp_method)
        if pano is None:
            pano, mask = warped, valid
        else:
            pano, mask = blend_pair(pano, mask, warped, valid, cfg.band)
    return {"panorama": pano, "mask": mask, "H_to_canvas": H_to_canvas,
            "pair_stats": pair_stats, "ref": ref}
