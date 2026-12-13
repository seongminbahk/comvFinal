#!/usr/bin/env python3
"""Checks the hand-marked check points (cross-check only: not part of the pipeline).

  python tools/check_checkpoints.py data/set1/every30                   # -> table on screen
  python tools/check_checkpoints.py data/set1/every30 --json out.json   # also save the numbers

For each pair, fits a homography with OpenCV (SIFT + ratio 0.75 + RANSAC 3 px), which is allowed
only to cross-check, and reports how far each marked point (x', y') lies from H(x, y). The OpenCV
fit itself agrees with its inliers to well under 1 px on this footage, so a large distance means
the click is off, not the model. The points are never moved: they must stay independent of
any algorithm. Re-mark flagged points with tools/pick_checkpoints.py --pairs ...
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.io_utils import list_frames  # noqa: E402


def validate(cp: dict, n_frames: int, shape: tuple[int, int], n: int = 5) -> list[str]:
    """Structural problems: missing/extra pairs, wrong point count, points outside the frame."""
    h, w = shape
    expected = [f"{i}-{i + 1}" for i in range(n_frames - 1)]
    problems = [f"missing pair {k}" for k in expected if k not in cp]
    problems += [f"unexpected pair {k}" for k in cp if k not in expected]
    for k, pts in cp.items():
        P = np.asarray(pts, float).reshape(-1, 4)
        if len(P) != n:
            problems.append(f"{k}: {len(P)} points instead of {n}")
        xs, ys = P[:, [0, 2]], P[:, [1, 3]]
        if (xs < -0.5).any() or (xs > w - 0.5).any() or (ys < -0.5).any() or (ys > h - 0.5).any():
            problems.append(f"{k}: point outside the frame")
    return problems


def reference_homography(gray_a, gray_b):
    sift = cv2.SIFT_create()
    ka, da = sift.detectAndCompute(gray_a, None)
    kb, db = sift.detectAndCompute(gray_b, None)
    m = [a for a, b in cv2.BFMatcher().knnMatch(da, db, k=2) if a.distance < 0.75 * b.distance]
    p = np.float32([ka[x.queryIdx].pt for x in m])
    q = np.float32([kb[x.trainIdx].pt for x in m])
    H, mask = cv2.findHomography(p, q, cv2.RANSAC, 3.0)
    inl = mask.ravel() == 1
    fit = np.linalg.norm(cv2.perspectiveTransform(p[inl][:, None], H)[:, 0] - q[inl], axis=1)
    return H, int(inl.sum()), float(np.median(fit))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("frames", type=Path)
    p.add_argument("--checkpoints", type=Path, default=None)
    p.add_argument("--flag", type=float, default=3.0, help="flag points farther than this (px)")
    p.add_argument("--json", type=Path, default=None)
    a = p.parse_args()
    path = a.checkpoints or a.frames.parent / "checkpoints.json"
    cp = json.loads(path.read_text())
    files = list_frames(a.frames)
    grays = [cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) for f in files]
    problems = validate(cp, len(files), grays[0].shape)
    for pr in problems:
        print("PROBLEM:", pr)

    report, all_err, flagged_pairs = {}, [], []
    for k in sorted(cp, key=lambda s: int(s.split("-")[0])):
        i, j = (int(s) for s in k.split("-"))
        P = np.asarray(cp[k], float).reshape(-1, 4)
        H, n_inl, fit = reference_homography(grays[i], grays[j])
        err = np.linalg.norm(cv2.perspectiveTransform(P[:, None, :2].astype(np.float32), H)[:, 0] - P[:, 2:], axis=1)
        spread = P[:, :2].std(0)
        flagged = [int(t) + 1 for t in np.where(err > a.flag)[0]]
        if flagged:
            flagged_pairs.append(k)
        all_err.extend(err.tolist())
        report[k] = {"errors_px": err.round(2).tolist(), "reference_inliers": n_inl,
                     "reference_fit_px": round(fit, 3), "spread_xy": spread.round(1).tolist(), "flagged": flagged}
        print(f"{k:6s} err px: " + " ".join(f"{e:5.1f}" for e in err)
              + f" | spread x {spread[0]:4.0f} y {spread[1]:4.0f}" + (f"  <- re-mark {flagged}" if flagged else ""))
    e = np.array(all_err)
    print(f"\nall points: median {np.median(e):.2f} px, mean {e.mean():.2f} px, max {e.max():.2f} px; "
          f"{(e > a.flag).sum()} of {len(e)} above {a.flag} px")
    if flagged_pairs:
        print("re-mark:  python tools/pick_checkpoints.py", a.frames, "--pairs", " ".join(flagged_pairs))
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps({"checkpoints": str(path), "flag_px": a.flag, "problems": problems,
                                      "median_px": float(np.median(e)), "mean_px": float(e.mean()),
                                      "max_px": float(e.max()), "pairs": report}, indent=1))


if __name__ == "__main__":
    main()
