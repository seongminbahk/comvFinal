"""Experiments E1a–E9. Each one is a function registered in EXPERIMENTS and run by
`python run.py --exp <name>`; it writes results/<name>/stats.json and its figures.

Before running an experiment, write its prediction in the report (report/report.typ,
the `prediction` box of that experiment) and commit it: the commit date shows it came first.

What the report reads (report/build.py -> report/generated/data.json):
  results/<name>/stats.json  "table": {"columns": [...], "rows": [[...], ...]}  -> the main table
                             E1b also "ablation" in the same form
  results/<name>/<figure>    E1a fig_scale.png, E1b fig_ablation.png, E2 fig_ratio.png,
                             E3 fig_reproj.png, E4 fig_heatmap.png, E5 fig_holes.png,
                             E6 fig_bands.png, E7 fig_interval.png, E8 fig_reference.png,
                             E9 fig_parallax.png
Other keys of stats.json are kept as the raw statistics of the experiment.
"""
import numpy as np

from . import config
from .config import RESULTS
from .describe import BASELINE, sift_describe
from .detect import build_dog_pyramid, edge_mask, harris, sift_detect
from .homography import apply_homography, dlt
from .io_utils import load_checkpoints, load_frames, save_stats
from .match import match_ratio

EXPERIMENTS = {}

# E1a/E1b: the frame used for the synthetic copies (the reference frame of the panorama:
# curtain, clothes and the edge of the desk, neither the most nor the least textured)
TEST_FRAME = 7
GT_TOL = 3.0          # px: a match agrees with the check-point homography (check points are ~1 px)


def experiment(name):
    def register(fn):
        EXPERIMENTS[name] = fn
        return fn
    return register


def out_dir(name):
    d = RESULTS / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def to_uint8(gray):
    return np.clip(np.round(gray * 255), 0, 255).astype(np.uint8)


def checkpoint_homographies(set_id=1):
    """Ground truth for adjacent pairs that does not depend on the matcher: the normalised DLT
    of the five hand-marked check points of each pair (frame i -> i+1)."""
    cp = load_checkpoints(config.checkpoints_path(set_id))
    return {f"{i}-{j}": dlt(v[:, :2], v[:, 2:], normalize=True) for (i, j), v in cp.items()}


def correct_by_homography(xa, xb, m, H, tol=GT_TOL):
    if len(m) == 0:
        return np.zeros(0, bool)
    return np.linalg.norm(apply_homography(H, xa[m[:, 0]]) - xb[m[:, 1]], axis=1) < tol


def features(gray, detector, opts=BASELINE, **det_kwargs):
    kps = harris(gray, **{**config.HARRIS, **det_kwargs}) if detector == "harris" \
        else sift_detect(gray, **{**config.SIFT, **det_kwargs})
    return sift_describe(gray, kps, opts)


def score(fa, fb, H, ratio=config.RATIO, tol=GT_TOL):
    """(key-points a, key-points b, matches, correct, precision)."""
    (xa, da), (xb, db) = fa, fb
    m = match_ratio(da, db, ratio)
    ok = correct_by_homography(xa, xb, m, H, tol)
    return len(xa), len(xb), len(m), int(ok.sum()), float(ok.mean()) if len(ok) else 0.0


def edge_flags(kps, edge_ratio=10.0):
    """True for key-points that fail Lowe's edge test (tr^2/det of the 2x2 DoG Hessian), evaluated
    at their integer position: the points that `edge_ratio` would remove (diagnostic for E1a)."""
    dog = build_dog_pyramid(kps.pyramid)
    flags = np.zeros(len(kps), bool)
    for o, D in enumerate(dog):
        s = np.nonzero(kps.octave == o)[0]
        l = np.round(kps.layer[s]).astype(int)
        r = np.round(kps.xy[s, 1] / 2 ** o).astype(int)
        c = np.round(kps.xy[s, 0] / 2 ** o).astype(int)
        flags[s] = ~edge_mask(D, l, r, c, edge_ratio)
    return flags


def sift_edge_diagnostic(grays, gt):
    """Precision of SIFT matches whose key-point in the first frame is edge-like vs not."""
    feats = []
    for g in grays:
        k = sift_detect(g, **config.SIFT)
        flag = dict(zip(map(tuple, k.xy), edge_flags(k)))
        xy, d = sift_describe(g, k, BASELINE)
        feats.append((xy, d, np.array([flag[tuple(p)] for p in xy])))
    out = {}
    for is_edge, name in ((True, "edge_like"), (False, "not_edge")):
        c = n = 0
        for i in range(len(grays) - 1):
            (xa, da, ea), (xb, db, _) = feats[i], feats[i + 1]
            m = match_ratio(da, db, config.RATIO)
            ok = correct_by_homography(xa, xb, m, gt[f"{i}-{i + 1}"])
            sel = ea[m[:, 0]] == is_edge
            c += int(ok[sel].sum()); n += int(sel.sum())
        out[name] = {"matches": n, "correct": c, "precision": c / n if n else 0.0}
    out["share_edge_like_keypoints"] = float(np.mean(np.concatenate([f[2] for f in feats])))
    return out


@experiment("E1a")
def e1a_detector():
    """Harris (fixed scale) vs SIFT detector, both with the lecture SIFT descriptor (BASELINE):
    correct matches on adjacent frames and on 1.5x/2x/3x downscaled copies (tools/test_pairs.py).

    Adjacent pairs: a match is correct when it agrees within GT_TOL px with the homography fitted to
    the hand-marked check points. Downscaled copies: test_pairs.correct_matches (2 px, exact T)."""
    from tools.test_pairs import FACTORS, correct_matches, downscaled_copy
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, grays = load_frames(config.frames_dir(1))
    gt = checkpoint_homographies()
    stats = {"descriptor": "BASELINE", "ratio": config.RATIO, "gt_tol_px": GT_TOL,
             "test_frame": TEST_FRAME, "harris": config.HARRIS, "sift": config.SIFT,
             "adjacent": {}, "downscaled": {}}
    for det in ("harris", "sift"):
        F = [features(g, det) for g in grays]
        per_pair = []
        for i in range(len(grays) - 1):
            na, nb, nm, nc, pr = score(F[i], F[i + 1], gt[f"{i}-{i + 1}"])
            per_pair.append({"pair": f"{i}-{i + 1}", "kp": [na, nb], "matches": nm, "correct": nc, "precision": pr})
        stats["adjacent"][det] = per_pair

        g = grays[TEST_FRAME]
        xa, da = F[TEST_FRAME]
        rows = []
        for f in FACTORS:
            small, T = downscaled_copy(to_uint8(g), f)
            xb, db = features(small.astype(np.float64) / 255.0, det)
            m = match_ratio(da, db, config.RATIO)
            ok = correct_matches(xa, xb, m, T)
            rows.append({"factor": f, "kp": [len(xa), len(xb)], "matches": len(m),
                         "correct": int(ok.sum()), "precision": float(ok.mean()) if len(ok) else 0.0})
        stats["downscaled"][det] = rows

    def adj_total(det):
        pp = stats["adjacent"][det]
        c, m = sum(p["correct"] for p in pp), sum(p["matches"] for p in pp)
        return c, (c / m if m else 0.0), int(np.median([p["kp"][0] for p in pp]))

    cols = ["검출기", "키포인트(중앙값)", "인접 쌍 정답 (합)", "정밀도"] + \
           [x for f in FACTORS for x in (f"{f}× 정답", f"{f}× 정밀도")]
    table_rows = []
    for det, name in (("harris", "Harris"), ("sift", "SIFT")):
        c, p, kp = adj_total(det)
        row = [name, kp, c, p]
        for r in stats["downscaled"][det]:
            row += [r["correct"], r["precision"]]
        table_rows.append(row)
    stats["table"] = {"columns": cols, "rows": table_rows}
    stats["sift_edge_diagnostic"] = sift_edge_diagnostic(grays, gt)
    stats["sift_keypoints_per_octave_test_frame"] = np.bincount(
        sift_detect(grays[TEST_FRAME], **config.SIFT).octave).tolist()

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    xs = [1.0] + list(FACTORS)
    for det, name, mk in (("harris", "Harris", "s-"), ("sift", "SIFT", "o-")):
        pp = stats["adjacent"][det]
        adj_c = np.median([p["correct"] for p in pp])
        adj_p = np.median([p["precision"] for p in pp])
        ds = stats["downscaled"][det]
        axes[0].plot(xs, [adj_c] + [r["correct"] for r in ds], mk, label=name)
        axes[1].plot(xs, [adj_p] + [r["precision"] for r in ds], mk, label=name)
    for ax, yl in zip(axes, ("correct matches", "precision")):
        ax.set_xticks(xs, ["adjacent\n(median)", "1.5x", "2x", "3x"])
        ax.set_ylabel(yl); ax.grid(alpha=0.3); ax.legend()
    axes[1].set_ylim(0, 1)
    fig.tight_layout()
    d = out_dir("E1a")
    fig.savefig(d / "fig_scale.png", dpi=200)
    save_stats(d / "stats.json", stats)
    print(stats["table"])


@experiment("E1b")
def e1b_sift_improvements():
    """Baseline descriptor -> add improvements one at a time -> remove each from the final.
    Downscaled (1.5/2/3x) and rotated (15/30/90 deg) copies; correct matches and precision."""
    raise NotImplementedError


@experiment("E2")
def e2_ratio():
    """ratio off / 0.6 / 0.75 / 0.9: matches, inlier ratio, RANSAC iterations needed."""
    raise NotImplementedError


@experiment("E3")
def e3_homography():
    """4-point model vs refit on inliers, x with/without normalisation: check-point reprojection error."""
    raise NotImplementedError


@experiment("E4")
def e4_ransac():
    """n_iter 20/100/500 x tau 1/3/10: inliers, variance over 10 runs (seeds 0..9)."""
    raise NotImplementedError


@experiment("E5")
def e5_warping():
    """forward vs inverse x nearest vs bilinear: number of holes."""
    raise NotImplementedError


@experiment("E6")
def e6_blending():
    """band 0 / 10 / 50 / 200 px / whole overlap: seam visibility and ghosting."""
    raise NotImplementedError


@experiment("E7")
def e7_interval():
    """every 5 / 15 / 30 / 60 frames: inliers per pair, accumulated error at the last frame."""
    raise NotImplementedError


@experiment("E8")
def e8_reference():
    """reference first vs middle: area stretch of the end frames, canvas size."""
    raise NotImplementedError


@experiment("E9")
def e9_parallax():
    """the same pipeline on Set 2: where and how it breaks."""
    raise NotImplementedError
