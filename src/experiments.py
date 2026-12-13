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
from .config import RESULTS

EXPERIMENTS = {}


def experiment(name):
    def register(fn):
        EXPERIMENTS[name] = fn
        return fn
    return register


def out_dir(name):
    d = RESULTS / name
    d.mkdir(parents=True, exist_ok=True)
    return d


@experiment("E1a")
def e1a_detector():
    """Harris (fixed scale) vs SIFT detector, both with the SIFT descriptor:
    correct matches on adjacent frames and on 1.5x/2x/3x downscaled copies (tools/test_pairs.py)."""
    raise NotImplementedError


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
