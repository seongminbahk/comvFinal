"""Experiments E1a–E9. Each one is a function registered in EXPERIMENTS and run by
`python run.py --exp <name>`; it writes results/<name>/stats.json and its figures.

Before running an experiment, write its prediction in the report (report/report.typ,
the `prediction` box of that experiment) and commit it: the commit date shows it came first.

What the report reads (report/build.py -> report/generated/data.json):
  results/<name>/stats.json  "table": {"columns": [...], "rows": [[...], ...]}  -> the main table
                             E1b also "ablation_table" in the same form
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
GT_TOL = 3.0          # px: a match agrees with the reference homography of its pair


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


def reference_homographies(grays):
    """Ground truth for adjacent pairs: OpenCV SIFT + ratio 0.75 + RANSAC (3 px), used only as an
    independent cross-check of our matcher (allowed by the assignment). It agrees with the
    hand-marked check points to a median of ~0.9 px (tools/check_checkpoints.py) and, unlike a
    homography fitted to the five check points, it is supported by matches over the whole frame."""
    from tools.check_checkpoints import reference_homography
    g8 = [to_uint8(g) for g in grays]
    return {f"{i}-{i + 1}": reference_homography(g8[i], g8[i + 1])[0] for i in range(len(g8) - 1)}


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

    Adjacent pairs: a match is correct when it agrees within GT_TOL px with the reference homography
    (reference_homographies). Downscaled copies: test_pairs.correct_matches (2 px, exact T)."""
    from tools.test_pairs import FACTORS, correct_matches, downscaled_copy
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, grays = load_frames(config.frames_dir(1))
    gt = reference_homographies(grays)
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


# E1b: improvements in the order they are tried, each with the failure that motivates it.
# ("det", key, value) goes to sift_detect, ("desc", key, value) to DescriptorOptions.
E1B_STEPS = [
    ("scale_window", "desc", True, "E1a: 1.5x/3x fail; window fixed at 16 px within an octave", "Lowe 2004, 6.1"),
    ("refine", "det", True, "positions snap to the 2^o px grid of their octave", "Lowe 2004, 4"),
    ("orientation_interp", "desc", True, "orientation quantised to 10-degree bins", "Lowe 2004, 5"),
    ("multi_orientation", "desc", True, "ambiguous dominant orientation", "Lowe 2004, 5"),
    ("gaussian_weight", "desc", True, "window corners change content under rotation", "Lowe 2004, 5 and 6.1"),
    ("trilinear", "desc", True, "histograms jump at cell and angle-bin boundaries", "Lowe 2004, 6.1"),
    ("edge_ratio", "det", 10.0, "E1a: edge-like key-points match with precision 0.45", "Lowe 2004, 4.1"),
    ("clip", "desc", 0.2, "non-linear illumination (none in the synthetic copies)", "Lowe 2004, 6.1"),
]
ACCEPT_PRECISION_DROP = 0.02


def e1b_copies(gray):
    from tools.test_pairs import ANGLES, FACTORS, downscaled_copy, rotated_copy
    g8 = to_uint8(gray)
    out = [(f"{f}x", *downscaled_copy(g8, f)) for f in FACTORS]
    out += [(f"{a}deg", *rotated_copy(g8, a)) for a in ANGLES]
    return [(lab, img.astype(np.float64) / 255.0, T) for lab, img, T in out]


def e1b_evaluate(gray, copies, grays, gt, det_kw, opts):
    """Scores of one configuration on the six copies (+ adjacent real pairs and diagnostics)."""
    from tools.test_pairs import correct_matches
    kw = {**config.SIFT, **det_kw}
    xa, da, ta = sift_describe(gray, sift_detect(gray, **kw), opts, return_theta=True)
    res = {"copies": {}}
    for lab, img, T in copies:
        xb, db, tb = sift_describe(img, sift_detect(img, **kw), opts, return_theta=True)
        m = match_ratio(da, db, config.RATIO)
        ok = correct_matches(xa, xb, m, T)
        # diagnostics on repeated detections (paired by position only, not by descriptor)
        proj = apply_homography(T, xa)
        d2 = ((proj[:, None] - xb[None]) ** 2).sum(-1) if len(xb) else np.zeros((len(xa), 0))
        nn = d2.argmin(1) if len(xb) else np.zeros(0, int)
        near = np.sqrt(d2[np.arange(len(xa)), nn]) if len(xb) else np.zeros(0)
        rep = near < 1.5
        rot = np.arctan2(T[1, 0], T[0, 0])
        dth = np.angle(np.exp(1j * (tb[nn[rep]] - ta[rep] - rot))) if rep.any() else np.zeros(0)
        res["copies"][lab] = {
            "kp": [len(xa), len(xb)], "matches": len(m), "correct": int(ok.sum()),
            "precision": float(ok.mean()) if len(ok) else 0.0,
            "repeat_rate": float(rep.mean()) if len(rep) else 0.0,
            "loc_err_median_px": float(np.median(near[near < 3])) if (near < 3).any() else None,
            "orient_err_median_deg": float(np.degrees(np.median(np.abs(dth)))) if len(dth) else None,
        }
    c = [v["correct"] for v in res["copies"].values()]
    pr = [v["precision"] for v in res["copies"].values()]
    res["total_correct"], res["mean_precision"] = int(sum(c)), float(np.mean(pr))
    F = [sift_describe(g, sift_detect(g, **kw), opts) for g in grays]
    cc = mm = 0
    for i in range(len(grays) - 1):
        _, _, nm, nc, _ = score(F[i], F[i + 1], gt[f"{i}-{i + 1}"])
        cc += nc; mm += nm
    res["adjacent_correct"], res["adjacent_precision"] = cc, cc / mm if mm else 0.0
    return res


def _apply(det_kw, opts, step, on=True):
    name, kind, value = step[0], step[1], step[2]
    if kind == "det":
        det_kw = {k: v for k, v in det_kw.items() if k != name}
        if on:
            det_kw[name] = value
        return det_kw, opts
    from .describe import with_option
    off = None if name == "clip" else False
    return det_kw, with_option(opts, **{name: value if on else off})


@experiment("E1b")
def e1b_sift_improvements():
    """Baseline descriptor -> add improvements one at a time -> remove each from the final.
    Downscaled (1.5/2/3x) and rotated (15/30/90 deg) copies; correct matches and precision.

    An improvement is kept when the total of correct matches over the six copies rises and the
    mean precision does not fall by more than ACCEPT_PRECISION_DROP. Rejected ones are reported too."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from dataclasses import asdict

    _, grays = load_frames(config.frames_dir(1))
    gt = reference_homographies(grays)
    gray = grays[TEST_FRAME]
    copies = e1b_copies(gray)
    labels = [c[0] for c in copies]

    det_kw, opts = {}, BASELINE
    cur = e1b_evaluate(gray, copies, grays, gt, det_kw, opts)
    steps = [{"step": 0, "improvement": "baseline", "accepted": True, "motivation": "lecture version",
              "source": "", "result": cur}]
    print(f"baseline: total {cur['total_correct']}, mean precision {cur['mean_precision']:.3f}")
    accepted = []
    for k, step in enumerate(E1B_STEPS, 1):
        cand_det, cand_opts = _apply(det_kw, opts, step)
        res = e1b_evaluate(gray, copies, grays, gt, cand_det, cand_opts)
        ok = (res["total_correct"] > cur["total_correct"]
              and res["mean_precision"] >= cur["mean_precision"] - ACCEPT_PRECISION_DROP)
        steps.append({"step": k, "improvement": step[0], "accepted": bool(ok), "motivation": step[3],
                      "source": step[4], "result": res})
        print(f"+{step[0]:18s}: total {res['total_correct']:5d}, mean precision {res['mean_precision']:.3f}, "
              f"adjacent {res['adjacent_precision']:.3f} -> {'keep' if ok else 'reject'}")
        if ok:
            det_kw, opts, cur = cand_det, cand_opts, res
            accepted.append(step)

    final = cur
    ablation = []
    for step in accepted:
        d, o = _apply(det_kw, opts, step, on=False)
        res = e1b_evaluate(gray, copies, grays, gt, d, o)
        ablation.append({"removed": step[0], "result": res})
        print(f"-{step[0]:18s}: total {res['total_correct']:5d} ({res['total_correct'] - final['total_correct']:+d}), "
              f"mean precision {res['mean_precision']:.3f}")

    stats = {"test_frame": TEST_FRAME, "ratio": config.RATIO, "accept_precision_drop": ACCEPT_PRECISION_DROP,
             "steps": steps, "ablation": ablation,
             "final": {"detector": det_kw, "descriptor": asdict(opts)}}
    cell = lambda r, lab: f"{r['copies'][lab]['correct']}/{r['copies'][lab]['precision']:.2f}".replace("/0.", "/.")
    stats["table"] = {
        "columns": ["단계", "추가한 개선"] + [l.replace("deg", "°").replace("x", "×") for l in labels]
                   + ["정답 합", "정밀도 평균", "인접 정밀도", "채택"],
        "rows": [[s["step"], s["improvement"]] + [cell(s["result"], l) for l in labels]
                 + [s["result"]["total_correct"], s["result"]["mean_precision"],
                    s["result"]["adjacent_precision"], "○" if s["accepted"] else "×"] for s in steps]}
    stats["ablation_table"] = {
        "columns": ["뺀 개선", "정답 합", "Δ", "정밀도 평균", "Δ", "인접 정밀도", "Δ"],
        "rows": [["(최종)", final["total_correct"], 0, final["mean_precision"], 0.0, final["adjacent_precision"], 0.0]]
                + [[a["removed"], a["result"]["total_correct"], a["result"]["total_correct"] - final["total_correct"],
                    a["result"]["mean_precision"], a["result"]["mean_precision"] - final["mean_precision"],
                    a["result"]["adjacent_precision"], a["result"]["adjacent_precision"] - final["adjacent_precision"]]
                   for a in ablation]}

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    names = [s["improvement"] if s["step"] == 0 else "+" + s["improvement"] for s in steps]
    xs = np.arange(len(steps))
    colors = ["tab:green" if s["accepted"] else "tab:gray" for s in steps]
    ax[0].bar(xs, [s["result"]["total_correct"] for s in steps], color=colors)
    ax[0].set_ylabel("correct matches (6 copies)")
    ax[1].plot(xs, [s["result"]["mean_precision"] for s in steps], "o-", label="copies (mean)")
    ax[1].plot(xs, [s["result"]["adjacent_precision"] for s in steps], "s--", label="adjacent pairs")
    ax[1].set_ylabel("precision"); ax[1].set_ylim(0, 1); ax[1].legend()
    for a in ax:
        a.set_xticks(xs, names, rotation=40, ha="right", fontsize=8); a.grid(alpha=0.3)
    fig.tight_layout()
    d = out_dir("E1b")
    fig.savefig(d / "fig_ablation.png", dpi=200)
    save_stats(d / "stats.json", stats)
    print("final:", stats["final"])


E2_RATIOS = (None, 0.6, 0.75, 0.9)
E2_PAIR_SHOWN = 6                      # pair 6-7: curtain and wall, the weakest pair of Set 1
ADAPTIVE_CAP = 5000


def final_features(grays):
    from .describe import FINAL
    return [sift_describe(g, sift_detect(g, **config.SIFT), FINAL) for g in grays]


def draw_matches(ax, img_a, img_b, xa, xb, m, ok, max_lines=250, seed=0):
    """Side-by-side frames with match lines: green = correct, red = wrong."""
    from matplotlib.collections import LineCollection
    w = img_a.shape[1]
    ax.imshow(np.hstack([img_a, img_b])[:, :, ::-1])
    idx = np.arange(len(m))
    if len(idx) > max_lines:
        idx = np.random.default_rng(seed).choice(idx, max_lines, replace=False)
    for good, col in ((False, "red"), (True, "lime")):
        sel = idx[ok[idx] == good]
        seg = [[xa[m[k, 0]], xb[m[k, 1]] + [w, 0]] for k in sel]
        ax.add_collection(LineCollection(seg, colors=col, linewidths=0.5, alpha=0.8))
    ax.set_axis_off()


@experiment("E2")
def e2_ratio():
    """ratio off / 0.6 / 0.75 / 0.9: matches, inlier ratio, RANSAC iterations needed.

    On the 13 adjacent pairs (SIFT + FINAL descriptor). w is measured against the reference
    homography (independent of our RANSAC); N = log(1-0.99)/log(1-w^4) is the theory, and adaptive
    RANSAC (confidence 0.99, cap ADAPTIVE_CAP) gives the iterations actually run. The resulting H is
    scored on the check points to see whether the ratio matters for the final accuracy."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .homography import iterations_needed, ransac, reprojection_error

    colors, grays = load_frames(config.frames_dir(1))
    gt = reference_homographies(grays)
    cps = load_checkpoints(config.checkpoints_path(1))
    F = final_features(grays)
    stats = {"descriptor": "FINAL", "tau": config.RANSAC["tau"], "confidence": 0.99,
             "adaptive_cap": ADAPTIVE_CAP, "ratios": {}}
    for ratio in E2_RATIOS:
        rows = []
        for i in range(len(grays) - 1):
            (xa, da), (xb, db) = F[i], F[i + 1]
            m = match_ratio(da, db, ratio)
            ok = correct_by_homography(xa, xb, m, gt[f"{i}-{i + 1}"])
            w = float(ok.mean()) if len(ok) else 0.0
            r = ransac(xa[m[:, 0]], xb[m[:, 1]], n_iter=ADAPTIVE_CAP, tau=config.RANSAC["tau"],
                       seed=config.SEED + i, adaptive=True, confidence=0.99)
            rows.append({"pair": f"{i}-{i + 1}", "matches": len(m), "correct": int(ok.sum()), "w": w,
                         "n_theory": iterations_needed(w, 0.99), "n_run": r.n_iter,
                         "ransac_inliers": int(r.inliers.sum()),
                         "reproj_px": reprojection_error(r.H, cps[(i, i + 1)])})
        stats["ratios"]["off" if ratio is None else str(ratio)] = rows

    cols = ["비율", "매칭 합", "정답 합", "w (전체)", "w (최저 쌍)", "N 이론 (중앙값)", "N 이론 (최대)",
            "실제 반복 (중앙값)", "실제 반복 (최대)", "재투영 오차 중앙값", "재투영 오차 최대"]
    trows = []
    for key, rows in stats["ratios"].items():
        mt, ct = sum(r["matches"] for r in rows), sum(r["correct"] for r in rows)
        nth = [min(r["n_theory"], 1e9) for r in rows]
        trows.append(["끔" if key == "off" else key, mt, ct, ct / mt if mt else 0.0, min(r["w"] for r in rows),
                      int(round(np.median(nth))), int(round(max(nth))),
                      int(np.median([r["n_run"] for r in rows])), max(r["n_run"] for r in rows),
                      float(np.median([r["reproj_px"] for r in rows])), max(r["reproj_px"] for r in rows)])
    stats["table"] = {"columns": cols, "rows": trows}

    i = E2_PAIR_SHOWN
    (xa, da), (xb, db) = F[i], F[i + 1]
    fig, axes = plt.subplots(2, 2, figsize=(12, 3.9))
    for ax, ratio in zip(axes.ravel(), E2_RATIOS):
        m = match_ratio(da, db, ratio)
        ok = correct_by_homography(xa, xb, m, gt[f"{i}-{i + 1}"])
        draw_matches(ax, colors[i], colors[i + 1], xa, xb, m, ok)
        ax.set_title(f"ratio {'off' if ratio is None else ratio}: {len(m)} matches, "
                     f"{ok.sum()} correct (w = {ok.mean():.2f})", fontsize=9)
    fig.tight_layout()
    d = out_dir("E2")
    fig.savefig(d / "fig_ratio.png", dpi=170)
    save_stats(d / "stats.json", stats)
    for r in trows:
        print(r)


E3_SEEDS = 10
E3_CONDITIONS = [("4점, 정규화 없음", False, False), ("4점, 정규화", False, True),
                 ("재추정, 정규화 없음", True, False), ("재추정, 정규화", True, True)]


@experiment("E3")
def e3_homography():
    """4-point model vs refit on inliers, x with/without normalisation: check-point reprojection error.

    For each of E3_SEEDS seeds and each adjacent pair, the four conditions share the seed, so they
    draw the same random samples. Error of a pair = mean distance of its five check points,
    averaged over seeds. Diagnostic: condition number of A for the 4-point sample and for the inlier
    set, raw and normalised."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .homography import build_A, normalize_points, ransac, reprojection_error

    _, grays = load_frames(config.frames_dir(1))
    cps = load_checkpoints(config.checkpoints_path(1))
    F = final_features(grays)
    n_pairs = len(grays) - 1
    err = np.zeros((len(E3_CONDITIONS), E3_SEEDS, n_pairs))
    cond = {"sample_raw": [], "sample_norm": [], "inliers_raw": [], "inliers_norm": []}
    n_inl = np.zeros((E3_SEEDS, n_pairs), int)

    def cond_of(src, dst, norm):
        if norm:
            src, _ = normalize_points(src); dst, _ = normalize_points(dst)
        return float(np.linalg.cond(build_A(src, dst)))

    for i in range(n_pairs):
        (xa, da), (xb, db) = F[i], F[i + 1]
        m = match_ratio(da, db, config.RATIO)
        src, dst = xa[m[:, 0]], xb[m[:, 1]]
        for sd in range(E3_SEEDS):
            seed = 1000 * sd + i
            for c, (_, refit, norm) in enumerate(E3_CONDITIONS):
                r = ransac(src, dst, n_iter=config.RANSAC["n_iter"], tau=config.RANSAC["tau"],
                           refit=refit, normalize=norm, seed=seed)
                err[c, sd, i] = reprojection_error(r.H, cps[(i, i + 1)])
                if refit and norm:
                    n_inl[sd, i] = r.inliers.sum()
                    s4 = r.best_sample
                    cond["sample_raw"].append(cond_of(src[s4], dst[s4], False))
                    cond["sample_norm"].append(cond_of(src[s4], dst[s4], True))
                    inl = r.inliers
                    cond["inliers_raw"].append(cond_of(src[inl], dst[inl], False))
                    cond["inliers_norm"].append(cond_of(src[inl], dst[inl], True))
    per_pair = err.mean(1)                                    # (conditions, pairs)
    stats = {"seeds": E3_SEEDS, "ratio": config.RATIO, "n_iter": config.RANSAC["n_iter"], "tau": config.RANSAC["tau"],
             "per_pair": {name: per_pair[c].tolist() for c, (name, _, _) in enumerate(E3_CONDITIONS)},
             "seed_std_px": {name: float(err[c].std(0).mean()) for c, (name, _, _) in enumerate(E3_CONDITIONS)},
             "cond_median": {k: float(np.median(v)) for k, v in cond.items()},
             "inliers_median": int(np.median(n_inl))}
    cond_col = {(False, False): cond["sample_raw"], (False, True): cond["sample_norm"],
                (True, False): cond["inliers_raw"], (True, True): cond["inliers_norm"]}
    rows = []
    for c, (name, refit, norm) in enumerate(E3_CONDITIONS):
        pp = per_pair[c]
        worst = int(np.argmax(pp))
        rows.append([name, float(np.median(pp)), float(pp.mean()), float(pp.max()), f"{worst}-{worst + 1}",
                     stats["seed_std_px"][name], f"{np.median(cond_col[(refit, norm)]):.1e}"])
    stats["table"] = {"columns": ["조건", "오차 중앙값", "오차 평균", "오차 최대", "최대 쌍", "시드 간 표준편차",
                                  "cond(A) 중앙값"], "rows": rows}

    fig, ax = plt.subplots(figsize=(9, 3.0))
    xs = np.arange(n_pairs)
    for c, (name, _, _), mk in zip(range(4), E3_CONDITIONS, ("s--", "o--", "s-", "o-")):
        label = {"4점, 정규화 없음": "4-pt, raw", "4점, 정규화": "4-pt, normalised",
                 "재추정, 정규화 없음": "refit, raw", "재추정, 정규화": "refit, normalised"}[name]
        ax.plot(xs, per_pair[c], mk, label=label, ms=4)
    ax.set_xticks(xs, [f"{i}-{i + 1}" for i in xs], fontsize=8)
    ax.set_yscale("log"); ax.set_ylabel("check-point error (px, log)"); ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8, ncol=4)
    fig.tight_layout()
    d = out_dir("E3")
    fig.savefig(d / "fig_reproj.png", dpi=200)
    save_stats(d / "stats.json", stats)
    for r in rows:
        print(r)
    print("cond median:", stats["cond_median"], "inliers median:", stats["inliers_median"])


E4_ITERS = (20, 100, 500)
E4_TAUS = (1.0, 3.0, 10.0)
E4_RUNS = 10
E4_FAIL_PX = 10.0


@experiment("E4")
def e4_ransac():
    """n_iter 20/100/500 x tau 1/3/10: inliers, variance over 10 runs (seeds 0..9).

    Two settings: "normal" = the 13 adjacent pairs with ratio 0.75 (pipeline setting; inlier mean/std
    averaged over pairs), "hard" = the pair with the lowest w when the ratio test is off. Refit and
    normalisation on. Also the check-point reprojection error and the failure rate (> E4_FAIL_PX)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .homography import ransac, reprojection_error

    _, grays = load_frames(config.frames_dir(1))
    cps = load_checkpoints(config.checkpoints_path(1))
    gt = reference_homographies(grays)
    F = final_features(grays)
    n_pairs = len(grays) - 1
    pairs = {}
    for ratio in (config.RATIO, None):
        for i in range(n_pairs):
            (xa, da), (xb, db) = F[i], F[i + 1]
            m = match_ratio(da, db, ratio)
            w = float(correct_by_homography(xa, xb, m, gt[f"{i}-{i + 1}"]).mean())
            pairs[(ratio, i)] = (xa[m[:, 0]], xb[m[:, 1]], w)
    hard = min(range(n_pairs), key=lambda i: pairs[(None, i)][2])
    settings = {"normal": [(config.RATIO, i) for i in range(n_pairs)], "hard": [(None, hard)]}

    stats = {"runs": E4_RUNS, "fail_px": E4_FAIL_PX, "hard_pair": f"{hard}-{hard + 1}",
             "hard_w": pairs[(None, hard)][2], "hard_matches": len(pairs[(None, hard)][0]),
             "normal_w_range": [min(pairs[(config.RATIO, i)][2] for i in range(n_pairs)),
                                max(pairs[(config.RATIO, i)][2] for i in range(n_pairs))], "cells": {}}
    grids = {}
    for name, keys in settings.items():
        g = {k: np.zeros((len(E4_ITERS), len(E4_TAUS))) for k in ("mean", "std", "err", "fail")}
        for a, n_iter in enumerate(E4_ITERS):
            for b, tau in enumerate(E4_TAUS):
                inl = np.zeros((len(keys), E4_RUNS)); err = np.zeros((len(keys), E4_RUNS))
                for p_, key in enumerate(keys):
                    src, dst, _ = pairs[key]
                    for run in range(E4_RUNS):
                        r = ransac(src, dst, n_iter=n_iter, tau=tau, seed=100 * run + key[1])
                        inl[p_, run] = r.inliers.sum()
                        err[p_, run] = reprojection_error(r.H, cps[(key[1], key[1] + 1)])
                g["mean"][a, b] = inl.mean(1).mean()
                g["std"][a, b] = inl.std(1).mean()
                g["err"][a, b] = float(np.median(err))
                g["fail"][a, b] = float((err > E4_FAIL_PX).mean())
                stats["cells"][f"{name}/{n_iter}/{tau:g}"] = {
                    "inliers_mean": g["mean"][a, b], "inliers_std": g["std"][a, b],
                    "err_median": g["err"][a, b], "fail_rate": g["fail"][a, b]}
        grids[name] = g

    rows = []
    for name, label in (("normal", "보통"), ("hard", "어려움")):
        for a, n_iter in enumerate(E4_ITERS):
            row = [label, n_iter]
            for b in range(len(E4_TAUS)):
                gg = grids[name]
                row.append(f"{gg['mean'][a, b]:.0f}±{gg['std'][a, b]:.1f} / {gg['err'][a, b]:.2f}"
                           + (f" ({gg['fail'][a, b]:.0%})" if gg["fail"][a, b] > 0 else ""))
            rows.append(row)
    stats["table"] = {"columns": ["상황", "반복"] + [f"τ = {t:g} px" for t in E4_TAUS], "rows": rows}

    fig, axes = plt.subplots(1, 4, figsize=(12, 2.8))
    panels = [("normal", "std", "normal: inlier std"), ("normal", "err", "normal: error (px)"),
              ("hard", "std", "hard: inlier std"), ("hard", "err", "hard: error (px)")]
    for ax, (name, key, title) in zip(axes, panels):
        z = grids[name][key]
        im = ax.imshow(z, cmap="viridis_r" if key == "err" else "magma_r", aspect="auto",
                       norm=matplotlib.colors.LogNorm() if key == "err" else None)
        for a in range(z.shape[0]):
            for b in range(z.shape[1]):
                ax.text(b, a, f"{z[a, b]:.1f}" if key == "std" else f"{z[a, b]:.2f}", ha="center", va="center",
                        fontsize=8, color="white" if im.norm(z[a, b]) > 0.5 else "black")
        ax.set_xticks(range(len(E4_TAUS)), [f"τ={t:g}" for t in E4_TAUS], fontsize=8)
        ax.set_yticks(range(len(E4_ITERS)), [str(n) for n in E4_ITERS], fontsize=8)
        ax.set_title(title, fontsize=9)
    axes[0].set_ylabel("iterations")
    fig.tight_layout()
    d = out_dir("E4")
    fig.savefig(d / "fig_heatmap.png", dpi=200)
    save_stats(d / "stats.json", stats)
    print("hard pair", stats["hard_pair"], "w", round(stats["hard_w"], 3), "normal w", stats["normal_w_range"])
    for r in rows:
        print(r)


E5_FRAMES = (0, 3, 6, 13)
E5_METHODS = (("forward", "nearest"), ("forward", "bilinear"), ("inverse", "nearest"), ("inverse", "bilinear"))
E5_CROP = 90                                  # canvas px, side of the zoomed crop in the figure


def panorama_geometry(grays):
    """H_to_canvas, canvas shape and reference index exactly as build_panorama computes them."""
    from .chain import canvas_bounds, chain_homographies
    from .pipeline import PipelineConfig, pairwise_homographies, resolve_ref
    cfg = PipelineConfig()
    results, _ = pairwise_homographies(grays, cfg)
    ref = resolve_ref(cfg.ref, len(grays))
    H_to_ref = chain_homographies([r.H for r in results], ref)
    T, shape = canvas_bounds(H_to_ref, [g.shape for g in grays])
    return [T @ H for H in H_to_ref], shape, ref


def local_area_scale(H, shape, step=8):
    """|det J| of the homography over a grid of frame pixels: canvas area per source pixel."""
    h, w = shape[:2]
    ys, xs = np.mgrid[0:h:step, 0:w:step]
    Hn = H / np.cbrt(np.linalg.det(H))
    d = Hn[2, 0] * xs + Hn[2, 1] * ys + Hn[2, 2]
    return np.abs(1.0 / d ** 3)


def psnr_vs_reference(img, warped, H, shape, fp, margin=3):
    """PSNR of a warp against OpenCV's bicubic warpPerspective (cross-check only), inside the
    footprint eroded by `margin` px. Staircase (nearest) and blur (bilinear) both lower it."""
    import cv2
    ref = cv2.warpPerspective(img.astype(np.float32), H, (shape[1], shape[0]), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_CONSTANT)
    inner = fp.copy()
    for _ in range(margin):
        inner[1:-1, 1:-1] &= inner[:-2, 1:-1] & inner[2:, 1:-1] & inner[1:-1, :-2] & inner[1:-1, 2:]
    mse = float(np.mean((np.clip(warped[inner], 0, 1) - np.clip(ref[inner], 0, 1)) ** 2))
    return 10 * np.log10(1.0 / mse)


@experiment("E5")
def e5_warping():
    """forward vs inverse x nearest vs bilinear: number of holes.

    Frames E5_FRAMES are warped into the real Set 1 canvas (reference 7). Holes = footprint pixels
    that received no value. Local area scale |det J| tells how much each frame is enlarged. For the
    inverse warps, PSNR against OpenCV's bicubic warp (cross-check) measures staircase and blur."""
    import time
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .chain import area_stretch
    from .warp import count_holes, footprint, warp_forward, warp_inverse

    colors, grays = load_frames(config.frames_dir(1))
    H_c, shape, ref = panorama_geometry(grays)
    stats = {"ref": ref, "canvas": list(shape), "frames": {}}
    rows, keep = [], {}
    for f in E5_FRAMES:
        H = H_c[f]
        fp = footprint(H, colors[f].shape, shape, border=0)
        las = local_area_scale(H, colors[f].shape)
        entry = {"area_stretch": area_stretch(H, colors[f].shape), "local_scale_min": float(las.min()),
                 "local_scale_max": float(las.max()), "footprint_px": int(fp.sum()), "methods": {}}
        row = [f, f"{entry['area_stretch']:.2f} ({entry['local_scale_min']:.2f}–{entry['local_scale_max']:.2f})"]
        for direction, method in E5_METHODS:
            t = time.perf_counter()
            fn = warp_forward if direction == "forward" else warp_inverse
            out, mask = fn(colors[f], H, shape, method)
            dt = time.perf_counter() - t
            holes = count_holes(mask, fp)
            m = {"holes": holes, "hole_ratio": holes / entry["footprint_px"], "seconds": dt}
            if direction == "inverse":
                m["psnr_vs_cubic_db"] = psnr_vs_reference(colors[f], out, H, shape, fp)
            entry["methods"][f"{direction}/{method}"] = m
            row.append(f"{m['hole_ratio']:.1%}" + (f" / {m['psnr_vs_cubic_db']:.1f} dB" if direction == "inverse" else ""))
            if f == E5_FRAMES[0]:
                keep[(direction, method)] = (out, mask)
        stats["frames"][str(f)] = entry
        rows.append(row)
    secs = {f"{d}/{m}": float(np.median([stats["frames"][str(f)]["methods"][f"{d}/{m}"]["seconds"] for f in E5_FRAMES]))
            for d, m in E5_METHODS}
    stats["seconds_median"] = secs
    rows.append(["시간(초, 중앙값)", ""] + [f"{secs[f'{d}/{m}']:.2f}" for d, m in E5_METHODS])
    stats["table"] = {"columns": ["프레임", "면적 비 (국소 최소–최대)", "순방향 최근접", "순방향 쌍선형",
                                  "역방향 최근접 (구멍 / PSNR)", "역방향 쌍선형"], "rows": rows}

    # crop: the most textured window among those where forward/nearest leaves > half the pixels empty
    f = E5_FRAMES[0]
    ref_img, ref_mask = keep[("inverse", "bilinear")]
    gy, gx = np.gradient(ref_img.mean(2))
    fp = footprint(H_c[f], colors[f].shape, shape, border=0)
    energy = np.hypot(gx, gy) * fp
    holes_fn = fp & ~keep[("forward", "nearest")][1]
    c = E5_CROP
    from numpy.lib.stride_tricks import sliding_window_view
    S = sliding_window_view(energy, (c, c))[::8, ::8].sum((-1, -2))
    full = sliding_window_view(fp, (c, c))[::8, ::8].all((-1, -2))
    enlarged = sliding_window_view(holes_fn, (c, c))[::8, ::8].mean((-1, -2)) > 0.5
    S[~(full & enlarged)] = -1
    yy, xx = np.unravel_index(np.argmax(S), S.shape)
    y0, x0 = yy * 8, xx * 8
    stats["crop_xywh"] = [int(x0), int(y0), c, c]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.3))
    for ax, (d, m) in zip(axes, E5_METHODS):
        out, mask = keep[(d, m)]
        crop = np.clip(out[y0:y0 + c, x0:x0 + c, ::-1], 0, 1).copy()
        hole = fp[y0:y0 + c, x0:x0 + c] & ~mask[y0:y0 + c, x0:x0 + c]
        crop[hole] = (1, 0, 0)
        ax.imshow(crop, interpolation="nearest")
        ax.set_title(f"{d} / {m}: holes {hole.mean():.0%}", fontsize=9)
        ax.set_axis_off()
    fig.tight_layout()
    d = out_dir("E5")
    fig.savefig(d / "fig_holes.png", dpi=200)
    save_stats(d / "stats.json", stats)
    for r in rows:
        print(r)


E6_BANDS = (0, 10, 50, 200, None)
E6_STRIP = 3                 # px on each side of the overlap centre line
E6_CROP = (240, 240)         # (h, w) of the figure crops


def seam_centre(mask1, mask2):
    """Canvas mask of the overlap centre line (per row, as alpha_map places the band)."""
    from .blend import _side_axis
    ov = mask1 & mask2
    axis, _ = _side_axis(mask1, mask2)
    o = ov if axis == 1 else ov.T
    line = np.zeros_like(o)
    for r in np.nonzero(o.any(1))[0]:
        xs = np.nonzero(o[r])[0]
        line[r, int(round(0.5 * (xs[0] + xs[-1])))] = True
    return (line if axis == 1 else line.T), axis


def blend_metrics(pano, mask, warped, valid, band):
    """Seam visibility, ghosting and mean brightness difference for one blend step."""
    from .blend import alpha_map, blend_pair
    out, union = blend_pair(pano, mask, warped, valid, band)
    ov = mask & valid
    g1, g2, gb = pano.mean(2), warped.mean(2), out.mean(2)
    line, axis = seam_centre(mask, valid)
    strip = line.copy()
    for k in range(1, E6_STRIP + 1):
        strip |= np.roll(line, k, axis=axis) | np.roll(line, -k, axis=axis)
    strip &= ov
    grad = np.abs(np.diff(gb, axis=axis, append=0.0 if axis == 1 else 0.0))
    inner = ov & np.roll(ov, -1, axis=axis)
    a = alpha_map(mask, valid, band)
    m = {"seam_visibility": float(grad[strip & inner].mean() / grad[inner].mean()),
         "ghosting": float((4 * a * (1 - a) * np.abs(g1 - g2))[ov].mean()),
         "mean_diff": float((g1 - g2)[ov].mean()), "abs_diff": float(np.abs(g1 - g2)[ov].mean()),
         "overlap_width": float(ov.sum() / max(ov.any(axis).sum(), 1))}
    return out, union, m, np.abs(g1 - g2) * strip


def panorama_with_band(colors, grays, band, geom=None, on_step=None):
    """Same order as build_panorama, with a chosen band; on_step(i, pano, mask, warped, valid)."""
    from .blend import blend_pair
    from .warp import warp_inverse
    H_c, shape, ref = geom or panorama_geometry(grays)
    order = [ref] + [i for k in range(1, len(grays)) for i in (ref - k, ref + k) if 0 <= i < len(grays)]
    pano = mask = None
    for i in order:
        warped, valid = warp_inverse(colors[i], H_c[i], shape, "bilinear")
        if pano is None:
            pano, mask = warped, valid
            continue
        if on_step is not None:
            res = on_step(i, pano, mask, warped, valid)
            if res is not None:
                pano, mask = res
                continue
        pano, mask = blend_pair(pano, mask, warped, valid, band)
    return pano, mask


@experiment("E6")
def e6_blending():
    """band 0 / 10 / 50 / 200 px / whole overlap: seam visibility and ghosting.

    Set 1 (aligned to ~1 px) and Set 2 (chair within 1 m: parallax). Metrics per blend step,
    averaged over steps: seam visibility = mean |gradient| across the seam in a +-E6_STRIP px strip
    around the overlap centre line / mean |gradient| in the overlap (1 = invisible); ghosting = mean
    of 4 alpha (1 - alpha) |I1 - I2| over the overlap (0 for a hard seam)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stats = {"strip_px": E6_STRIP, "sets": {}}
    crops = {}
    for set_id in (1, 2):
        colors, grays = load_frames(config.frames_dir(set_id))
        geom = panorama_geometry(grays)
        per_band = {}
        # crop centre: the seam point with the largest local |I1 - I2| (decided once, on band 0)
        diffs = {}

        def pick(i, pano, mask, warped, valid):
            _, _, m, d = blend_metrics(pano, mask, warped, valid, 0)
            diffs[i] = (m, d)
        panorama_with_band(colors, grays, 0, geom, pick)
        best = None
        for i, (m, d) in diffs.items():
            from numpy.lib.stride_tricks import sliding_window_view
            S = sliding_window_view(d, (61, 61))[::10, ::10].sum((-1, -2))
            yy, xx = np.unravel_index(np.argmax(S), S.shape)
            if best is None or S[yy, xx] > best[0]:
                best = (S[yy, xx], i, yy * 10 + 30, xx * 10 + 30)
        _, step_frame, cy, cx = best
        h, w = geom[1]
        y0 = int(np.clip(cy - E6_CROP[0] // 2, 0, h - E6_CROP[0]))
        x0 = int(np.clip(cx - E6_CROP[1] // 2, 0, w - E6_CROP[1]))
        for band in E6_BANDS:
            steps = []

            def record(i, pano, mask, warped, valid, steps=steps, band=band):
                out, union, m, _ = blend_metrics(pano, mask, warped, valid, band)
                m["frame"] = i
                steps.append(m)
                return out, union
            pano, _ = panorama_with_band(colors, grays, band, geom, record)
            key = "all" if band is None else str(band)
            per_band[key] = {"steps": steps,
                             "seam_visibility": float(np.mean([m["seam_visibility"] for m in steps])),
                             "ghosting": float(np.mean([m["ghosting"] for m in steps])),
                             "overlap_width": float(np.mean([m["overlap_width"] for m in steps]))}
            crops[(set_id, key)] = pano[y0:y0 + E6_CROP[0], x0:x0 + E6_CROP[1]]
        stats["sets"][str(set_id)] = {"bands": per_band, "crop_xywh": [x0, y0, E6_CROP[1], E6_CROP[0]],
                                      "crop_step_frame": step_frame,
                                      "mean_abs_diff": float(np.mean([m["abs_diff"] for m in per_band["0"]["steps"]])),
                                      "mean_brightness_diff": float(np.mean([abs(m["mean_diff"]) for m in per_band["0"]["steps"]]))}

    cols = ["띠 폭"] + [f"Set {k} {n}" for k in (1, 2) for n in ("이음새 가시성", "고스팅")]
    rows = []
    for band in E6_BANDS:
        key = "all" if band is None else str(band)
        label = f"전체 (약 {stats['sets']['1']['bands']['all']['overlap_width']:.0f} px)" if band is None else f"{band} px"
        row = [label]
        for k in ("1", "2"):
            b = stats["sets"][k]["bands"][key]
            row += [b["seam_visibility"], b["ghosting"] * 1000]
        rows.append(row)
    stats["table"] = {"columns": cols, "rows": rows}

    fig, axes = plt.subplots(2, len(E6_BANDS), figsize=(12, 5.0))
    for r, set_id in enumerate((1, 2)):
        for c, band in enumerate(E6_BANDS):
            key = "all" if band is None else str(band)
            ax = axes[r, c]
            ax.imshow(np.clip(crops[(set_id, key)][:, :, ::-1], 0, 1))
            ax.set_axis_off()
            if r == 0:
                ax.set_title("whole overlap" if band is None else f"band {band} px", fontsize=9)
        axes[r, 0].text(-0.05, 0.5, f"Set {set_id}", transform=axes[r, 0].transAxes, rotation=90,
                        ha="right", va="center", fontsize=9)
    fig.tight_layout()
    d = out_dir("E6")
    fig.savefig(d / "fig_bands.png", dpi=170)
    save_stats(d / "stats.json", stats)
    for row in rows:
        print([row[0]] + [round(v, 3) for v in row[1:]])
    print({k: (round(v["mean_abs_diff"], 4), round(v["mean_brightness_diff"], 4), v["crop_xywh"], v["crop_step_frame"])
           for k, v in stats["sets"].items()})


E7_KEY_STEP = 60            # source frames between common keyframes (src 0, 60, ..., 360)
E7_REF_SRC = 180            # middle common keyframe: the reference of every chain
E7_ENDS_SRC = (0, 360)


def frame_grid(shape, nx=9, ny=5):
    h, w = shape[:2]
    xs, ys = np.meshgrid(np.linspace(0, w - 1, nx), np.linspace(0, h - 1, ny))
    return np.c_[xs.ravel(), ys.ravel()]


@experiment("E7")
def e7_interval():
    """every 5 / 15 / 30 / 60 frames: inliers per pair, accumulated error at the last frame.

    Ground truth: one direct OpenCV homography (cross-check) from each end keyframe (source frames
    0 and 360, about 30 degrees apart from it) to the reference keyframe (180): independent of every
    chain. Each interval's own chain maps the end keyframes to the reference; the error is the
    mean distance over a 9x5 grid of frame points, mapped there by our chain and back by
    the inverse ground truth (end-frame pixels), using only grid points that the ground truth maps
    inside the reference frame (where its matches are). For comparison, OpenCV's own 3-hop chain
    over the every-60 frames is scored the same way."""
    import time
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .chain import chain_homographies, map_points
    from .pipeline import PipelineConfig, pairwise_homographies
    from tools.check_checkpoints import reference_homography

    def ocv_chain(grays, every):
        G = [reference_homography(to_uint8(grays[k]), to_uint8(grays[k + 1]))[0] for k in range(len(grays) - 1)]
        return chain_homographies(G, E7_REF_SRC // every)

    _, g60 = load_frames(config.frames_dir(1, 60))
    ref = to_uint8(g60[E7_REF_SRC // E7_KEY_STEP])
    gt, gt_info = {}, {}
    for src in E7_ENDS_SRC:                   # one direct hop from each end to the reference: no chain
        H, n, fit = reference_homography(to_uint8(g60[src // E7_KEY_STEP]), ref)
        gt[src], gt_info[str(src)] = H, {"inliers": n, "fit_median_px": fit}
    full = frame_grid(g60[0].shape, 17, 9)
    h, w = g60[0].shape
    grids = {}
    for src in E7_ENDS_SRC:                   # only where the direct homography is supported by matches
        q = map_points(gt[src], full)
        grids[src] = full[(q[:, 0] >= 0) & (q[:, 0] <= w - 1) & (q[:, 1] >= 0) & (q[:, 1] <= h - 1)]
        gt_info[str(src)]["grid_points"] = len(grids[src])

    def end_errors(H_to_ref, every):
        # measured back in the end frame's own pixels: the reference frame stretches frame 0 by ~3x,
        # which would inflate every error by the same factor
        return {src: float(np.linalg.norm(map_points(np.linalg.inv(gt[src]) @ H_to_ref[src // every], grids[src])
                                          - grids[src], axis=1).mean())
                for src in E7_ENDS_SRC}

    stats = {"key_step": E7_KEY_STEP, "ref_src": E7_REF_SRC, "intervals": {}, "gt_direct": gt_info,
             "opencv_chain_error_px": {"every60": end_errors(ocv_chain(g60, 60), 60)}}
    rows = []
    for every in config.E7_INTERVALS:
        _, grays = load_frames(config.frames_dir(1, every))
        t = time.perf_counter()
        results, pair_stats = pairwise_homographies(grays, PipelineConfig())
        dt = time.perf_counter() - t
        H_to_ref = chain_homographies([r.H for r in results], E7_REF_SRC // every)
        inl = np.array([r.inliers.sum() for r in results])
        ratio = np.array([r.inliers.mean() for r in results])
        err = end_errors(H_to_ref, every)
        hops = E7_REF_SRC // every
        stats["intervals"][str(every)] = {"frames": len(grays), "pairs": len(results), "hops_to_end": hops,
                                          "inliers": inl.tolist(), "inlier_ratio": ratio.tolist(),
                                          "end_error_px": err, "seconds": dt}
        rows.append([every, len(grays), hops, int(np.median(inl)), int(inl.min()), float(np.median(ratio)),
                     err[0], err[360], dt])
        print(rows[-1])
    stats["table"] = {"columns": ["간격", "프레임", "끝까지 곱한 횟수", "inlier 중앙값", "inlier 최소",
                                  "inlier 비율 중앙값", "누적 오차 src 0 (px)", "누적 오차 src 360 (px)", "시간 (초)"],
                      "rows": rows}

    fig, axes = plt.subplots(1, 2, figsize=(9, 2.8))
    ev = [r[0] for r in rows]
    axes[0].plot(ev, [r[3] for r in rows], "o-", label="median")
    axes[0].plot(ev, [r[4] for r in rows], "s--", label="min")
    axes[0].set_xlabel("interval (frames)"); axes[0].set_ylabel("inliers per pair"); axes[0].legend(fontsize=8)
    axes[1].plot(ev, [r[6] for r in rows], "o-", label="frame 0 (left end)")
    axes[1].plot(ev, [r[7] for r in rows], "s-", label="frame 360 (right end)")
    oc = stats["opencv_chain_error_px"]["every60"]
    axes[1].axhline(oc[0], color="C0", ls=":", lw=1, label="OpenCV 3-hop chain, frame 0")
    axes[1].axhline(oc[360], color="C1", ls=":", lw=1, label="OpenCV 3-hop chain, frame 360")
    axes[1].set_ylim(0, None)
    axes[1].set_xlabel("interval (frames)"); axes[1].set_ylabel("accumulated error (px)"); axes[1].legend(fontsize=7)
    for ax in axes:
        ax.set_xticks(ev); ax.grid(alpha=0.3)
    fig.tight_layout()
    d = out_dir("E7")
    fig.savefig(d / "fig_interval.png", dpi=200)
    save_stats(d / "stats.json", stats)
    print("gt", gt_info, "opencv chain", stats["opencv_chain_error_px"])


E8_RENDER_PIXELS = 6e6       # both panoramas are rendered at one common scale, this many px at most


def in_front(H, shape):
    """True if all four corners of the frame map in front of the reference camera (w' > 0 with the
    sign fixed by the frame centre); otherwise part of the frame lies past 90 degrees."""
    from .chain import frame_corners
    h, w = shape[:2]
    s = np.sign((H @ [w / 2, h / 2, 1.0])[2])
    c = frame_corners(shape)
    return bool(np.all((s * H @ np.c_[c, np.ones(len(c))].T)[2] > 0))


@experiment("E8")
def e8_reference():
    """reference first vs middle: area stretch of the end frames, canvas size.

    One set of pairwise homographies, chained to frame 0 or to the middle frame. A frame "fits" if
    all its corners map in front of the reference camera; for the first-frame reference, frames
    are added from the reference outward until one does not fit or the canvas exceeds the limit
    of canvas_bounds. Both panoramas are then rendered at one common scale for the figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .chain import area_stretch, canvas_bounds, chain_homographies
    from .pipeline import PipelineConfig, pairwise_homographies

    colors, grays = load_frames(config.frames_dir(1))
    n = len(grays)
    results, _ = pairwise_homographies(grays, PipelineConfig())
    shape0 = grays[0].shape
    stats, built = {"refs": {}}, {}
    for name, ref in (("first", 0), ("middle", n // 2)):
        H_to_ref = chain_homographies([r.H for r in results], ref)
        H_to_ref = [H * np.sign((H @ [shape0[1] / 2, shape0[0] / 2, 1.0])[2]) for H in H_to_ref]
        order = sorted(range(n), key=lambda i: abs(i - ref))
        fitted, reason, canvas = [], None, None
        for i in order:
            if not in_front(H_to_ref[i], shape0):
                reason = f"frame {i} crosses 90 degrees"
                break
            try:
                T, cs = canvas_bounds([H_to_ref[k] for k in fitted + [i]], [shape0] * (len(fitted) + 1))
            except ValueError:
                reason = f"canvas limit exceeded at frame {i}"
                break
            fitted.append(i)
            canvas = (T, cs)
        stretch = [area_stretch(H, shape0) if in_front(H, shape0) else None for H in H_to_ref]
        fitted.sort()
        stats["refs"][name] = {"ref": ref, "frames_fitted": fitted, "stopped": reason,
                               "canvas_hw": list(canvas[1]), "canvas_mpx": canvas[1][0] * canvas[1][1] / 1e6,
                               "stretch": stretch,
                               "max_stretch_fitted": max(stretch[i] for i in fitted)}
        built[name] = (H_to_ref, fitted, canvas)

    scale = np.sqrt(E8_RENDER_PIXELS / max(v["canvas_mpx"] * 1e6 for v in stats["refs"].values()))
    S = np.diag([scale, scale, 1.0])
    panos = {}
    for name, (H_to_ref, fitted, (T, (h, w))) in built.items():
        shape = (int(np.ceil(h * scale)), int(np.ceil(w * scale)))
        H_c = [S @ T @ H_to_ref[i] for i in fitted]
        ref_pos = fitted.index(stats["refs"][name]["ref"])
        pano, mask = panorama_with_band([colors[i] for i in fitted], [grays[i] for i in fitted],
                                        config.BLEND_BAND * scale, (H_c, shape, ref_pos))
        panos[name] = pano
    stats["render_scale"] = float(scale)

    rows = []
    for name, label in (("first", "첫 프레임 (0)"), ("middle", "가운데 (7)")):
        r = stats["refs"][name]
        rows.append([label, f"{len(r['frames_fitted'])}/{n}", f"{r['canvas_hw'][1]}×{r['canvas_hw'][0]}",
                     r["canvas_mpx"], r["max_stretch_fitted"],
                     "–" if r["stopped"] is None else r["stopped"].replace("frame", "프레임").replace(
                         "crosses 90 degrees", "이 90°를 넘음").replace("프레임 ", "프레임 ").replace(" 이 90", "이 90").replace("canvas limit exceeded at", "캔버스 한도 초과:")])
    stats["table"] = {"columns": ["기준", "들어간 프레임", "캔버스 (가로×세로)", "캔버스 (Mpx)",
                                  "최대 면적 확대율", "멈춘 이유"], "rows": rows}

    widths = [panos["first"].shape[1], panos["middle"].shape[1]]
    heights = [panos["first"].shape[0], panos["middle"].shape[0]]
    fig = plt.figure(figsize=(12, 6.2))
    gs = fig.add_gridspec(3, 2, height_ratios=[heights[0], heights[1], 0.55 * heights[0]], width_ratios=[1, 0.0001])
    ax0 = fig.add_subplot(gs[0, 0]); ax1 = fig.add_subplot(gs[1, 0]); ax2 = fig.add_subplot(gs[2, 0])
    for ax, name in ((ax0, "first"), (ax1, "middle")):
        ax.imshow(np.clip(panos[name][:, :, ::-1], 0, 1))
        ax.set_xlim(0, max(widths)); ax.set_ylim(max(heights[0], heights[1]) if ax is ax0 else heights[1], 0)
        r = stats["refs"][name]
        ax.set_title(f"reference = frame {r['ref']}: {len(r['frames_fitted'])} of {n} frames, "
                     f"canvas {r['canvas_hw'][1]} x {r['canvas_hw'][0]} px", fontsize=9)
        ax.set_axis_off()
    for name, mk in (("first", "o-"), ("middle", "s-")):
        st = stats["refs"][name]["stretch"]
        xs = [i for i in range(n) if st[i] is not None]
        ax2.plot(xs, [st[i] for i in xs], mk, label=f"reference {stats['refs'][name]['ref']}", ms=4)
    ax2.set_yscale("log"); ax2.set_xlabel("frame"); ax2.set_ylabel("area stretch")
    ax2.set_xticks(range(n)); ax2.grid(alpha=0.3, which="both"); ax2.legend(fontsize=8)
    fig.tight_layout()
    d = out_dir("E8")
    fig.savefig(d / "fig_reference.png", dpi=170)
    save_stats(d / "stats.json", stats)
    for r in rows:
        print(r)
    print({k: [None if x is None else round(x, 2) for x in v["stretch"]] for k, v in stats["refs"].items()})


E9_NEAR = (3.0, 30.0)         # px: residual band of "nearly consistent" matches (parallax candidates)
E9_GRID = (8, 4)              # cells (x, y) for the spatial coverage of inliers
E9_SHIFT = 300                # px: search range for the misalignment of the two warped frames


def coverage(xy, shape, grid=E9_GRID):
    """Fraction of grid cells of the frame that hold at least one point."""
    h, w = shape[:2]
    cx = np.clip((xy[:, 0] / w * grid[0]).astype(int), 0, grid[0] - 1)
    cy = np.clip((xy[:, 1] / h * grid[1]).astype(int), 0, grid[1] - 1)
    return len(set(zip(cx.tolist(), cy.tolist()))) / (grid[0] * grid[1])


def residual_classes(src, dst, seed):
    """RANSAC H, then each match is an inlier (< tau), nearly consistent (E9_NEAR) or gross."""
    from .chain import map_points
    from .homography import ransac
    r = ransac(src, dst, n_iter=config.RANSAC["n_iter"], tau=config.RANSAC["tau"], seed=seed)
    res = np.linalg.norm(map_points(r.H, src) - dst, axis=1)
    return r, res, {"inlier": r.inliers, "near": (~r.inliers) & (res < E9_NEAR[1]), "gross": res >= E9_NEAR[1]}


def best_shift(a, b, valid, rng=E9_SHIFT, coarse=4):
    """Integer shift (dx, dy) of b that best matches a over `valid` (mean squared difference):
    coarse grid search over +-rng px, then +-coarse px around the best at 1 px. Also returns
    whether the best shift lies on the border of the search range (then it is only a lower bound)."""
    ys, xs = np.nonzero(valid)
    h, w = a.shape

    def err(dx, dy):
        y2, x2 = ys + dy, xs + dx
        ok = (y2 >= 0) & (y2 < h) & (x2 >= 0) & (x2 < w)
        if ok.mean() < 0.9:
            return np.inf
        return float(np.mean((a[ys[ok], xs[ok]] - b[y2[ok], x2[ok]]) ** 2))
    cands = [(err(dx, dy), dx, dy) for dy in range(-rng, rng + 1, coarse) for dx in range(-rng, rng + 1, coarse)]
    _, bx, by = min(cands)
    _, bx, by = min((err(dx, dy), dx, dy) for dy in range(by - coarse, by + coarse + 1)
                    for dx in range(bx - coarse, bx + coarse + 1))
    return bx, by, bool(max(abs(bx), abs(by)) >= rng - coarse)


@experiment("E9")
def e9_parallax():
    """the same pipeline on Set 2: where and how it breaks.

    Per pair: residuals of all ratio-test matches to the RANSAC homography, split into inliers
    (< tau), nearly consistent (tau..30 px: a different depth, i.e. parallax candidates) and gross
    mismatches; spatial coverage of the inliers (share of 8 x 4 frame cells). The same on Set 1 for
    contrast. Misalignment where the panorama breaks: both frames are warped to the canvas and the
    shift that best aligns them is searched in the E6 crop around the chair and, as a control, in
    a window around the inliers (background)."""
    import json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from .chain import map_points
    from .io_utils import load_color
    from .warp import warp_inverse

    stats = {"near_band_px": list(E9_NEAR), "sets": {}}
    keep = {}
    for set_id in (2, 1):
        colors, grays = load_frames(config.frames_dir(set_id))
        F = final_features(grays)
        pairs = []
        for i in range(len(grays) - 1):
            (xa, da), (xb, db) = F[i], F[i + 1]
            m = match_ratio(da, db, config.RATIO)
            src, dst = xa[m[:, 0]], xb[m[:, 1]]
            r, res, cls = residual_classes(src, dst, config.SEED + i)
            near = res[cls["near"]]
            pairs.append({"pair": f"{i}-{i + 1}", "matches": len(src),
                          **{f"{k}_ratio": float(v.mean()) for k, v in cls.items()},
                          "inlier_coverage": coverage(src[cls["inlier"]], grays[i].shape),
                          "near_median_px": float(np.median(near)) if len(near) else None})
            if set_id == 2:
                keep[i] = (colors[i], colors[i + 1], src, dst, cls)
        stats["sets"][str(set_id)] = pairs

    # misalignment of the two warped frames around the chair (E6 crop) and around the inliers
    colors, grays = load_frames(config.frames_dir(2))
    H_c, shape, ref = panorama_geometry(grays)
    e6 = json.loads((RESULTS / "E6" / "stats.json").read_text())["sets"]["2"]
    x0, y0, cw, ch = e6["crop_xywh"]
    f = e6["crop_step_frame"]
    g = {k: warp_inverse(grays[k], H_c[k], shape, "bilinear") for k in (f, ref)}
    both = g[f][1] & g[ref][1]
    win = np.zeros(shape, bool)
    win[y0:y0 + ch, x0:x0 + cw] = True
    sh_chair = best_shift(g[ref][0], g[f][0], win & both)
    pa = keep[min(f, ref)]
    pts = map_points(H_c[min(f, ref)], pa[2][pa[4]["inlier"]])
    cy, cx = (int(v) for v in np.median(pts, 0)[::-1])
    win2 = np.zeros(shape, bool)
    win2[max(cy - ch // 2, 0):cy + ch // 2, max(cx - cw // 2, 0):cx + cw // 2] = True
    sh_bg = best_shift(g[ref][0], g[f][0], win2 & both)
    stats["misalignment_px"] = {"frames": [f, ref], "chair_window": [x0, y0, cw, ch],
                                "chair_shift": list(sh_chair[:2]), "chair_px": float(np.hypot(*sh_chair[:2])),
                                "chair_at_search_border": sh_chair[2],
                                "background_window": [cx - cw // 2, cy - ch // 2, cw, ch],
                                "background_shift": list(sh_bg[:2]), "background_px": float(np.hypot(*sh_bg[:2]))}

    def row(label, ps):
        med = lambda k: float(np.median([p[k] for p in ps if p[k] is not None]))
        return [label, int(med("matches")), med("inlier_ratio"), med("near_ratio"), med("gross_ratio"),
                med("inlier_coverage"), med("near_median_px")]
    rows = [row(f"Set 2 쌍 {p['pair']}", [p]) for p in stats["sets"]["2"]]
    rows.append(row("Set 1 (13쌍 중앙값)", stats["sets"]["1"]))
    stats["table"] = {"columns": ["", "매칭", "inlier (< 3 px)", "근접 (3–30 px)", "오매칭 (≥ 30 px)",
                                  "inlier 분포 (칸 비율)", "근접 잔차 중앙값 (px)"], "rows": rows}

    i = min(f, ref)
    ca, cb, src, dst, cls = keep[i]
    pano = load_color(RESULTS / "panorama" / "set2.jpg").astype(np.float32) / 255
    fig = plt.figure(figsize=(12, 3.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[2 * ca.shape[1] / ca.shape[0], cw / ch])
    ax = fig.add_subplot(gs[0])
    w = ca.shape[1]
    ax.imshow(np.clip(np.hstack([ca, cb])[:, :, ::-1], 0, 1))
    for key, col, lab in (("gross", "red", "gross >= 30 px"), ("inlier", "lime", "inlier < 3 px"),
                          ("near", "deepskyblue", "near 3-30 px")):
        sel = cls[key]
        seg = [[src[k], dst[k] + [w, 0]] for k in np.nonzero(sel)[0]]
        ax.add_collection(LineCollection(seg, colors=col, linewidths=0.6, alpha=0.85, label=f"{lab} ({sel.sum()})"))
    ax.legend(fontsize=7, loc="lower left")
    ax.set_axis_off()
    ax.set_title(f"Set 2 pair {i}-{i + 1}: residual to the RANSAC homography", fontsize=9)
    ax2 = fig.add_subplot(gs[1])
    ax2.imshow(pano[y0:y0 + ch, x0:x0 + cw, ::-1])
    ax2.set_axis_off()
    ax2.set_title(f"chair: frames off by {stats['misalignment_px']['chair_px']:.0f} px", fontsize=9)
    fig.tight_layout()
    d = out_dir("E9")
    fig.savefig(d / "fig_parallax.png", dpi=170)
    save_stats(d / "stats.json", stats)
    for r in rows:
        print(r)
    print(stats["misalignment_px"])
