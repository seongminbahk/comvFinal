# Panorama from a smartphone video — Computer Vision Term Project (2026-2)

A panorama built from an iPhone video with a pipeline written in NumPy:

- key-point detection (Harris, SIFT)
- SIFT description
- ratio-test matching
- DLT + RANSAC
- chaining
- warping
- α-blending

Libraries are used only for image and video I/O, colour conversion, drawing and `numpy.linalg`.
OpenCV's step-level functions (`findHomography`, `warpPerspective`, its SIFT) appear only to
cross-check results, as the assignment allows.

![Set 1 panorama](results/panorama/set1.jpg)

The report is [`report/report.pdf`](report/report.pdf) (Korean, 10 pages).

## Setup

Python 3.12.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest                # 39 tests: geometry, features, warping, blending, tools
.venv/bin/python tools/test_pairs.py      # self-check of the provided scoring script
```

Run every command below from the repository root with the virtual environment's Python
(`.venv/bin/python`, or `python` after `source .venv/bin/activate`).

## Data

Original videos are in the repository: `data/set1/IMG_8174.MOV` (42 MB) and
`data/set2/IMG_8175.MOV` (36 MB). Other takes are kept locally for comparison only.

| | Video | Content | `extract_frames.py` check |
|---|---|---|---|
| Set 1 | `IMG_8174.MOV`, 4K 30 fps, 13.6 s | rotation in a room, about 65° | pan speed median 4.9 °/s, top 10% 8.8 °/s, no warnings |
| Set 2 | `IMG_8175.MOV`, 4K 30 fps, 12 s | walking sideways, chair within 1 m | 3 frames at overlap 0.6 |

Everything derived from the videos is in the repository, so the experiments run without them:

```
data/set1/every30/            main extraction: 14 frames, manifest.csv, summary.json
data/set1/every05|15|60/      other intervals for E7 (82 / 28 / 7 frames)
data/set1/checkpoints.json    hand-marked check points, 5 per adjacent pair (13 pairs)
data/set2/frames/             Set 2: 3 frames, summary.json
```

To extract the frames again:

```bash
python tools/extract_frames.py data/set1/IMG_8174.MOV --every 30 -o data/set1/every30
for n in 05 15 60; do   # each interval in its own folder: a run clears its output folder
  python tools/extract_frames.py data/set1/IMG_8174.MOV --every $((10#$n)) -o data/set1/every$n
done
python tools/extract_frames.py data/set2/IMG_8175.MOV --set 2 -o data/set2/frames
```

The check points are in the format the assignment asks for: `{"0-1": [[x, y, x', y'], ...], ...}`.

- `tools/pick_checkpoints.py data/set1/every30` marks them by clicking, with keyboard and
  trackpad zoom.
- `tools/check_checkpoints.py data/set1/every30` compares them with OpenCV's homography.
  The final set agrees to a median of 0.91 px (`results/checkpoints/check_v3.json`).
  The earlier, unzoomed set is kept in `data/set1/checkpoints_v1_unzoomed.json`.

## Run

Each experiment is reproduced by one command-line flag and writes `results/<exp>/stats.json`
(every number in the report) and its figure.

| Command | Output |
|---|---|
| `python run.py --panorama` | `results/panorama/set1.jpg`, `set1_stats.json` |
| `python run.py --panorama --set 2` | `results/panorama/set2.jpg`, `set2_stats.json` |
| `python run.py --exp E1a` … `--exp E9` | `results/<exp>/` |
| `python run.py --exp all` | every experiment, in order |

Run E6 before E9: E9 reuses the crop that E6 chose around the chair.

## Experiments and results

The defaults are:

- main extraction (every 30 frames)
- SIFT with the final descriptor from E1b
- ratio 0.75
- RANSAC 500 iterations, τ = 3 px
- normalised DLT refitted on the inliers
- inverse bilinear warping
- 50 px blending band
- middle reference frame

Ground truth:

- **Downscaled and rotated copies:** scored with `test_pairs.py`.
- **Adjacent pairs (E1a, E1b, E2):** OpenCV's homography, a cross-check only. It agrees with the
  check points to 0.91 px and, unlike a homography fitted to five points, holds over the whole frame.
- **E3:** the hand-marked check points.

| Exp | Compares | Main finding | Figure |
|---|---|---|---|
| E1a | Harris (fixed scale) vs SIFT detector | Harris is more precise on adjacent frames (0.89 vs 0.69); the lecture descriptor works on 2× copies only | `fig_scale.png` |
| E1b | SIFT descriptor improvements, added and removed one at a time | 5 of 8 kept: correct matches on the copies 919 → 1984, mean precision 0.52 → 0.75 | `fig_ablation.png` |
| E2 | ratio off / 0.6 / 0.75 / 0.9 | inlier ratio 0.52 → 0.87; final error 1.1–1.3 px for every ratio, so the gain is in RANSAC iterations | `fig_ratio.png` |
| E3 | 4-point model vs refit × normalisation | normalised refit is best (1.11 px); normalisation matters for the refit, not for 4 points | `fig_reproj.png` |
| E4 | 20/100/500 iterations × τ = 1/3/10 px, 10 runs | τ = 3 is best; a hard pair (w = 0.34) fails 7/10 times at 20 iterations | `fig_heatmap.png` |
| E5 | forward vs inverse × nearest vs bilinear | forward nearest leaves up to 72% holes; inverse leaves none | `fig_holes.png` |
| E6 | blending band 0/10/50/200 px / whole overlap | 50 px for Set 1; for Set 2 no band hides the chair's parallax | `fig_bands.png` |
| E7 | frame interval 5/15/30/60 | fewer inliers at wider intervals; end error 4–7.5 px regardless of chain length | `fig_interval.png` |
| E8 | reference frame first vs middle | the first frame as reference sends frame 10 past 90°: only 10 of 14 frames fit | `fig_reference.png` |
| E9 | Set 2 (parallax) | inliers lie on the far wall only; the chair is off by about 145 px | `fig_parallax.png` |

## Code

One function per step:

| Step | Function |
|---|---|
| Detection | `src/detect.py`: `harris`, `sift_detect` |
| Description | `src/describe.py`: `sift_describe` (`DescriptorOptions` flags for E1b, `FINAL` = chosen set) |
| Matching | `src/match.py`: `match_ratio` |
| Homography | `src/homography.py`: `normalize_points`, `dlt`, `ransac` |
| Chaining | `src/chain.py`: `chain_homographies`, `canvas_bounds` |
| Warping | `src/warp.py`: `warp_inverse`, `warp_forward` |
| Blending | `src/blend.py`: `alpha_map`, `blend_pair` |
| Pipeline | `src/pipeline.py`: `build_panorama` |
| Experiments | `src/experiments.py`: one function per experiment (`e1a_detector` … `e9_parallax`) |

Settings are in `src/config.py`.

Other folders:

- `tools/`: `extract_frames.py` and `test_pairs.py` are provided with the assignment
  (unchanged); the check-point tools are ours.
- `tests/`: the tests.

Improvements beyond the lecture, with sources:

- **SIFT descriptor:** Lowe, *Distinctive Image Features from Scale-Invariant Keypoints*, IJCV 2004.
- **Coordinate normalisation:** Hartley, *In Defense of the Eight-Point Algorithm*, TPAMI 1997.
- **Refit on inliers:** Hartley and Zisserman, *Multiple View Geometry*, 2nd ed.

No code was copied from other projects.

## Report

```bash
brew install typst                 # once
python report/build.py             # -> report/report.pdf; prints the page count and TODOs left
```

`report/report.typ` reads every number from `results/*/stats.json` through
`report/generated/data.json`, so the report changes only when the statistics do.

- **Work log:** the report shows the summary in `report/log.md`; the full, dated log is
  [`LOG.md`](LOG.md).
- **Generative AI use:** recorded in [`AI_USE.md`](AI_USE.md).

## Capture settings

| | Set 1 | Set 2 |
|---|---|---|
| Phone | iPhone 13 mini, main (1×) lens, landscape | same |
| Resolution / fps | 3840×2160 / 30 | 3840×2160 / 30 |
| Video stabilisation | standard on (enhanced off) | same |
| Exposure / focus lock | AE/AF lock (long press) | same |
