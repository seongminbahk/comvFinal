# Panorama from a smartphone video — Computer Vision Term Project (2026-2)

Key-point detection (Harris, SIFT), SIFT description, ratio-test matching, DLT + RANSAC,
chaining, warping and α-blending, implemented in NumPy. Libraries are used only for image/video
I/O, colour conversion, drawing and `numpy.linalg`; OpenCV's step-level functions appear only to
cross-check results.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python tools/test_pairs.py      # self-check of the provided scoring script
.venv/bin/python -m pytest                # contract tests (stubs are skipped until implemented)
```

## Data

Original videos: <cloud-storage link> (too large for GitHub)

```bash
# Set 1 — main input (check points are marked on this extraction)
python tools/extract_frames.py data/set1/IMG_8174.MOV --every 30 -o data/set1/every30
# Set 1 — other intervals for E7 (each in its own folder: a run clears its output folder)
for n in 05 15 60; do python tools/extract_frames.py data/set1/IMG_8174.MOV --every $((10#$n)) -o data/set1/every$n; done
# Set 2 — walking sideways
python tools/extract_frames.py data/set2/IMG_8175.MOV --set 2 -o data/set2/frames
# Check points, marked by hand on the main extraction
python tools/pick_checkpoints.py data/set1/every30          # -> data/set1/checkpoints.json
```

```
data/set1/every30/   frame_*.jpg, manifest.csv, summary.json   (main)
data/set1/every05|15|60/
data/set1/checkpoints.json   {"0-1": [[x, y, x', y'], ...], ...}
data/set2/frames/
```

## Run

| Command | Output |
|---|---|
| `python run.py --panorama` | `results/panorama/set1.jpg`, `set1_stats.json` |
| `python run.py --panorama --set 2` | `results/panorama/set2.jpg` |
| `python run.py --exp E1a` … `--exp E9` | `results/<exp>/stats.json` and figures |
| `python run.py --exp all` | every experiment |

| Exp | Compares |
|---|---|
| E1a | Harris (fixed scale) vs SIFT detector: adjacent frames, 1.5/2/3× downscaled copies |
| E1b | SIFT descriptor improvements, added one at a time and removed one at a time |
| E2 | ratio test off / 0.6 / 0.75 / 0.9 |
| E3 | 4-point model vs refit on inliers × with/without normalisation (check points) |
| E4 | RANSAC 20/100/500 iterations × τ = 1/3/10 px, 10 runs |
| E5 | forward vs inverse warping × nearest vs bilinear (holes) |
| E6 | blending band 0/10/50/200 px / whole overlap |
| E7 | frame interval 5/15/30/60 |
| E8 | reference frame first vs middle |
| E9 | Set 2 (parallax) |

## Report

```bash
brew install typst                 # once
python report/build.py             # -> report/report.pdf, prints page count and TODOs left
```

`report/report.typ` (Korean) reads every number from `results/*/stats.json` through
`report/generated/data.json`; the work log and the AI-use table come from `LOG.md` and `AI_USE.md`.

## Code

| Step | Function |
|---|---|
| Detection | `src/detect.py`: `harris`, `sift_detect` |
| Description | `src/describe.py`: `sift_describe` (`DescriptorOptions` flags for E1b) |
| Matching | `src/match.py`: `match_ratio` |
| Homography | `src/homography.py`: `dlt`, `normalize_points`, `ransac` |
| Chaining | `src/chain.py`: `chain_homographies`, `canvas_bounds` |
| Warping | `src/warp.py`: `warp_inverse`, `warp_forward` |
| Blending | `src/blend.py`: `alpha_map`, `blend_pair` |
| Pipeline | `src/pipeline.py`: `build_panorama` |
| Experiments | `src/experiments.py` |

`tools/extract_frames.py` and `tools/test_pairs.py` are provided with the assignment.

## Capture settings

| | Set 1 | Set 2 |
|---|---|---|
| Phone | | |
| Resolution / fps | | |
| Video stabilisation | | |
| Exposure / focus lock | | |
