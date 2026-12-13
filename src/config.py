"""Paths and default parameters shared by the pipeline and the experiments.

Change a value here only if it should change for every experiment; per-experiment
settings belong in src/experiments.py so that each row of a table differs in one thing.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
CACHE = ROOT / ".cache"

# Main extraction of Set 1: frames saved by `tools/extract_frames.py --every MAIN_EVERY`.
# The check points (checkpoints.json) are keyed by the frame numbers of THIS extraction.
MAIN_EVERY = 30
E7_INTERVALS = (5, 15, 30, 60)


def frames_dir(set_id: int, every: int | None = MAIN_EVERY) -> Path:
    """data/set<id>/every<NN>/ for Set 1, data/set2/frames/ for Set 2."""
    if set_id == 2 or every is None:
        return DATA / f"set{set_id}" / "frames"
    return DATA / f"set{set_id}" / f"every{every:02d}"


def checkpoints_path(set_id: int = 1) -> Path:
    return DATA / f"set{set_id}" / "checkpoints.json"


# Default parameters (the values the final panorama uses)
SEED = 0
HARRIS = dict(sigma=1.5, k=0.04, rel_threshold=0.001, nms_radius=5, max_points=2000)
SIFT = dict(n_octaves=4, n_scales=3, sigma0=1.6, contrast_threshold=0.01)
RATIO = 0.75
RANSAC = dict(n_iter=500, tau=3.0)
BLEND_BAND = 50
