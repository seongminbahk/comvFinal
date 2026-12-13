"""Image I/O, colour conversion and JSON helpers (the only places allowed to use cv2)."""
import json
from pathlib import Path

import cv2
import numpy as np


def list_frames(folder: Path) -> list[Path]:
    """frame_000.jpg, frame_001.jpg, ... in order."""
    files = sorted(Path(folder).glob("frame_*.jpg")) + sorted(Path(folder).glob("frame_*.png"))
    if not files:
        raise FileNotFoundError(f"No frame_*.jpg/png in {folder}. Run tools/extract_frames.py first.")
    return sorted(files)


def load_color(path: Path) -> np.ndarray:
    """BGR uint8 image."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img


def to_gray(img: np.ndarray) -> np.ndarray:
    """float64 grey image in [0, 1]."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img.astype(np.float64) / 255.0


def load_frames(folder: Path) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """(colour frames as float64 BGR in [0, 1], grey frames)."""
    colors, grays = [], []
    for f in list_frames(folder):
        c = load_color(f)
        colors.append(c.astype(np.float64) / 255.0)
        grays.append(to_gray(c))
    return colors, grays


def save_image(path: Path, img: np.ndarray) -> None:
    """Saves a float image in [0, 1] or a uint8 image."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if img.dtype != np.uint8:
        img = np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
    cv2.imwrite(str(path), img)


def load_summary(folder: Path) -> dict:
    with open(Path(folder) / "summary.json") as f:
        return json.load(f)


def load_checkpoints(path: Path) -> dict[tuple[int, int], np.ndarray]:
    """{"0-1": [[x, y, x', y'], ...]} -> {(0, 1): (5, 4) array}."""
    with open(path) as f:
        raw = json.load(f)
    out = {}
    for key, pts in raw.items():
        i, j = (int(s) for s in key.split("-"))
        arr = np.asarray(pts, dtype=np.float64).reshape(-1, 4)
        out[(i, j)] = arr
    return out


def save_stats(path: Path, stats: dict) -> None:
    """Writes the statistics of an experiment; every number in the report comes from one of these."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    with open(path, "w") as f:
        json.dump(stats, f, indent=2, default=default)
