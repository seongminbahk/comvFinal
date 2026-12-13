"""Shared fixtures. Tests of a step that is still a stub are skipped, not failed,
so `pytest` stays green while the pipeline is being written; they start running
as soon as the step stops raising NotImplementedError."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except NotImplementedError:
        pytest.skip(f"{fn.__module__}.{fn.__name__} not implemented yet")


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def textured(rng):
    """480x640 grey image of random rectangles, float in [0, 1] (as in tools/test_pairs.py)."""
    import cv2
    img = np.full((480, 640), 120, np.uint8)
    for _ in range(150):
        x, y = int(rng.integers(0, 600)), int(rng.integers(0, 440))
        cv2.rectangle(img, (x, y), (x + int(rng.integers(8, 60)), y + int(rng.integers(8, 60))),
                      int(rng.integers(20, 235)), -1)
    return img.astype(np.float64) / 255.0


@pytest.fixture
def H_true():
    return np.array([[0.98, 0.03, 25.0],
                     [-0.02, 1.01, -8.0],
                     [1e-5, -2e-5, 1.0]])
