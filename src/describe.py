"""Step 2 — the SIFT descriptor.

Lecture version (baseline): dominant orientation from a 36-bin gradient histogram, a 16x16 window
turned to that orientation, 4x4 cells of 8-bin histograms (128-D), normalised to unit length.

Each improvement for E1b is a flag in DescriptorOptions, all off in BASELINE, so that
"add one at a time" and "remove each from the final version" are just different option sets.
Cite the source of every improvement in the report (e.g. Lowe, IJCV 2004, section number).
"""
from dataclasses import dataclass, replace

import numpy as np

from .detect import Keypoints


@dataclass(frozen=True)
class DescriptorOptions:
    scale_window: bool = False         # window size proportional to the key-point sigma
    gaussian_weight: bool = False      # Gaussian weighting of magnitudes over the window
    multi_orientation: bool = False    # extra key-point for every peak above 80% of the maximum
    orientation_interp: bool = False   # parabola fit of the orientation peak
    trilinear: bool = False            # trilinear interpolation into (cell x, cell y, angle) bins
    clip: float | None = None          # clip at 0.2, then renormalise (illumination)
    # Add the flags you try here, including those that did not help.


BASELINE = DescriptorOptions()
FINAL = DescriptorOptions()            # fill in after E1b


def with_option(opts: DescriptorOptions, **changes) -> DescriptorOptions:
    return replace(opts, **changes)


def dominant_orientations(gray: np.ndarray, kps: Keypoints, opts: DescriptorOptions = BASELINE
                          ) -> tuple[Keypoints, np.ndarray]:
    """36-bin histogram of gradient orientation around each key-point.
    Returns the key-points (repeated when multi_orientation keeps several peaks) and their angles in radians."""
    raise NotImplementedError


def sift_describe(gray: np.ndarray, kps: Keypoints, opts: DescriptorOptions = BASELINE
                  ) -> tuple[np.ndarray, np.ndarray]:
    """(xy (M, 2), descriptors (M, 128) float32 of unit length).

    M may differ from len(kps): points too close to the border are dropped and
    multi_orientation may add points. xy is returned so that matches index into it.
    """
    raise NotImplementedError
