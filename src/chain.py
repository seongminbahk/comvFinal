"""Step 5 — chaining pairwise homographies into one reference frame, and the canvas."""
import numpy as np


def chain_homographies(pair_H: list[np.ndarray], ref: int) -> list[np.ndarray]:
    """pair_H[i] maps frame i to frame i+1 (len = n_frames - 1).
    Returns H_to_ref[i] mapping frame i into frame `ref` (identity at ref):
    frames left of ref use products of pair_H, frames right of ref use products of their inverses."""
    raise NotImplementedError


def canvas_bounds(H_to_ref: list[np.ndarray], shapes: list[tuple[int, int]]
                  ) -> tuple[np.ndarray, tuple[int, int]]:
    """Maps the four corners of every frame; returns (T, (height, width)) where T is the
    translation that moves the reference coordinates onto a canvas starting at (0, 0)."""
    raise NotImplementedError


def area_stretch(H: np.ndarray, shape: tuple[int, int]) -> float:
    """Area of the warped frame divided by its original area (E8)."""
    raise NotImplementedError
