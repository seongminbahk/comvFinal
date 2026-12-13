import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from tools.check_checkpoints import validate  # noqa: E402
from tools.pick_checkpoints import zoom  # noqa: E402


def make_ax():
    fig, ax = plt.subplots()
    ax.imshow(np.zeros((100, 200)))
    return ax, (ax.get_xlim(), ax.get_ylim())


def test_zoom_in_keeps_point_fixed():
    ax, full = make_ax()
    zoom(ax, 50.0, 30.0, 2.0, full)
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    assert np.isclose(x1 - x0, 100.0) and np.isclose(abs(y1 - y0), 50.0)
    # the point under the cursor stays at the same relative position in the view
    assert np.isclose((50 - x0) / (x1 - x0), (50 + 0.5) / 200)


def test_zoom_out_stops_at_full_view_and_reset():
    ax, full = make_ax()
    zoom(ax, 50.0, 30.0, 4.0, full)
    zoom(ax, 50.0, 30.0, 0.1, full)
    assert ax.get_xlim() == full[0] and ax.get_ylim() == full[1]
    zoom(ax, 10.0, 10.0, 3.0, full)
    zoom(ax, 0, 0, None, full)
    assert ax.get_xlim() == full[0]


def test_validate_checkpoints():
    good = {"0-1": [[10, 10, 5, 10]] * 5, "1-2": [[10, 10, 5, 10]] * 5}
    assert validate(good, 3, (100, 200)) == []
    bad = {"0-1": [[10, 10, 5, 10]] * 4, "2-3": [[10, 10, 500, 10]] * 5}
    probs = validate(bad, 3, (100, 200))
    assert "missing pair 1-2" in probs
    assert "unexpected pair 2-3" in probs
    assert "0-1: 4 points instead of 5" in probs
    assert "2-3: point outside the frame" in probs
