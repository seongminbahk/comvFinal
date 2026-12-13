#!/usr/bin/env python3
"""Mark check points by hand for each adjacent pair of extracted frames.

  python tools/pick_checkpoints.py data/set1/every30                       # missing pairs
  python tools/pick_checkpoints.py data/set1/every30 --pairs 3-4 10-11     # redo some pairs

The two frames are shown side by side. Click a point in the LEFT frame, then the same physical
spot in the RIGHT frame; repeat until there are --n pairs of points (default 5), spread over the
whole overlap (top, bottom, left, right). Zoom in before every click: pick sharp corners only.

  zoom          : + or = (in), - (out), 0 (reset) at the mouse position,
                  or two-finger scroll on a trackpad / mouse wheel
  u / backspace : undo the last click
  enter         : save this pair (only when --n points are complete) and go to the next
  s             : skip this pair
  q             : quit (pairs saved with enter are kept)

The points are chosen by you, not from your matches, so they do not depend on the algorithm.
matplotlib's imshow puts pixel centres at integer coordinates, the same convention as test_pairs.py.
Output: {"0-1": [[x, y, x', y'], ...], ...}, (x, y) in frame_000 and (x', y') in frame_001.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.io_utils import list_frames, load_color  # noqa: E402

ZOOM_STEP = 1.6
HELP = "+/-/0 or scroll: zoom   u: undo   enter: save   s: skip   q: quit"

# matplotlib's own shortcuts (s = save figure, q = close, o = zoom mode, ...) would fire as well
for _k in [k for k in plt.rcParams if k.startswith("keymap.")]:
    plt.rcParams[_k] = []


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("frames", type=Path, help="folder with frame_000.jpg ...")
    p.add_argument("-o", "--out", type=Path, default=None,
                   help="output JSON (default: checkpoints.json in the parent of the frames folder)")
    p.add_argument("--n", type=int, default=5, help="points per pair")
    p.add_argument("--pairs", nargs="*", default=None, help="pairs to (re)do, e.g. 0-1 3-4 (default: missing ones)")
    return p.parse_args()


def zoom(ax, x, y, factor, full):
    """Scales the view of `ax` by `factor` (> 1 zooms in) keeping (x, y) under the cursor."""
    if factor is None:
        ax.set_xlim(full[0]); ax.set_ylim(full[1])
        return
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    nx0, nx1 = x - (x - x0) / factor, x + (x1 - x) / factor
    ny0, ny1 = y - (y - y0) / factor, y + (y1 - y) / factor
    if abs(nx1 - nx0) >= abs(full[0][1] - full[0][0]):              # do not zoom out past the image
        ax.set_xlim(full[0]); ax.set_ylim(full[1])
    else:
        ax.set_xlim(nx0, nx1); ax.set_ylim(ny0, ny1)


def pick_pair(img_a, img_b, title, n):
    """Returns (n, 4) array, None if skipped, or 'quit'."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.8))
    full = {}
    for ax, im, name in ((ax1, img_a, "first (x, y)"), (ax2, img_b, "second (x', y')")):
        ax.imshow(im[:, :, ::-1], interpolation="nearest")
        ax.set_title(name)
        full[ax] = (ax.get_xlim(), ax.get_ylim())
    state = {"pts": [], "half": None, "artists": [], "result": None}

    def status():
        msg = f"{title}   {len(state['pts'])}/{n} points"
        if state["half"] is not None:
            msg += "   (now click the same spot on the RIGHT)"
        fig.suptitle(msg + "\n" + HELP, fontsize=10)
        fig.canvas.draw_idle()

    def mark(ax, x, y, k):
        state["artists"].append(ax.plot(x, y, "+", color="red", ms=18, mew=1)[0])
        state["artists"].append(ax.text(x, y, f" {k}", color="yellow", fontsize=11, va="bottom"))

    def on_click(ev):
        if fig.canvas.toolbar is not None and getattr(fig.canvas.toolbar, "mode", ""):
            return                                          # toolbar zoom/pan active
        if ev.button != 1 or ev.xdata is None:
            return
        k = len(state["pts"]) + 1
        if state["half"] is None and ev.inaxes is ax1 and len(state["pts"]) < n:
            state["half"] = (ev.xdata, ev.ydata)
            mark(ax1, ev.xdata, ev.ydata, k)
        elif state["half"] is not None and ev.inaxes is ax2:
            x, y = state["half"]
            state["pts"].append([x, y, ev.xdata, ev.ydata])
            state["half"] = None
            mark(ax2, ev.xdata, ev.ydata, k)
        status()

    def on_scroll(ev):
        if ev.inaxes in full and ev.xdata is not None:
            zoom(ev.inaxes, ev.xdata, ev.ydata, ZOOM_STEP ** 0.5 if ev.button == "up" else ZOOM_STEP ** -0.5,
                 full[ev.inaxes])
            fig.canvas.draw_idle()

    def on_key(ev):
        if ev.key in ("+", "=", "-", "0"):
            ax = ev.inaxes
            if ax not in full:
                return
            if ev.key == "0":
                zoom(ax, 0, 0, None, full[ax])
            elif ev.xdata is not None:
                zoom(ax, ev.xdata, ev.ydata, ZOOM_STEP if ev.key in ("+", "=") else 1 / ZOOM_STEP, full[ax])
            fig.canvas.draw_idle()
        elif ev.key in ("u", "backspace"):
            if state["half"] is not None:
                state["half"] = None
            elif state["pts"]:
                state["pts"].pop()
                for _ in range(2):
                    state["artists"].pop().remove()
            else:
                return
            for _ in range(2):
                state["artists"].pop().remove()
            status()
        elif ev.key == "enter" and len(state["pts"]) == n:
            state["result"] = np.array(state["pts"])
            plt.close(fig)
        elif ev.key == "s":
            plt.close(fig)
        elif ev.key == "q":
            state["result"] = "quit"
            plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("scroll_event", on_scroll)
    fig.canvas.mpl_connect("key_press_event", on_key)
    status()
    plt.tight_layout()
    plt.show()
    return state["result"]


def main():
    a = parse_args()
    out = a.out or a.frames.parent / "checkpoints.json"
    data = json.loads(out.read_text()) if out.exists() else {}
    files = list_frames(a.frames)
    all_pairs = [f"{i}-{i + 1}" for i in range(len(files) - 1)]
    todo = a.pairs if a.pairs else [k for k in all_pairs if k not in data]
    for idx, key in enumerate(todo):
        i, j = (int(s) for s in key.split("-"))
        res = pick_pair(load_color(files[i]), load_color(files[j]),
                        f"[{idx + 1}/{len(todo)}] pair {key}: {files[i].name} -> {files[j].name}", a.n)
        if isinstance(res, str):
            break
        if res is not None:
            data[key] = [[round(float(v), 2) for v in row] for row in res]
            out.write_text(json.dumps(dict(sorted(data.items(), key=lambda kv: int(kv[0].split('-')[0]))),
                                      indent=1))
            print(f"{key}: saved {len(res)} points -> {out}")
    missing = [k for k in all_pairs if k not in data]
    print(f"{len(all_pairs) - len(missing)}/{len(all_pairs)} pairs done" + (f", missing: {missing}" if missing else ""))


if __name__ == "__main__":
    main()
