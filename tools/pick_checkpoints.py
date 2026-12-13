#!/usr/bin/env python3
"""Mark check points by hand for each adjacent pair of extracted frames.

  python tools/pick_checkpoints.py data/set1/every30                 # -> data/set1/checkpoints.json
  python tools/pick_checkpoints.py data/set1/every30 --pairs 3-4     # redo one pair

The two frames are shown side by side. Click a point in the LEFT frame, then the same physical
spot in the RIGHT frame; repeat until there are --n pairs of points (default 5), spread over the
overlap. Use the toolbar's zoom to place points precisely (clicks are ignored while zoom/pan is on).

  u / backspace : undo the last click
  enter         : save this pair (only when --n points are complete) and go to the next
  s             : skip this pair
  q             : save what is done and quit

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


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("frames", type=Path, help="folder with frame_000.jpg ...")
    p.add_argument("-o", "--out", type=Path, default=None,
                   help="output JSON (default: checkpoints.json in the parent of the frames folder)")
    p.add_argument("--n", type=int, default=5, help="points per pair")
    p.add_argument("--pairs", nargs="*", default=None, help="pairs to (re)do, e.g. 0-1 3-4 (default: missing ones)")
    return p.parse_args()


def pick_pair(img_a, img_b, title, n):
    """Returns (n, 4) array, None if skipped, or 'quit'."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.5))
    for ax, im, name in ((ax1, img_a, "first (x, y)"), (ax2, img_b, "second (x', y')")):
        ax.imshow(im[:, :, ::-1])
        ax.set_title(name)
    fig.suptitle(f"{title}   click left, then right  |  u: undo   enter: save   s: skip   q: quit")
    state = {"pts": [], "half": None, "artists": [], "result": None}

    def redraw_status():
        done = len(state["pts"])
        fig.suptitle(f"{title}   {done}/{n} points" + ("  (now click RIGHT)" if state["half"] else "")
                     + "   |  u: undo   enter: save   s: skip   q: quit")
        fig.canvas.draw_idle()

    def on_click(ev):
        if fig.canvas.toolbar is not None and getattr(fig.canvas.toolbar, "mode", ""):
            return                                          # zoom/pan active
        if ev.button != 1 or ev.xdata is None:
            return
        k = len(state["pts"]) + 1
        if state["half"] is None and ev.inaxes is ax1 and len(state["pts"]) < n:
            state["half"] = (ev.xdata, ev.ydata)
            state["artists"].append(ax1.plot(ev.xdata, ev.ydata, "r+", ms=14, mew=2)[0])
            state["artists"].append(ax1.text(ev.xdata + 6, ev.ydata - 6, str(k), color="yellow", fontsize=12))
        elif state["half"] is not None and ev.inaxes is ax2:
            x, y = state["half"]
            state["pts"].append([x, y, ev.xdata, ev.ydata])
            state["half"] = None
            state["artists"].append(ax2.plot(ev.xdata, ev.ydata, "r+", ms=14, mew=2)[0])
            state["artists"].append(ax2.text(ev.xdata + 6, ev.ydata - 6, str(k), color="yellow", fontsize=12))
        redraw_status()

    def on_key(ev):
        if ev.key in ("u", "backspace"):
            if state["half"] is not None:
                state["half"] = None
                n_remove = 2
            elif state["pts"]:
                state["pts"].pop()
                n_remove = 4
            else:
                return
            for _ in range(n_remove):
                state["artists"].pop().remove()
            redraw_status()
        elif ev.key == "enter" and len(state["pts"]) == n:
            state["result"] = np.array(state["pts"])
            plt.close(fig)
        elif ev.key == "s":
            plt.close(fig)
        elif ev.key == "q":
            state["result"] = "quit"
            plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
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
    for key in todo:
        i, j = (int(s) for s in key.split("-"))
        res = pick_pair(load_color(files[i]), load_color(files[j]), f"{files[i].name} -> {files[j].name}", a.n)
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
