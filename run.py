#!/usr/bin/env python3
"""Entry point.

  python run.py --panorama            # final panorama of Set 1 -> results/panorama/
  python run.py --panorama --set 2    # the same pipeline on Set 2
  python run.py --exp E2              # one experiment -> results/E2/
  python run.py --exp all             # every experiment
"""
import argparse
import sys

from src import config
from src.experiments import EXPERIMENTS
from src.io_utils import load_frames, save_image, save_stats
from src.pipeline import PipelineConfig, build_panorama


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--panorama", action="store_true", help="build the final panorama")
    g.add_argument("--exp", choices=sorted(EXPERIMENTS) + ["all"], help="run one experiment (or all)")
    p.add_argument("--set", type=int, choices=[1, 2], default=1)
    p.add_argument("--every", type=int, default=config.MAIN_EVERY, help="which extraction of Set 1 to use")
    a = p.parse_args()

    if a.panorama:
        folder = config.frames_dir(a.set, a.every)
        colors, grays = load_frames(folder)
        res = build_panorama(colors, grays, PipelineConfig())
        out = config.RESULTS / "panorama"
        save_image(out / f"set{a.set}.jpg", res["panorama"])
        save_stats(out / f"set{a.set}_stats.json", {"frames": str(folder), "ref": res["ref"],
                                                     "pairs": res["pair_stats"]})
        print(f"saved {out / f'set{a.set}.jpg'}")
        return

    names = sorted(EXPERIMENTS) if a.exp == "all" else [a.exp]
    for name in names:
        print(f"== {name} ==")
        EXPERIMENTS[name]()


if __name__ == "__main__":
    sys.exit(main())
