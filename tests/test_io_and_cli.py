import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from src.experiments import EXPERIMENTS
from src.io_utils import load_checkpoints, save_stats

ROOT = Path(__file__).resolve().parent.parent


def test_load_checkpoints(tmp_path):
    p = tmp_path / "cp.json"
    p.write_text(json.dumps({"0-1": [[1, 2, 3, 4]] * 5, "1-2": [[5, 6, 7, 8]] * 5}))
    cp = load_checkpoints(p)
    assert set(cp) == {(0, 1), (1, 2)}
    assert cp[(0, 1)].shape == (5, 4)


def test_save_stats_numpy_types(tmp_path):
    p = tmp_path / "a" / "stats.json"
    save_stats(p, {"n": np.int64(3), "x": np.float32(0.5), "arr": np.arange(3)})
    assert json.loads(p.read_text()) == {"n": 3, "x": 0.5, "arr": [0, 1, 2]}


def test_every_experiment_registered():
    assert set(EXPERIMENTS) == {"E1a", "E1b", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9"}


def test_cli_help():
    r = subprocess.run([sys.executable, "run.py", "--help"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0 and "--exp" in r.stdout
