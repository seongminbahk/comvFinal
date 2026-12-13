# Work log (dated record of what failed and what was changed)

Format: date — symptom → cause → change → effect (link the stats file when there is one).

## 2026-12-13
- Read the assignment; checked tools/extract_frames.py and tools/test_pairs.py.
- Found: the default selection (overlap 0.6) keeps only ~3–4 frames over a 60–80° sweep with a ~70° lens → use `--every 15` as the main input.
- Found: extract_frames.py deletes old frames in its output folder on every run → one `-o` folder per interval for E7.
- Set up `.venv` (numpy, opencv-python, matplotlib, pytest); `python tools/test_pairs.py` self-check passes (90–96% correct on every line).
- Created the repository skeleton (one module per step, `run.py --exp`, check-point picker, contract tests).
