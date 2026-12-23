# Changelog

## Checkpoint 2
- Added V3 and V4 and queries Q06 to Q13. The Checkpoint 1 code is tagged `stage1-baseline`; `--mode baseline` reproduces it.
- New default: padded whole frame plus a 3x2 grid of overlapping tiles; a frame's score is its best crop.
- Added `rank`, `compare` and `eval` (evidence only, not graded) and `crops.py` with tests.
- Results are in `results/`.

## Checkpoint 3
- Added `reject.py` (clause-gap rejection), NOT_FOUND output in `search`, `--reject` and `--reject_gap` options.
- Added `parts.py`, `diag.py`, `calib.py` diagnostics and `tests/test_reject.py`.
- Saved previous results unchanged in `results/s3_before_*`.
- Threshold 0.044, frozen at commit 3b9067e before fresh validation.
- Result on 20 queries: 2 of 5 absent queries rejected (Q14, Q20), 0 of 14 genuine lost.

## Checkpoint 4
- Added `temporal.py` (before/after order-aware search), `timing.py`, `verify_text_fast.py`, tests for both, and `check`.
- `search` gained `--temporal`, `--impl`, `--passes`, `--stats`, `--evidence`. Defaults keep the two graded commands unchanged.
- Faster text encoding (`embed_text_fast`): median warm latency 66.1 ms to 27.7 ms, answers identical.
- `queries_all.json` and `answers.json` now hold all 24 public queries.
- Fixed the Checkpoint 1 README: removed unfilled placeholders and the Q05 text that did not match `answers.json`.
- Q05 now goes through the order logic (51.5 s to 57.5 s, both inside its labelled windows). Q01-Q20 are otherwise unchanged.

