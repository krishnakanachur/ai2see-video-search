# Changelog

## Checkpoint 2
- Added V3 and V4 and queries Q06 to Q13. The Checkpoint 1 code is tagged `stage1-baseline`; `--mode baseline` reproduces it.
- New default: padded whole frame plus a 3x2 grid of overlapping tiles; a frame's score is its best crop.
- Added `rank`, `compare` and `eval` (evidence only, not graded) and `crops.py` with tests.
- Results are in `results/`.
