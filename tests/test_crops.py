"""Failure under investigation: CLIP's default preprocessing centre-crops a wide frame to a
square, so anything near the left/right edge never reaches the model, and small objects
get very few pixels. These tests pin down the fix (letterbox + overlapping tiles)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crops import baseline_center_box, box_contains, crop_boxes, letterbox_square  # noqa: E402

W, H = 1920, 1080


def test_tiles_cover_every_pixel():
    mask = np.zeros((H, W), bool)
    for x0, y0, x1, y1 in crop_boxes(W, H, 3, 2, 0.25, include_full=False):
        mask[y0:y1, x0:x1] = True
    assert mask.all()


def test_edge_object_is_lost_by_baseline_but_seen_after_fix():
    obj = (20, 500, 80, 560)                                   # small thing near the left edge
    assert not box_contains(baseline_center_box(W, H), obj)    # Stage 1 failure
    tiles = crop_boxes(W, H, 3, 2, 0.25, include_full=False)
    assert any(box_contains(b, obj) for b in tiles)            # the fix


def test_tile_magnifies_small_objects():
    full, tile = crop_boxes(W, H, 3, 2, 0.25)[0], crop_boxes(W, H, 3, 2, 0.25)[1]
    full_side, tile_side = max(full[2] - full[0], full[3] - full[1]), max(tile[2] - tile[0], tile[3] - tile[1])
    assert full_side / tile_side > 2        # an object appears more than 2x larger inside a tile


def test_letterbox_keeps_full_width():
    img = np.zeros((H, W, 3), np.uint8)
    img[:, :5] = 255
    img[:, -5:] = 255
    out = letterbox_square(img)
    assert out.shape == (W, W, 3)
    assert out[W // 2, 0, 0] == 255 and out[W // 2, W - 1, 0] == 255