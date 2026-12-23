"""Small numpy-only helpers for cutting frames into crops.

Kept free of torch/open_clip so the tests run in a second.
"""
import numpy as np


def _axis_spans(size, parts, overlap):
    """Split one axis of length `size` into `parts` overlapping spans that cover it fully."""
    if parts <= 1:
        return [(0, size)]
    tile = min(size, int(round(size / parts * (1.0 + overlap))))
    step = (size - tile) / (parts - 1)
    spans = []
    for i in range(parts):
        a = int(round(i * step))
        spans.append((a, min(size, a + tile)))
    return spans


def crop_boxes(width, height, cols, rows, overlap=0.25, include_full=True):
    """Boxes (x0, y0, x1, y1): the full frame first, then a cols x rows grid of tiles."""
    boxes = [(0, 0, width, height)] if include_full else []
    for (y0, y1) in _axis_spans(height, rows, overlap):
        for (x0, x1) in _axis_spans(width, cols, overlap):
            boxes.append((x0, y0, x1, y1))
    return boxes


def baseline_center_box(width, height):
    """What CLIP's default preprocessing keeps of a wide frame: the central square."""
    s = min(width, height)
    x0, y0 = (width - s) // 2, (height - s) // 2
    return (x0, y0, x0 + s, y0 + s)


def letterbox_square(img, fill=0):
    """Pad the shorter side so the image becomes square and nothing is cropped away."""
    h, w = img.shape[:2]
    s = max(h, w)
    out = np.full((s, s) + img.shape[2:], fill, dtype=img.dtype)
    y0, x0 = (s - h) // 2, (s - w) // 2
    out[y0:y0 + h, x0:x0 + w] = img
    return out


def box_contains(box, obj):
    """True if the whole object box lies inside the crop box."""
    return box[0] <= obj[0] and box[1] <= obj[1] and box[2] >= obj[2] and box[3] >= obj[3]