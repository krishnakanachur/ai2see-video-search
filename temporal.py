"""Event-order queries (Checkpoint 4): "show X before Y", "after Y, show X".

A query with a time word is cut into a TARGET event (the one whose timestamp is requested) and an ANCHOR
event (the one it is ordered against). Both are scored on every frame of a video. The answer is the pair of
frames (anchor frame, target frame) with the best combined score such that the anchor frame comes strictly
before the target frame ("after") or strictly after it ("before"). The returned time is the target frame's.
No score threshold is involved. numpy + re only, so it is unit-tested without the model.
"""
import re
from dataclasses import dataclass

import numpy as np

# "After bending down over a black bag, show the customer upright again ..."
LEAD = re.compile(r"^(?P<rel>after|before)\s+(?P<anchor>.+?),\s*(?:then\s+)?(?:show|find)\s+(?P<target>.+)$", re.I)
# "Show the bus crossing in front of the orange lift, before the cyclist appears."
TRAIL = re.compile(r"^(?:show|find)\s+(?P<target>.+?),?\s+(?P<rel>after|before)\s+(?P<anchor>.+)$", re.I)
PLACE = re.compile(r".*\b(?:toward|towards|to|at|in|on|near|beside|by)\s+"
                   r"((?:the|a|an|some)\s+\S+(?:\s+\S+){0,2})$", re.I)


@dataclass
class TemporalQuery:
    target: str    # the event whose time is requested
    anchor: str    # the event it is ordered against
    relation: str  # "after": target comes after the anchor; "before": target comes before the anchor


def resolve_there(anchor, target):
    """'... has arrived there' -> '... has arrived at the drinks table' (place taken from the target)."""
    if not re.search(r"\bthere\b", anchor, re.I):
        return anchor
    m = PLACE.match(target)
    return re.sub(r"\bthere\b", "at " + m.group(1) if m else "", anchor, flags=re.I).strip()


def parse_temporal(text):
    """TemporalQuery, or None when the query has no before/after structure."""
    t = text.strip().rstrip(".").strip()
    m = LEAD.match(t) or TRAIL.match(t)
    if not m:
        return None
    target, anchor = m.group("target").strip(" ,"), m.group("anchor").strip(" ,")
    if not target or not anchor:
        return None
    return TemporalQuery(target, resolve_there(anchor, target), m.group("rel").lower())


def _best_earlier(a, gap):
    """For each position t: best value of a[:t-gap+1] (strictly earlier, at least `gap` steps back) and where."""
    n = len(a)
    val = np.full(n, -np.inf)
    arg = np.full(n, -1, dtype=int)
    if n > gap:
        cm = np.maximum.accumulate(a)
        ca = np.maximum.accumulate(np.where(a >= cm, np.arange(n), 0))
        val[gap:], arg[gap:] = cm[:n - gap], ca[:n - gap]
    return val, arg


def ordered_scores(target, anchor, relation, gap=1):
    """target, anchor: score of each event on every frame of ONE video, in time order.
    Returns (fused score per frame, index of the anchor frame that went with it)."""
    t, a = np.asarray(target, float), np.asarray(anchor, float)
    if relation == "after":
        best, where = _best_earlier(a, gap)
    else:  # "before": the anchor must come later, so look from the end
        best, where = _best_earlier(a[::-1], gap)
        n = len(a)
        best = best[::-1]
        where = np.where(where[::-1] >= 0, n - 1 - where[::-1], -1)
    return t + best, where


def best_ordered(target, anchor, relation, videos, times, gap=1):
    """target, anchor: per-frame scores for all videos; videos, times: label and time of each frame.
    Returns (frame index of the answer, frame index of its anchor, fused score) or None."""
    videos, times = np.asarray(videos), np.asarray(times, float)
    t, a = np.asarray(target, float), np.asarray(anchor, float)
    best = None
    for v in dict.fromkeys(videos.tolist()):
        idx = np.flatnonzero(videos == v)
        idx = idx[np.argsort(times[idx], kind="stable")]
        fused, where = ordered_scores(t[idx], a[idx], relation, gap)
        j = int(np.argmax(fused))
        if np.isfinite(fused[j]) and (best is None or fused[j] > best[2]):
            best = (int(idx[j]), int(idx[where[j]]), float(fused[j]))
    return best
