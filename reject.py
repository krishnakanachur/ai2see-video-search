"""NOT_FOUND rule (Checkpoint 3).

A query is rejected when some PART of it is best matched in a different video than the one the whole
query picked, e.g. a cyclist exists in V2 and a gym in V3, but never together.
The query is cut into clauses; each clause is scored on its own; for each clause
    gap = (best score of that clause in any video) - (best score of that clause in the winning video)
and the query is rejected if the largest gap is above REJECT_GAP.
Numpy only, so the tests run without the model.
"""
import re

import numpy as np

REJECT_GAP = 0.044  # refit on all 19 labelled queries (midpoint 0.0376..0.0510), frozen before fresh validation; see README  # chosen on the calibration queries only; see README, Checkpoint 3

SPLIT = re.compile(r"\b(?:to the left of|to the right of|getting up from|passing through|bending over|next to|"
                   r"on|in|across|beside|near|past|between|behind|after|at|by|as|toward|towards|wearing|riding|"
                   r"driving|walking|standing|seated|sitting|resting|reaching|parked|with|of|and|or)\b")
STOP = {"foreground", "background", "left", "right", "edge", "front", "side", "person", "someone",
        "people", "thing", "one", "entire block", "block"}
# words that carry no object on their own: a clause made only of these ("the", "a pink", "light blue") is dropped
NOISE = {"a", "an", "the", "some", "light", "dark", "bright", "pale", "small", "large", "big", "tiny",
         "entire", "whole", "several", "many", "few", "very",
         "red", "orange", "yellow", "green", "blue", "pink", "purple", "brown", "black", "white",
         "gray", "grey", "silver"}


def clauses(text):
    """Cut a query into its parts, e.g. 'a cyclist riding across the gym floor' -> a cyclist, the gym floor."""
    t = re.sub(r"^(show|find)\s+", "", text.strip().lower().rstrip("."))
    out = []
    for c in SPLIT.split(t):
        c = c.strip(" ,")
        bare = re.sub(r"^(a|an|the|some)\s+", "", c)
        if (len(bare) >= 3 and bare not in STOP and not set(c.split()) <= NOISE and c not in out):
            out.append(c)
    return out


def part_gap(clause_scores, vids, win):
    """clause_scores: one per-frame score array per clause; vids: video id of every frame;
    win: the video the whole query picked. Returns (largest gap, index of the clause causing it)."""
    vids = np.asarray(vids)
    gaps = [float(s.max() - s[vids == win].max()) for s in clause_scores]
    if not gaps:
        return 0.0, -1
    i = int(np.argmax(gaps))
    return gaps[i], i