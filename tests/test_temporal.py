"""Failure under investigation: queries about ORDER ("before the cyclist appears", "after bending down") were answered
with the single best-looking frame, ignoring the order. These tests pin down the parsing and the ordered pairing."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from temporal import best_ordered, ordered_scores, parse_temporal  # noqa: E402


def test_trailing_before_and_after_are_parsed():
    q = parse_temporal("Show the bus crossing in front of the orange lift, before the cyclist appears.")
    assert (q.target, q.anchor, q.relation) == ("the bus crossing in front of the orange lift",
                                                "the cyclist appears", "before")
    q = parse_temporal("Show a pedestrian walking left across the foreground after the bus and bicycle are gone.")
    assert (q.target, q.anchor, q.relation) == ("a pedestrian walking left across the foreground",
                                                "the bus and bicycle are gone", "after")


def test_leading_after_is_parsed_and_the_target_is_the_shown_event():
    q = parse_temporal("After bending down over a black bag, show the customer upright again at the snack table.")
    assert q.relation == "after"
    assert q.anchor == "bending down over a black bag"
    assert q.target == "the customer upright again at the snack table"


def test_there_is_replaced_by_the_place_named_in_the_target():
    q = parse_temporal("Show the person walking left toward the drinks table after someone in light blue has arrived there.")
    assert q.anchor == "someone in light blue has arrived at the drinks table"


def test_queries_without_a_time_word_are_left_alone():
    assert parse_temporal("Find a person in a blue shirt getting up from the chair behind the snack table.") is None
    assert parse_temporal("Find a pedestrian wearing dark clothes, visible to the left of the red SUV.") is None


def test_after_picks_the_target_frame_that_follows_the_anchor():
    # the target looks best at frame 1 (before the anchor) and a little less good at frame 6 (after it)
    target = np.array([0.20, 0.30, 0.20, 0.20, 0.20, 0.20, 0.27, 0.20])
    anchor = np.array([0.20, 0.20, 0.20, 0.30, 0.20, 0.20, 0.20, 0.20])
    fused, where = ordered_scores(target, anchor, "after")
    j = int(np.argmax(fused))
    assert j == 6 and where[j] == 3          # the later, weaker target wins because it is after the anchor


def test_before_picks_the_target_frame_that_precedes_the_anchor():
    target = np.array([0.27, 0.20, 0.20, 0.20, 0.20, 0.20, 0.30, 0.20])
    anchor = np.array([0.20, 0.20, 0.20, 0.30, 0.20, 0.20, 0.20, 0.20])
    fused, where = ordered_scores(target, anchor, "before")
    j = int(np.argmax(fused))
    assert j == 0 and where[j] == 3


def test_anchor_and_target_never_share_a_frame():
    both = np.array([0.20, 0.30, 0.25])
    fused, _ = ordered_scores(both, both, "after")
    assert not np.isfinite(fused[0]) and np.argmax(fused) == 2


def test_each_video_is_ordered_on_its_own_and_the_best_video_wins():
    videos = np.array(["V1"] * 4 + ["V2"] * 4)
    times = np.array([0.0, 0.5, 1.0, 1.5] * 2)
    target = np.array([0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.30, 0.20])
    anchor = np.array([0.20, 0.20, 0.20, 0.20, 0.30, 0.20, 0.20, 0.20])
    j, ja, _ = best_ordered(target, anchor, "after", videos, times)
    assert (j, ja) == (6, 4)                 # V2: anchor at 0.0 s, target at 1.0 s
