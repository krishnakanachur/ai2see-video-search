"""Failure under investigation: a query whose parts each exist, but in different videos, still got a
confident FOUND answer (e.g. 'a cyclist riding across the wooden floor of the gym': the cyclist is in V2,
the gym is V3). These tests pin down the part check that turns it into NOT_FOUND."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reject import REJECT_GAP, clauses, part_gap  # noqa: E402

VIDS = np.array(["V2"] * 4 + ["V3"] * 4)


def test_query_is_cut_into_its_parts():
    assert clauses("Show a cyclist riding across the wooden floor of the gym.") == [
        "a cyclist", "the wooden floor", "the gym"]


def test_part_living_in_another_video_is_rejected():
    cyclist = np.array([0.30, 0.29, 0.28, 0.27, 0.20, 0.20, 0.21, 0.20])   # best in V2
    gym = np.array([0.20, 0.20, 0.20, 0.20, 0.30, 0.29, 0.30, 0.28])       # best in V3
    gap, which = part_gap([cyclist, gym], VIDS, "V3")                      # the whole query picked V3
    assert which == 0 and gap > REJECT_GAP


def test_all_parts_inside_the_winning_video_are_kept():
    a = np.array([0.20, 0.20, 0.20, 0.20, 0.30, 0.29, 0.30, 0.28])
    b = np.array([0.21, 0.20, 0.20, 0.20, 0.27, 0.29, 0.30, 0.28])
    gap, _ = part_gap([a, b], VIDS, "V3")
    assert gap <= REJECT_GAP


def test_no_clauses_means_no_rejection():
    assert part_gap([], VIDS, "V3") == (0.0, -1)


def test_junk_clauses_are_dropped():
    # stray articles and colour-only fragments are not objects and must not be scored on their own
    assert clauses("Find a person seated on a pink or red bench near a window.") == ["red bench", "a window"]
    assert clauses("Find a bright yellow school bus driving past the parked cars.") == [
        "a bright yellow school bus", "cars"]
    assert "light blue" not in clauses("Find someone in light blue reaching toward the drinks on the table.")