import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from timing import latency_summary  # noqa: E402


def test_median_p95_and_max():
    s = latency_summary(list(range(1, 101)))        # 1..100 ms
    assert s["n"] == 100 and s["median"] == 50.5 and s["max"] == 100
    assert abs(s["p95"] - 95.05) < 1e-9


def test_empty_list_does_not_crash():
    assert latency_summary([])["n"] == 0
