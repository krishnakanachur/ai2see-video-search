"""Latency summary used by `search --passes N` (Checkpoint 4). numpy only, so it is unit-tested without the model."""
import numpy as np


def latency_summary(ms):
    """Mean, median, 95th percentile and max of a list of per-query timings in milliseconds.
    p95 uses numpy's default linear interpolation between the two nearest samples."""
    a = np.asarray(list(ms), dtype=float)
    if a.size == 0:
        return {"n": 0, "mean": None, "median": None, "p95": None, "max": None}
    return {"n": int(a.size), "mean": round(float(a.mean()), 2), "median": round(float(np.median(a)), 2),
            "p95": round(float(np.percentile(a, 95)), 2), "max": round(float(a.max()), 2)}
