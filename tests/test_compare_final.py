import numpy as np

from compare_final import paired_stats


def test_paired_stats_detects_clear_improvement() -> None:
    ref = {s: -100.0 for s in range(30)}
    cand = {s: -90.0 for s in range(30)}
    stats = paired_stats(cand, ref)
    assert stats["mean_diff"] == 10.0
    assert stats["ci_low"] > 0
    assert stats["wins"] == 30


def test_paired_stats_is_reproducible() -> None:
    rng = np.random.default_rng(0)
    ref = {s: float(rng.normal(-100, 10)) for s in range(30)}
    cand = {s: float(rng.normal(-98, 10)) for s in range(30)}
    assert paired_stats(cand, ref) == paired_stats(cand, ref)