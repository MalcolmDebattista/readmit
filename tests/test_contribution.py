"""The paired bootstrap of task 5 (Diary Entry 3): no data download needed."""
import numpy as np

from readmit.contribution import paired_difference


def test_the_same_scores_differ_by_nothing():
    r = np.random.default_rng(0)
    y = (r.random(400) < 0.2).astype(int)
    p = r.random(400)
    d = paired_difference(y, p, p, np.arange(400) // 2, 40, 50, 1)
    assert d == {"AUPRC": {"low": 0.0, "high": 0.0}, "precision@capacity": {"low": 0.0, "high": 0.0}}


def test_better_scores_give_an_interval_above_zero():
    r = np.random.default_rng(0)
    y = (r.random(2000) < 0.2).astype(int)
    noise = r.random(2000)
    d = paired_difference(y, noise, y + noise, np.arange(2000), 200, 100, 1)
    assert d["AUPRC"]["low"] > 0 and d["precision@capacity"]["low"] > 0
