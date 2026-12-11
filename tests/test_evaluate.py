"""Checks for src/evaluate.py.   Run:  python -m tests.test_evaluate   (or pytest)"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.evaluate import (constant_baseline, evaluate_predictions, evaluate_scores, get_test, human_baseline,
                          log_result, load_results, random_baseline, splits, tune_threshold)


def test_metrics_by_hand():
    y = [1, 1, 0, 0, 0, 1]
    p = [1, 0, 1, 0, 0, 1]          # TP=2, FN=1, FP=1, TN=2
    m = evaluate_predictions(y, p)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 1, 1, 2)
    assert np.isclose(m["precision"], 2 / 3) and np.isclose(m["recall"], 2 / 3)
    assert np.isclose(m["lie_f1"], 2 / 3)


def test_threshold_matches_brute_force():
    rng = np.random.default_rng(1)
    for _ in range(30):
        n = int(rng.integers(20, 300))
        y = (rng.random(n) < 0.15).astype(int); y[0] = 1
        s = np.round(rng.random(n) + 0.5 * y, 2)            # rounded → ties on purpose
        best_f1, best_thr = -1, None
        for t in sorted(np.unique(s), reverse=True):         # brute force, highest threshold first
            f = f1_score(y, s >= t, zero_division=0)
            if f > best_f1 + 1e-12:
                best_f1, best_thr = f, t
        thr = tune_threshold(y, s)
        assert np.isclose(f1_score(y, s >= thr), best_f1)
        assert np.isclose(thr, best_thr)


def test_scores_metrics():
    m = evaluate_scores([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8], threshold=0.5)
    assert m["tp"] == 1 and m["fp"] == 0 and np.isclose(m["roc_auc"], 0.75)


def test_baselines():
    y = np.array([0] * 95 + [1] * 5)
    assert constant_baseline(y, False)["lie_f1"] == 0                      # always truth
    assert np.isclose(constant_baseline(y, True)["lie_f1"], 2 * 0.05 / 1.05)  # always lie = 2p / (1 + p)
    assert 0 <= random_baseline(y, 0.05, n_repeats=20)["lie_f1"] < 0.3


def _toy_df():
    return pd.DataFrame({"fold": ["Train"] * 4 + ["Validation"] * 4 + ["Test"] * 2,
                         "is_lie": [0, 1, 0, 0, 1, 0, 1, 0, 1, 0],
                         "receiver_suspects": [0, 1, np.nan, 0, 1, 0, 0, np.nan, 1, 0]})


def test_splits_and_lock():
    df = _toy_df()
    tr, va = splits(df)
    assert len(tr) == 4 and len(va) == 4 and "Test" not in set(tr.fold) | set(va.fold)
    try:
        get_test(df)
        raise AssertionError("get_test should refuse without unlock=True")
    except PermissionError:
        pass
    assert len(get_test(df, unlock=True)) == 2


def test_human_baseline_uses_annotated_only():
    m = human_baseline(_toy_df(), "Validation")
    assert m["n"] == 3 and m["not_annotated"] == 1 and m["tp"] == 1 and m["fn"] == 1


def test_log_result():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "r.csv"
        log_result("a", 0, "Validation", {"lie_f1": 0.1}, path=p)
        log_result("b", 1, "Validation", {"lie_f1": 0.2}, notes="x", path=p)
        r = load_results(p)
        assert list(r.model) == ["a", "b"] and r.lie_f1.tolist() == [0.1, 0.2]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("OK ", name)
