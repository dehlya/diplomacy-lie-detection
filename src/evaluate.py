"""Shared evaluation: identical metrics and threshold logic for every model.

Primary metrics (never accuracy alone):  Lie-F1 (minority class), Macro-F1, PR-AUC, Precision / Recall of the lie class.

Protocol:
    1. fit on Train
    2. pick the decision threshold on Validation  -> tune_threshold(y_val, scores_val)
    3. report Validation metrics at that threshold
    4. Test: ONE final run per model, same threshold  -> get_test(df, unlock=True)

Usage:
    from src.evaluate import evaluate_scores, tune_threshold, log_result
    thr = tune_threshold(val.is_lie, s_val)
    row = evaluate_scores(val.is_lie, s_val, thr) ; log_result("L0 tfidf+logreg", level=0, split="Validation", metrics=row)
"""
from __future__ import annotations

import datetime as _dt
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = ROOT / "results" / "results.csv"


def evaluate_scores(y_true, scores, threshold: float = 0.5) -> dict:
    """Metrics for continuous scores (probabilities or decision values) at a given threshold."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "lie_f1": f1_score(y_true, y_pred, zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "pr_auc": average_precision_score(y_true, scores) if len(np.unique(scores)) > 1 else y_true.mean(),
        "roc_auc": roc_auc_score(y_true, scores) if len(np.unique(scores)) > 1 else 0.5,
        "accuracy": (tp + tn) / len(y_true),
        "threshold": threshold, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "n": len(y_true), "lie_rate": y_true.mean(),
    }


def evaluate_predictions(y_true, y_pred) -> dict:
    """Metrics for hard 0/1 predictions (e.g. the human baseline). PR-AUC = precision at that single point."""
    return evaluate_scores(y_true, np.asarray(y_pred, dtype=float), threshold=0.5)


def tune_threshold(y_val, scores_val, metric: str = "lie_f1") -> float:
    """Threshold maximising Lie-F1 on validation. Ties -> the highest threshold (fewest alarms)."""
    y_val = np.asarray(y_val).astype(int)
    scores_val = np.asarray(scores_val, dtype=float)
    if metric != "lie_f1":
        grid = np.unique(scores_val)
        vals = [evaluate_scores(y_val, scores_val, t)[metric] for t in grid]
        return float(grid[int(np.argmax(vals))])
    prec, rec, thr = precision_recall_curve(y_val, scores_val)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    best = np.flatnonzero(f1 == f1.max())[-1]
    return float(thr[best])


def get_test(df: pd.DataFrame, unlock: bool = False) -> pd.DataFrame:
    """The Test fold stays locked until the final evaluation run."""
    if not unlock:
        raise PermissionError("Test fold is locked. Tune everything on Validation, then call get_test(df, unlock=True) ONCE.")
    return df[df["fold"] == "Test"]


def splits(df: pd.DataFrame):
    """(train, validation) — the test fold is only available through get_test()."""
    return df[df["fold"] == "Train"], df[df["fold"] == "Validation"]


def human_baseline(df: pd.DataFrame, fold: str = "Test") -> dict:
    """Receivers' live suspicion used as a prediction (annotated messages only), as in the paper."""
    d = df[(df["fold"] == fold) & df["receiver_suspects"].notna()]
    out = evaluate_predictions(d["is_lie"], d["receiver_suspects"].astype(int))
    out["unannotated_dropped"] = int(((df["fold"] == fold) & df["receiver_suspects"].isna()).sum())
    return out


def log_result(model: str, level, split: str, metrics: dict, notes: str = "", path: Path = RESULTS_CSV) -> pd.DataFrame:
    """Append one line to results/results.csv (creates it). Returns the whole table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"timestamp": _dt.datetime.now().isoformat(timespec="seconds"), "model": model, "level": level, "split": split}
    row.update({k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()})
    row["notes"] = notes
    table = pd.concat([pd.read_csv(path), pd.DataFrame([row])], ignore_index=True) if path.exists() else pd.DataFrame([row])
    table.to_csv(path, index=False)
    return table


def summary_table(metrics_by_name: dict) -> pd.DataFrame:
    """Pretty table of the primary metrics for several models."""
    cols = ["lie_f1", "macro_f1", "pr_auc", "precision", "recall", "threshold", "tp", "fp", "fn"]
    return pd.DataFrame(metrics_by_name).T[cols].astype(float).round(3)
