"""Shared evaluation code: every model and baseline is scored the same way.

    from src.evaluate import splits, evaluate_scores, tune_threshold, log_result

    train, val = splits(df)                       # Test stays locked
    s_val = model.predict_proba(val)[:, 1]        # one score per message (higher = more likely a lie)
    thr = tune_threshold(val.is_lie, s_val)       # chosen on Validation only
    log_result("my model", level=0, split="Validation", metrics=evaluate_scores(val.is_lie, s_val, thr))
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = ROOT / "results" / "results.csv"
RESULT_COLS = ["timestamp", "model", "level", "split", "lie_f1", "macro_f1", "precision", "recall", "pr_auc",
               "roc_auc", "accuracy", "threshold", "tp", "fp", "fn", "tn", "n", "lie_rate", "notes"]


# ---------------------------------------------------------------- metrics
def evaluate_predictions(y_true, y_pred) -> dict:
    """Metrics for hard 0/1 predictions (1 = lie). Used for baselines without scores (e.g. humans)."""
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "lie_f1": f1_score(y_true, y_pred, pos_label=1, zero_division=0),      # F1 of the lie class: main metric
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),  # mean of lie-F1 and truth-F1
        "precision": precision_score(y_true, y_pred, zero_division=0),          # of flagged messages, share of real lies
        "recall": recall_score(y_true, y_pred, zero_division=0),                # of real lies, share flagged
        "accuracy": accuracy_score(y_true, y_pred),                             # reported, never used to compare
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "n": int(len(y_true)), "lie_rate": float(y_true.mean()),
    }


def evaluate_scores(y_true, scores, threshold: float) -> dict:
    """Metrics for a model that gives a score per message: flag a lie when score >= threshold.

    PR-AUC and ROC-AUC use the scores themselves (they don't depend on the threshold).
    PR-AUC of a random model ≈ the lie rate, so always compare it with that.
    """
    y_true, scores = np.asarray(y_true).astype(int), np.asarray(scores, dtype=float)
    m = evaluate_predictions(y_true, scores >= threshold)
    both_classes = len(np.unique(y_true)) == 2
    m["pr_auc"] = average_precision_score(y_true, scores) if both_classes else np.nan
    m["roc_auc"] = roc_auc_score(y_true, scores) if both_classes else np.nan
    m["threshold"] = float(threshold)
    return m


def tune_threshold(y_val, s_val) -> float:
    """Threshold with the best Lie-F1 on Validation (ties → the highest threshold, i.e. fewer flags).

    Tries every distinct score as a cut-off. Call it on Validation only, then keep the value fixed for Test.
    """
    y, s = np.asarray(y_val).astype(int), np.asarray(s_val, dtype=float)
    order = np.argsort(-s)
    s_sorted, y_sorted = s[order], y[order]
    tp = np.cumsum(y_sorted)                       # lies caught if we flag the top-k messages
    k = np.arange(1, len(s) + 1)
    last = np.r_[s_sorted[1:] != s_sorted[:-1], True]   # only cut between different scores
    f1 = np.where(last, 2 * tp / (k + y.sum()), -1)     # F1 = 2TP / (2TP + FP + FN) = 2TP / (k + n_lies)
    best = np.flatnonzero(f1 == f1.max())[0]            # first = highest threshold among ties
    return float(s_sorted[best])


def cv_scores(pipe, train: pd.DataFrame, n_splits: int = 3):
    """Out-of-fold scores on Train with folds grouped by game (no game in both parts of a split).

    Returns (oof_scores, per_fold_pr_auc). Uses:
      - per-fold PR-AUC (mean ± std) → compare settings on 9 games instead of 1 (Validation = 56 lies only);
      - tune_threshold(train.is_lie, oof_scores) → a threshold chosen without touching Validation,
        so the Validation Lie-F1 we report is honest.
    """
    from sklearn.base import clone
    from sklearn.model_selection import GroupKFold

    oof = np.zeros(len(train))
    aucs = []
    for tr_idx, te_idx in GroupKFold(n_splits=n_splits).split(train, train.is_lie, groups=train.game_id):
        m = clone(pipe).fit(train.iloc[tr_idx], train.is_lie.iloc[tr_idx])
        oof[te_idx] = m.predict_proba(train.iloc[te_idx])[:, 1]
        aucs.append(average_precision_score(train.is_lie.iloc[te_idx], oof[te_idx]))
    return oof, np.array(aucs)


# ---------------------------------------------------------------- splits
def splits(df: pd.DataFrame):
    """(train, validation). Test is not returned: use get_test() once, at the very end."""
    return df[df.fold == "Train"].copy(), df[df.fold == "Validation"].copy()


def get_test(df: pd.DataFrame, unlock: bool = False) -> pd.DataFrame:
    """The Test fold — refuses unless unlock=True, so nobody tunes anything on it by accident."""
    if not unlock:
        raise PermissionError("Test is locked. Freeze all choices on Validation first, then call get_test(df, unlock=True) once.")
    return df[df.fold == "Test"].copy()


# ---------------------------------------------------------------- baselines
def human_baseline(df: pd.DataFrame, fold: str) -> dict:
    """The receivers' suspicion used as a prediction (annotated messages only).

    Humans only give yes/no, so there is no PR-AUC. Compare models with it on the same messages.
    """
    d = df[(df.fold == fold) & df.receiver_suspects.notna()]
    m = evaluate_predictions(d.is_lie, d.receiver_suspects.astype(int))
    m["not_annotated"] = int(((df.fold == fold) & df.receiver_suspects.isna()).sum())
    return m


def constant_baseline(y_true, predict_lie: bool) -> dict:
    """Always 'truth' (predict_lie=False) or always 'lie' (True)."""
    y = np.asarray(y_true)
    return evaluate_predictions(y, np.full(len(y), int(predict_lie)))


def random_baseline(y_true, rate: float, n_repeats: int = 200, seed: int = 0) -> dict:
    """Flag each message as a lie at random with probability `rate`; metrics averaged over repeats."""
    y = np.asarray(y_true).astype(int)
    rng = np.random.default_rng(seed)
    runs = [evaluate_predictions(y, rng.random(len(y)) < rate) for _ in range(n_repeats)]
    return {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}


# ---------------------------------------------------------------- results log
def log_result(model: str, level, split: str, metrics: dict, notes: str = "", path: Path = RESULTS_CSV) -> pd.DataFrame:
    """Append one row to results/results.csv (the single source for every number on the slides)."""
    row = {c: metrics.get(c, np.nan) for c in RESULT_COLS}
    row.update(timestamp=datetime.now().isoformat(timespec="seconds"), model=model, level=level, split=split, notes=notes)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame([row], columns=RESULT_COLS)
    new = not path.exists()
    out.to_csv(path, mode="a", header=new, index=False, encoding="utf-8-sig" if new else "utf-8")   # BOM once → Excel-friendly
    return out


def load_results(path: Path = RESULTS_CSV) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig") if path.exists() else pd.DataFrame(columns=RESULT_COLS)


def summary_table(split: str | None = None, path: Path = RESULTS_CSV) -> pd.DataFrame:
    """Latest row per (model, level, split), main metrics only, sorted by Lie-F1."""
    r = load_results(path)
    if split:
        r = r[r.split == split]
    r = r.sort_values("timestamp").drop_duplicates(["model", "level", "split"], keep="last")
    cols = ["model", "level", "split", "lie_f1", "macro_f1", "precision", "recall", "pr_auc", "threshold", "n", "notes"]
    return r[cols].sort_values(["split", "lie_f1"], ascending=[True, False]).reset_index(drop=True)
