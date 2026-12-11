"""Leakage checks for the feature code.   Run:  python -m tests.test_leakage   (or pytest)

The key test: features of a message must not change if we delete everything that happened AFTER it.
We cut every game at a random point in time, recompute all features on what's left, and compare.
"""
import numpy as np
import pandas as pd

from src.extract import load_clean
from src.features import (CONTEXT_FEATURES, NEVER_FEATURES, STYLE_FEATURES, SUSPICION_FEATURES, add_context_columns,
                          add_style_columns, add_text_columns)

FEATURE_COLS = STYLE_FEATURES + CONTEXT_FEATURES + SUSPICION_FEATURES + ["text_masked", "text_masked_game", "prev_text", "prev_partner_text"]
_full = None


def _features(df):
    return add_context_columns(add_style_columns(add_text_columns(df)))


def _full_features():
    global _full
    if _full is None:
        _full = _features(load_clean())
    return _full


def test_future_does_not_change_the_past():
    full = _full_features()
    raw = load_clean()
    rng = np.random.default_rng(42)
    for trial in range(3):
        cut = {g: rng.integers(int(x.min()) + 1, int(x.max()) + 1)               # random moment in each game
               for g, x in raw.groupby("game_id").absolute_message_index}
        keep = raw[raw.absolute_message_index < raw.game_id.map(cut)]
        part = _features(keep)
        a, b = full.loc[part.index, FEATURE_COLS], part[FEATURE_COLS]
        for c in FEATURE_COLS:
            if a[c].dtype == object:
                assert (a[c] == b[c]).all(), f"{c} changes when the future is removed"
            else:
                assert np.allclose(a[c].astype(float), b[c].astype(float)), f"{c} changes when the future is removed"


def test_no_label_or_identity_in_features():
    for c in STYLE_FEATURES + CONTEXT_FEATURES + SUSPICION_FEATURES:
        assert c not in NEVER_FEATURES
        assert "lie" not in c, f"{c} looks label-derived"


def test_first_message_has_no_context():
    full = _full_features()
    first = full[full.relative_message_index == 0]
    assert (first.is_first_msg == 1).all() and (first.prev_text == "").all() and (first.prev_partner_text == "").all()
    assert (first.sender_suspected_partner_before == 0).all()


def test_folds_are_whole_games():
    raw = load_clean()
    assert (raw.groupby("game_id").fold.nunique() == 1).all()
    assert (raw.groupby("conversation_id").fold.nunique() == 1).all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("OK ", name)
