"""Leakage tests — run with:  python -m pytest tests -q   or, without pytest:  python -m tests.test_leakage

1. Causality: truncating every conversation at a random point must not change the features of the rows that remain
   (a feature that changes would have been looking at future messages).
2. Folds: no game or conversation in two folds.
3. Identity columns are never in a level's feature lists.
"""
import numpy as np
import pandas as pd
try:
    import pytest
except ImportError:  # allow running without pytest
    class _P:
        @staticmethod
        def fixture(*a, **k):
            return lambda f: f
        class mark:
            @staticmethod
            def parametrize(*a, **k):
                return lambda f: f
    pytest = _P()

from src.extract import CLEAN_CSV, load_clean
from src.features import NEVER_FEATURES, build_features, tabular_columns, text_columns


@pytest.fixture(scope="module")
def clean():
    if not CLEAN_CSV.exists():
        pytest.skip("run `python -m src.extract` first")
    return load_clean()


def test_features_are_causal(clean):
    full = build_features(clean)
    rng = np.random.default_rng(0)
    cut = {c: rng.integers(1, n + 1) for c, n in clean.groupby("conversation_id").size().items()}
    truncated = clean[clean["relative_message_index"] < clean["conversation_id"].map(cut)]
    part = build_features(truncated)
    cols = tabular_columns(3) + ["prev_text", "prev_other_text", "context_text"]
    a = full.set_index("id").loc[part["id"], cols]
    b = part.set_index("id")[cols]
    pd.testing.assert_frame_equal(a, b, check_dtype=False)


def test_folds_are_grouped(clean):
    assert (clean.groupby("game_id")["fold"].nunique() == 1).all()
    assert (clean.groupby("conversation_id")["fold"].nunique() == 1).all()


@pytest.mark.parametrize("level", [0, 1, 2, 3])
def test_no_identity_or_label_columns(level):
    used = set(tabular_columns(level)) | set(text_columns(level, True)) | set(text_columns(level, False))
    assert not used & set(NEVER_FEATURES)


if __name__ == "__main__":
    data = load_clean()
    test_features_are_causal(data); print("OK  features are causal (truncation test)")
    test_folds_are_grouped(data); print("OK  folds grouped by game and conversation")
    for lv in range(4):
        test_no_identity_or_label_columns(lv)
    print("OK  no identity / label columns in any level")
