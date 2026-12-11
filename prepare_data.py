"""Build data/processed/diplomacy_clean.csv from the raw Diplomacy release.

We read the authors' JSONL files (github.com/DenisPeskov/2020_acl_diplomacy) rather than ConvoKit's
diplomacy-corpus, whose download server had an expired certificate in November 2026. The content and the
Train / Validation / Test folds are the same.

Run from the repo root:  python prepare_data.py
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
CLEAN_CSV = PROCESSED_DIR / "diplomacy_clean.csv"

BASE_URL = "https://raw.githubusercontent.com/DenisPeskoff/2020_acl_diplomacy/master/data/"
FOLDS = {"train": "Train", "validation": "Validation", "test": "Test"}

# Multi-line messages (mostly order lists) are flattened so that one CSV row is one message.
LINE_SEP = " | "

OUTPUT_COLUMNS = [
    "id", "fold", "game_id", "conversation_id",
    "speaker", "receiver", "speaker_country", "receiver_country",
    "relative_message_index", "absolute_message_index", "reply_to",
    "text", "n_lines",
    "is_lie", "receiver_suspects", "deception_quadrant",
    "game_score", "score_delta", "year", "season",
]

EXPECTED_FOLD_SIZES = {"Train": 13132, "Validation": 1416, "Test": 2741}


def download_raw(raw_dir: Path = RAW_DIR) -> None:
    """Fetch the three JSONL files unless they are already on disk."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for split in FOLDS:
        target = raw_dir / f"{split}.jsonl"
        if not target.exists():
            urllib.request.urlretrieve(BASE_URL + target.name, target)


def deception_quadrant(is_lie: int, suspected: float) -> str | float:
    """Sender label x receiver label, using the paper's names. NaN when the receiver didn't annotate."""
    if pd.isna(suspected):
        return np.nan
    if is_lie:
        return "Caught" if suspected else "Deceived"
    return "Cassandra" if suspected else "Straightforward"


def _read_messages(raw_dir: Path) -> list[dict]:
    """One dict per message. Each JSONL line is a whole conversation with parallel lists."""
    rows = []
    for split, fold in FOLDS.items():
        with open(raw_dir / f"{split}.jsonl", encoding="utf-8") as fh:
            for line in fh:
                conv = json.loads(line)
                if not conv["messages"]:  # 6 of the 252 lines are empty conversations
                    continue
                pair = "-".join(sorted(conv["players"]))
                for i, text in enumerate(conv["messages"]):
                    rows.append({
                        "fold": fold,
                        "game_id": conv["game_id"],
                        "conversation_id": f"Game{conv['game_id']}-{pair}",
                        "speaker_country": conv["speakers"][i],
                        "receiver_country": conv["receivers"][i],
                        "relative_message_index": conv["relative_message_index"][i],
                        "absolute_message_index": conv["absolute_message_index"][i],
                        "text": text,
                        "sender_says_truth": bool(conv["sender_labels"][i]),
                        "receiver_label": conv["receiver_labels"][i],
                        "game_score": int(conv["game_score"][i]),
                        "score_delta": int(conv["game_score_delta"][i]),
                        "year": int(conv["years"][i]),
                        "season": conv["seasons"][i],
                    })
    return rows


def _flatten_text(text: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Normalise line endings, count lines, then join them with LINE_SEP."""
    text = text.str.replace("\r\n", "\n").str.strip()
    n_lines = text.str.count("\n") + 1
    flat = text.str.replace(r"[ \t]*\n+[ \t]*", LINE_SEP, regex=True)
    return flat, n_lines


def build_clean(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    df = pd.DataFrame(_read_messages(raw_dir))
    df = df.sort_values(["game_id", "conversation_id", "relative_message_index"]).reset_index(drop=True)

    df["text"], df["n_lines"] = _flatten_text(df["text"])

    game = "g" + df["game_id"].astype(str)
    df["id"] = game + "_m" + df["absolute_message_index"].astype(str)
    df["speaker"] = game + "-" + df["speaker_country"]  # players are scoped to a game
    df["receiver"] = game + "-" + df["receiver_country"]
    df["reply_to"] = df.groupby("conversation_id")["id"].shift(1)

    # Target and human baseline. The raw boolean columns are dropped afterwards on purpose:
    # they're just the negation of these two, i.e. the target under another name.
    df["is_lie"] = (~df["sender_says_truth"]).astype(int)
    df["receiver_suspects"] = df["receiver_label"].map({True: 0, False: 1, "NOANNOTATION": np.nan})
    df["deception_quadrant"] = [
        deception_quadrant(lie, sus) for lie, sus in zip(df["is_lie"], df["receiver_suspects"])
    ]
    return df[OUTPUT_COLUMNS]


def check(df: pd.DataFrame) -> dict[str, bool]:
    """Sanity checks against the numbers published with the dataset. Raises if any fails."""
    checks = {
        "17,289 messages": len(df) == 17289,
        "246 conversations": df["conversation_id"].nunique() == 246,
        "12 games": df["game_id"].nunique() == 12,
        "unique ids": df["id"].is_unique,
        "each game in one fold": (df.groupby("game_id")["fold"].nunique() == 1).all(),
        "each conversation in one fold": (df.groupby("conversation_id")["fold"].nunique() == 1).all(),
        "no line breaks left": not df["text"].str.contains(r"[\r\n]", regex=True).any(),
        "fold sizes": df["fold"].value_counts().to_dict() == EXPECTED_FOLD_SIZES,
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise AssertionError(f"checks failed: {failed}")
    return checks


def load_clean(path: Path = CLEAN_CSV) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["text"] = df["text"].fillna("")  # a few messages are empty strings, keep them as ""
    # 0/1 with gaps where the receiver didn't answer. A CSV stores that as float (0.0 / 1.0 / NaN);
    # pandas' nullable integer type keeps it as 0 / 1 / <NA>.
    df["receiver_suspects"] = df["receiver_suspects"].astype("Int64")
    return df


def main() -> None:
    download_raw()
    df = build_clean()
    check(df)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_CSV, index=False, encoding="utf-8-sig")  # BOM so Excel reads emoji correctly

    summary = df.groupby("fold").agg(
        messages=("id", "size"), lies=("is_lie", "sum"), lie_rate=("is_lie", "mean")
    )
    print(f"wrote {CLEAN_CSV.relative_to(ROOT)} {df.shape}")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
