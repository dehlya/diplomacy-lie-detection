"""Raw Diplomacy data -> data/processed/diplomacy_clean.csv (one row per message, official folds).

Source: the authors' release of Peskov et al. (ACL 2020), github.com/DenisPeskov/2020_acl_diplomacy.
ConvoKit's `diplomacy-corpus` is the same data re-packaged per utterance; its download server had an
expired TLS certificate (Nov 2026), so we read the original JSON-lines files. Same 17,289 messages,
same Train / Validation / Test folds (= ConvoKit's meta.acl2020_fold).

Usage:  python -m src.extract          (from the repo root)
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
CLEAN_CSV = PROCESSED / "diplomacy_clean.csv"

BASE_URL = "https://raw.githubusercontent.com/DenisPeskoff/2020_acl_diplomacy/master/data/"
FOLDS = {"train": "Train", "validation": "Validation", "test": "Test"}
TEXT_COLS = ["text"]
LINE_SEP = " | "     # replaces line breaks inside a message (1 row = 1 line in Excel / editors)


def download_raw(raw_dir: Path = RAW) -> None:
    """Download the three .jsonl files if they are not already there."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for split in FOLDS:
        f = raw_dir / f"{split}.jsonl"
        if not f.exists():
            urllib.request.urlretrieve(BASE_URL + f.name, f)


def _quadrant(lie: int, suspected: float):
    if pd.isna(suspected):
        return np.nan
    if not lie and not suspected:
        return "Straightforward"   # truth, believed
    if lie and not suspected:
        return "Deceived"          # lie, believed (successful lie)
    if lie and suspected:
        return "Caught"            # lie, suspected
    return "Cassandra"             # truth, suspected


def build_clean(raw_dir: Path = RAW) -> pd.DataFrame:
    """Explode the conversation files into one row per message."""
    rows = []
    for split, fold in FOLDS.items():
        with open(raw_dir / f"{split}.jsonl", encoding="utf-8") as fh:
            for line in fh:
                c = json.loads(line)
                if not c["messages"]:          # 6 conversation lines are empty
                    continue
                pair = "-".join(sorted(c["players"]))
                for i, text in enumerate(c["messages"]):
                    rows.append({
                        "fold": fold,
                        "game_id": c["game_id"],
                        "conversation_id": f"Game{c['game_id']}-{pair}",
                        "speaker_country": c["speakers"][i],
                        "receiver_country": c["receivers"][i],
                        "relative_message_index": c["relative_message_index"][i],
                        "absolute_message_index": c["absolute_message_index"][i],
                        "text": text,
                        "speaker_intention": bool(c["sender_labels"][i]),
                        "receiver_perception": c["receiver_labels"][i],
                        "game_score": int(c["game_score"][i]),
                        "score_delta": int(c["game_score_delta"][i]),
                        "year": int(c["years"][i]),
                        "season": c["seasons"][i],
                    })
    df = pd.DataFrame(rows).sort_values(["game_id", "conversation_id", "relative_message_index"]).reset_index(drop=True)

    # One message = one line: 813 messages contain line breaks (mostly order lists such as
    # "Con - Ank / Smy S Con - Ank"), which split rows in Excel and text editors.
    # Keep how many lines the message had, then join them with LINE_SEP.
    df["text"] = df["text"].str.replace("\r\n", "\n").str.strip()
    df["n_lines"] = df["text"].str.count("\n") + 1
    df["text"] = df["text"].str.replace(r"[ \t]*\n+[ \t]*", LINE_SEP, regex=True)

    df["id"] = "g" + df["game_id"].astype(str) + "_m" + df["absolute_message_index"].astype(str)
    df["speaker"] = "g" + df["game_id"].astype(str) + "-" + df["speaker_country"]     # game-scoped, grouping only
    df["receiver"] = "g" + df["game_id"].astype(str) + "-" + df["receiver_country"]
    df["reply_to"] = df.groupby("conversation_id")["id"].shift(1)

    df["is_lie"] = (~df["speaker_intention"]).astype(int)                                # target (sender said "lie")
    df["receiver_suspects"] = df["receiver_perception"].map({True: 0, False: 1, "NOANNOTATION": np.nan})
    # speaker_intention and receiver_perception are only the opposites of is_lie / receiver_suspects:
    # not kept, so the answer can never be used as a feature by mistake.
    df["deception_quadrant"] = [_quadrant(l, s) for l, s in zip(df["is_lie"], df["receiver_suspects"])]

    cols = ["id", "fold", "game_id", "conversation_id", "speaker", "receiver", "speaker_country", "receiver_country",
            "relative_message_index", "absolute_message_index", "reply_to", "text", "n_lines",
            "is_lie", "receiver_suspects", "deception_quadrant",
            "game_score", "score_delta", "year", "season"]
    return df[cols]


def check(df: pd.DataFrame) -> dict:
    """Sanity checks; raises if any fails."""
    checks = {
        "17,289 messages": len(df) == 17289,
        "246 conversations": df["conversation_id"].nunique() == 246,
        "12 games": df["game_id"].nunique() == 12,
        "unique ids": df["id"].is_unique,
        "each game in one fold": (df.groupby("game_id")["fold"].nunique() == 1).all(),
        "each conversation in one fold": (df.groupby("conversation_id")["fold"].nunique() == 1).all(),
        "no line breaks in text": not df["text"].str.contains(r"[\r\n]", regex=True).any(),
        "fold sizes 13132 / 1416 / 2741": df["fold"].value_counts().to_dict() == {"Train": 13132, "Test": 2741, "Validation": 1416},
    }
    failed = [k for k, v in checks.items() if not v]
    if failed:
        raise AssertionError(f"checks failed: {failed}")
    return checks


def load_clean(path: Path = CLEAN_CSV) -> pd.DataFrame:
    """Read the clean CSV back with empty texts as '' (not NaN)."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["text"] = df["text"].fillna("")
    return df


def main() -> None:
    download_raw()
    df = build_clean()
    check(df)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_CSV, index=False, encoding="utf-8-sig")   # BOM: Excel then reads emojis / accents correctly
    summary = df.groupby("fold").agg(messages=("id", "size"), lies=("is_lie", "sum"), lie_rate=("is_lie", "mean"))
    print(f"wrote {CLEAN_CSV.relative_to(ROOT)}  {df.shape}")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
