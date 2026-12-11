"""Text features: tokenizer, geography masking, TF-IDF, Level 0 pipeline.

    from src.features import add_text_columns, make_level0
    df = add_text_columns(load_clean())                  # adds text_masked (rule-based, no fitting → no leakage)
    pipe = make_level0(LogisticRegression(class_weight="balanced", C=0.1, max_iter=3000), text_col="text_masked")
    pipe.fit(train, train.is_lie); scores = pipe.predict_proba(val)[:, 1]

Levels 1-3 (style, context, game state) will be added here step by step.
"""
from __future__ import annotations

import re

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

# ---------------------------------------------------------------- tokenizer
# sklearn's default token_pattern (\b\w\w+\b) drops 1-character tokens ("I") and all punctuation.
# Ours keeps words of any length, "?" and "!", and emojis — all possible deception cues.
EMOJI = "\U0001F300-\U0001FAFF☀-➿"
TOKEN_PATTERN = rf"(?u)\b\w+\b|[?!]|[{EMOJI}]"

# ---------------------------------------------------------------- geography gazetteer (standard Diplomacy map)
COUNTRIES = [
    "austria-hungary", "austria", "hungary", "england", "britain", "great britain", "france", "germany", "italy",
    "russia", "turkey", "ottoman empire", "ottomans",
    "austrian", "austrians", "english", "british", "brits", "french", "frenchman", "german", "germans", "italian",
    "italians", "russian", "russians", "turkish", "turk", "turks", "ottoman", "aussie",
]
PROVINCES = [
    # land
    "clyde", "edinburgh", "liverpool", "yorkshire", "york", "wales", "london", "portugal", "spain", "north africa",
    "tunis", "tunisia", "naples", "rome", "tuscany", "piedmont", "venice", "apulia", "greece", "albania", "serbia",
    "bulgaria", "rumania", "romania", "constantinople", "smyrna", "ankara", "armenia", "syria", "sevastopol",
    "ukraine", "warsaw", "moscow", "livonia", "st petersburg", "st. petersburg", "saint petersburg", "petersburg",
    "finland", "sweden", "norway", "denmark", "kiel", "berlin", "prussia", "silesia", "munich", "ruhr", "holland",
    "belgium", "picardy", "brest", "paris", "burgundy", "marseilles", "marseille", "gascony", "bohemia", "galicia",
    "vienna", "budapest", "trieste", "tyrolia", "tyrol", "scandinavia", "balkans", "iberia", "low countries",
    # seas
    "north atlantic ocean", "north atlantic", "norwegian sea", "barents sea", "north sea", "heligoland bight",
    "helgoland bight", "heligoland", "helgoland", "skagerrak", "skaggerak", "baltic sea", "baltic", "gulf of bothnia",
    "bothnia", "english channel", "irish sea", "mid-atlantic ocean", "mid-atlantic", "mid atlantic", "western mediterranean",
    "west med", "gulf of lyon", "gulf of lyons", "tyrrhenian sea", "tyrrhenian", "tyrrhenian", "ionian sea", "ionian",
    "adriatic sea", "adriatic", "aegean sea", "aegean", "eastern mediterranean", "east med", "eastern med",
    "black sea", "mediterranean", "atlantic", "channel",
]
# 3-letter province codes used in orders ("Bud S Ser - Rum").
CODES_UNAMBIGUOUS = [
    "cly", "edi", "lvp", "yor", "nwy", "stp", "lvn", "ukr", "pru", "kie", "mun", "ruh", "bur", "tus",
    "apu", "tri", "ser", "rum", "bul", "gre", "alb", "smy", "ank", "syr", "naf", "nao", "nwg", "nth", "ska", "bot",
    "iri", "mao", "wes", "lyo", "tys", "adr", "aeg", "eas", "bla", "tyr", "trl", "vie", "bre", "pic", "swe", "lon",
]
# Codes that are also English words ("war", "bar", "con", "par"…): masked only when written in CAPITALS
# or inside an order ("Con - Ank", "F Bar", "Par S Bur"), or Capitalised in the middle of a sentence ("bounce me in Gal").
CODES_AMBIGUOUS = [
    "war", "bar", "con", "par", "den", "spa", "por", "mar", "rom", "nap", "ven", "fin", "sil", "boh", "gal",
    "bud", "ber", "mos", "sev", "arm", "tun", "bel", "hol", "hel", "bal", "eng", "ion", "wal", "gas", "pie", "age", "med",
]
GAME_TERMS = [
    "supply centers", "supply centres", "supply center", "supply centre", "scs", "sc", "armies", "army", "fleets",
    "fleet", "convoyed", "convoying", "convoys", "convoy", "dislodged", "dislodge", "bounced", "bounce", "units", "unit",
]


def _alternation(words):
    words = sorted(set(words), key=len, reverse=True)                     # longest first ("north sea" before "north")
    return "|".join(re.escape(w).replace(r"\ ", r"\s+") for w in words)


_RE_COUNTRY = re.compile(rf"\b(?:{_alternation(COUNTRIES)})\b", re.IGNORECASE)
_RE_PROVINCE = re.compile(rf"\b(?:{_alternation(PROVINCES)})\b", re.IGNORECASE)
_RE_CODE_UNAMB = re.compile(rf"\b(?:{'|'.join(CODES_UNAMBIGUOUS)})\b", re.IGNORECASE)
_AMB = "|".join(CODES_AMBIGUOUS)
_RE_CODE_AMB_CAPS = re.compile(rf"\b(?:{_AMB.upper()})\b")                                  # "CON", "WAR"
_CAP_AMB = "|".join(c.capitalize() for c in CODES_AMBIGUOUS)
_RE_CODE_AMB_ORDER = re.compile(                                                          # "Con - Ank", "F Bar", "Par S"
    rf"(?:(?<=\b[AF] )|(?<=- )|(?<=-)|(?<=> )|(?<=>)|(?<=\bS )|(?<=\bto ))\b(?:{_CAP_AMB})\b|\b(?:{_CAP_AMB})\b(?=\s*(?:-|->|>|–|\||\s+S\b|\s+H\b|\s+holds?\b|\s+holding\b))")
_RE_CODE_AMB_MIDSENTENCE = re.compile(rf"(?<=[a-z0-9,;:] )\b(?:{_CAP_AMB})\b")                # "...in Gal", "...and Sev"
_RE_GAME = re.compile(rf"\b(?:{_alternation(GAME_TERMS)})\b", re.IGNORECASE)


def mask_geography(text: str, game_terms: bool = False) -> str:
    """Replace country names/adjectives by COUNTRYTOKEN, provinces/seas and their codes by LOCTOKEN
    (and optionally army/fleet/supply center… by GAMETOKEN).

    Rule-based (no fitting), so it can be applied to all folds without leakage.
    """
    t = _RE_COUNTRY.sub("COUNTRYTOKEN", text)
    t = _RE_PROVINCE.sub("LOCTOKEN", t)
    t = _RE_CODE_AMB_ORDER.sub("LOCTOKEN", t)
    t = _RE_CODE_AMB_CAPS.sub("LOCTOKEN", t)
    t = _RE_CODE_AMB_MIDSENTENCE.sub("LOCTOKEN", t)
    t = _RE_CODE_UNAMB.sub("LOCTOKEN", t)
    if game_terms:
        t = _RE_GAME.sub("GAMETOKEN", t)
    return t


def add_text_columns(df):
    """Adds text_masked (geography) and text_masked_game (geography + game terms)."""
    df = df.copy()
    df["text_masked"] = df["text"].map(mask_geography)
    df["text_masked_game"] = df["text"].map(lambda s: mask_geography(s, game_terms=True))
    return df


# ---------------------------------------------------------------- TF-IDF and Level 0
def make_tfidf(**overrides) -> TfidfVectorizer:
    """TF-IDF with the project's settings: 1-3 grams, no stopword removal, rare/too-common n-grams dropped."""
    params = dict(token_pattern=TOKEN_PATTERN, lowercase=True, ngram_range=(1, 3), min_df=5, max_df=0.90,
                  stop_words=None, sublinear_tf=True)
    params.update(overrides)
    return TfidfVectorizer(**params)


def make_level0(model, text_col: str = "text_masked", **tfidf_overrides) -> Pipeline:
    """Level 0 = the message's words only. Input: a DataFrame with a text column (fit on Train only)."""
    features = ColumnTransformer([("words", make_tfidf(**tfidf_overrides), text_col)])
    return Pipeline([("features", features), ("model", model)])


# columns that must never be model inputs (identity of players / countries, labels, human annotations)
NEVER_FEATURES = ["id", "speaker", "receiver", "speaker_country", "receiver_country", "game_id", "conversation_id",
                  "is_lie", "receiver_suspects", "deception_quadrant", "fold", "reply_to"]
