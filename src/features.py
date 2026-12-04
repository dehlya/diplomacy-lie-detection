"""Level 0-3 feature pipeline (leak-free).

Levels (cumulative):
    L0  current message text only            -> TF-IDF n-grams
    L1  + stylometry / psycholinguistic cues -> counts and rates of pronouns, hedges, reassurance, negation, modals...
    L2  + previous-message context           -> TF-IDF of prev_text, previous message's suspicion flag,
                                                 sender's shift vs his own earlier messages (up to t-1)
    L3  + game state                         -> game_score, score_delta, receiver_score, year, season, turn index

Rules enforced here:
    * every thread feature uses messages strictly before t (shift(1) / expanding means within conversation_id)
    * speaker / receiver / country IDs are never features
    * vectorizers and scalers live inside a sklearn Pipeline -> fitted on Train only when you call .fit(train)

Usage:
    from src.extract import load_clean
    from src.features import build_features, make_level_pipeline
    df = build_features(load_clean())
    pipe = make_level_pipeline(level=1, model=LogisticRegression(class_weight="balanced", max_iter=2000), mask_geo=True)
    pipe.fit(train, train.is_lie); scores = pipe.predict_proba(val)[:, 1]
"""
from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------------------------------------------
# 1. Diplomacy gazetteer (standard map) — for the vocabulary-filtering ablation
# --------------------------------------------------------------------------------------
COUNTRIES = ["austria", "austria-hungary", "austro-hungarian", "england", "france", "germany", "italy", "russia", "turkey",
             "austrian", "english", "british", "britain", "french", "german", "italian", "russian", "turkish"]

PROVINCES = [
    # inland
    "bohemia", "budapest", "burgundy", "galicia", "moscow", "munich", "paris", "ruhr", "serbia", "silesia", "tyrolia",
    "tyrol", "ukraine", "vienna", "warsaw",
    # coastal
    "albania", "ankara", "apulia", "armenia", "belgium", "berlin", "brest", "bulgaria", "clyde", "constantinople",
    "denmark", "edinburgh", "finland", "gascony", "greece", "holland", "kiel", "livonia", "liverpool", "london",
    "marseilles", "marseille", "north africa", "naples", "norway", "picardy", "piedmont", "portugal", "prussia", "rome",
    "rumania", "romania", "st petersburg", "st. petersburg", "saint petersburg", "sevastopol", "smyrna", "spain",
    "sweden", "syria", "trieste", "tunis", "tunisia", "tuscany", "venice", "wales", "yorkshire",
    # seas
    "adriatic sea", "adriatic", "aegean sea", "aegean", "baltic sea", "baltic", "barents sea", "barents", "black sea",
    "eastern mediterranean", "eastern med", "english channel", "channel", "gulf of bothnia", "bothnia", "gulf of lyon",
    "gulf of lyons", "heligoland bight", "heligoland", "ionian sea", "ionian", "irish sea", "mid-atlantic ocean",
    "mid atlantic", "mid-atlantic", "north atlantic ocean", "north atlantic", "north sea", "norwegian sea", "skagerrak",
    "tyrrhenian sea", "tyrrhenian", "western mediterranean", "western med", "mediterranean", "balkans", "scandinavia",
    "iberia", "lowlands",
]
# 3-letter map codes that are NOT ordinary English words ("war", "par", "con", "den"... are left out on purpose)
PROVINCE_CODES = ["mun", "stp", "nth", "nwg", "mao", "nao", "lvp", "lvn", "tys", "gol", "adr", "aeg", "naf", "nwy",
                  "ska", "ukr", "tyr", "ruh", "ank", "smy", "bul", "rum", "kie", "sev", "bud", "edi", "cly", "apu",
                  "boh", "bur", "pic", "pru", "tus", "yor", "lon", "bre", "mos", "vie", "ber", "tri", "ven", "nap",
                  "swe", "hol", "bel", "alb", "gre", "ser", "syr", "tun", "wes", "eas", "ion", "bla", "bal", "bar",
                  "bot", "hel", "iri", "eng", "wal", "spa", "por", "fin", "gal", "sil", "arm", "con", "den", "par", "war", "mar", "rom", "gas", "pie"]
UNAMBIGUOUS_CODES = ["mun", "stp", "nth", "nwg", "mao", "nao", "lvp", "lvn", "tys", "gol", "adr", "aeg", "naf", "nwy",
                     "ska", "ukr", "tyr", "ruh", "ank", "smy", "bul", "rum", "kie", "sev", "edi", "cly", "apu", "boh",
                     "bur", "pic", "pru", "tus", "yor"]
GAME_TERMS = ["fleet", "fleets", "army", "armies", "convoy", "convoys", "convoyed", "supply center", "supply centers",
              "supply centre", "supply centres", "centers", "centres", "sc", "scs", "dmz", "build", "builds", "disband",
              "retreat", "retreats", "unit", "units"]


def _alt(words):
    return r"\b(?:" + "|".join(re.escape(w) for w in sorted(set(words), key=len, reverse=True)) + r")\b"


_COUNTRY_RE = re.compile(_alt(COUNTRIES), re.I)
_PROVINCE_RE = re.compile(_alt(PROVINCES + UNAMBIGUOUS_CODES), re.I)
_GAME_RE = re.compile(_alt(GAME_TERMS), re.I)


def mask_geography(text: str, game_terms: bool = False) -> str:
    """Replace country names by COUNTRYTOKEN, provinces / seas / unambiguous map codes by LOCTOKEN
    (and optionally units / orders by GAMETOKEN). Plain-word tokens so the TF-IDF tokenizer keeps them."""
    text = _PROVINCE_RE.sub(" LOCTOKEN ", text)
    text = _COUNTRY_RE.sub(" COUNTRYTOKEN ", text)
    if game_terms:
        text = _GAME_RE.sub(" GAMETOKEN ", text)
    return text


# --------------------------------------------------------------------------------------
# 2. Level 1 — stylometric / psycholinguistic markers of the message itself
# --------------------------------------------------------------------------------------
LEXICONS = {
    "first_sing": r"\b(i|me|my|mine|myself|i'm|im|i've|i'll|i'd)\b",
    "first_plur": r"\b(we|us|our|ours|ourselves|we're|we've|we'll|let's|lets)\b",
    "second": r"\b(you|your|yours|yourself|you're|youre|you've|you'll|you'd|u)\b",
    "third": r"\b(he|she|they|them|their|theirs|him|her|his)\b",
    "reassure": r"\b(honest|honestly|promise|promised|trust|truly|swear|definitely|certainly|guarantee|absolutely|sincerely|really|actually|believe me|of course)\b",
    "hedge": r"\b(maybe|perhaps|might|probably|possibly|guess|think|unsure|not sure|kind of|sort of|seems?)\b",
    "modal": r"\b(would|could|should|may|might|must|can)\b",
    "negation": r"\b(no|not|never|nothing|nobody|none|nor)\b|n't\b",
    "future": r"\b(will|won't|going to|gonna|plan|planning|next turn|next season|next year)\b",
    "apology": r"\b(sorry|apologi[sz]e|apologies|my bad)\b",
    "gratitude": r"\b(thanks|thank you|thx|appreciate)\b",
    "alliance": r"\b(ally|allies|alliance|together|partner|partners|deal|agreement|agree)\b",
    "threat": r"\b(attack|attacking|stab|stabbed|betray|betrayal|backstab|threat|against)\b",
}
STYLE_COUNTS = ["n_chars", "n_words", "n_sentences", "n_questions", "n_exclaims", "n_ellipsis", "n_emoji", "upper_ratio",
                "mentions_country", "mentions_province"] + [f"n_{k}" for k in LEXICONS]
_EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF☀-➿]")


def stylometric_features(text: pd.Series) -> pd.DataFrame:
    """Counts and per-word rates; uses only the message itself."""
    low = text.str.lower()
    f = pd.DataFrame(index=text.index)
    f["n_chars"] = text.str.len()
    f["n_words"] = text.str.split().str.len().fillna(0).astype(int)
    f["n_sentences"] = text.str.count(r"[.!?]+").clip(lower=1)
    f["n_questions"] = text.str.count(r"\?")
    f["n_exclaims"] = text.str.count("!")
    f["n_ellipsis"] = text.str.count(r"\.\.\.|…")
    f["n_emoji"] = text.str.count(_EMOJI_RE)
    f["upper_ratio"] = text.str.count(r"[A-Z]") / f["n_chars"].clip(lower=1)
    f["mentions_country"] = text.str.contains(_COUNTRY_RE).astype(int)
    f["mentions_province"] = text.str.contains(_PROVINCE_RE).astype(int)
    for name, pat in LEXICONS.items():
        f[f"n_{name}"] = low.str.count(pat)
    words = f["n_words"].clip(lower=1)
    for name in LEXICONS:
        f[f"rate_{name}"] = f[f"n_{name}"] / words
    f["words_per_sentence"] = f["n_words"] / f["n_sentences"]
    f["i_minus_we_rate"] = f["rate_first_sing"] - f["rate_first_plur"]           # psychological distancing
    return f


def politeness_features(df: pd.DataFrame) -> pd.DataFrame | None:
    """ConvoKit PolitenessStrategies (optional: needs `pip install convokit` + spaCy model). Returns None if unavailable."""
    try:
        from convokit import Corpus, Utterance, Speaker, TextParser, PolitenessStrategies  # noqa: F401
    except Exception:  # pragma: no cover - optional dependency
        warnings.warn("convokit not installed: PolitenessStrategies skipped")
        return None
    speakers = {s: Speaker(id=s) for s in df["speaker"].unique()}
    utts = [Utterance(id=r.id, speaker=speakers[r.speaker], conversation_id=r.conversation_id, reply_to=None, text=r.text)
            for r in df.itertuples()]
    corpus = TextParser().transform(Corpus(utterances=utts))
    corpus = PolitenessStrategies().transform(corpus, markers=False)
    feats = pd.DataFrame({u.id: u.meta["politeness_strategies"] for u in corpus.iter_utterances()}).T
    feats.columns = ["polite_" + c.replace("feature_politeness_==", "").replace("==", "") for c in feats.columns]
    return feats.reindex(df["id"]).set_index(df.index).astype(float)


# --------------------------------------------------------------------------------------
# 3. Level 2 — previous-message context and behavioural shift (strictly causal)
# --------------------------------------------------------------------------------------
SHIFT_BASES = ["n_words", "rate_first_sing", "rate_reassure", "rate_hedge", "n_questions"]


def context_features(df: pd.DataFrame) -> pd.DataFrame:
    """Needs columns from stylometric_features. Rows must be ordered by conversation then relative_message_index."""
    g = df.groupby("conversation_id", sort=False)
    f = pd.DataFrame(index=df.index)
    f["prev_text"] = g["text"].shift(1).fillna("")
    f["has_prev"] = (g.cumcount() > 0).astype(int)
    f["prev_speaker_same"] = (g["speaker"].shift(1) == df["speaker"]).astype(int)          # double-texting
    f["prev_n_words"] = g["n_words"].shift(1)
    f["gap_abs_index"] = df["absolute_message_index"] - g["absolute_message_index"].shift(1)

    # suspicion of the previous message (annotated by ITS receiver, live during the game)
    prev_sus = g["receiver_suspects"].shift(1)
    f["prev_msg_suspected"] = prev_sus.fillna(0)
    f["prev_msg_suspected_missing"] = prev_sus.isna().astype(int) * f["has_prev"]

    # last message from the OTHER player, and whether the current sender suspected the partner earlier
    prev_other, sender_suspected_before = {}, {}
    for _, grp in g:
        last_text, suspected = {}, {}
        for idx, spk, rcv, txt, sus in zip(grp.index, grp["speaker"], grp["receiver"], grp["text"], grp["receiver_suspects"]):
            other = [t for s, t in last_text.items() if s != spk]
            prev_other[idx] = other[0] if other else ""
            sender_suspected_before[idx] = int(suspected.get(spk, 0))       # spk as receiver earlier in this thread
            last_text[spk] = txt
            if sus == 1:
                suspected[rcv] = 1                                         # receiver of this message suspected it
    f["prev_other_text"] = pd.Series(prev_other)
    f["context_text"] = f["prev_other_text"] + " [SEP] " + df["text"]
    f["sender_suspected_partner_before"] = pd.Series(sender_suspected_before)

    # sender's own history in this thread: expanding mean up to t-1, then shift = current - past mean
    gs = df.groupby(["conversation_id", "speaker"], sort=False)
    f["speaker_msgs_before_in_thread"] = gs.cumcount()
    for col in SHIFT_BASES:
        past = gs[col].transform(lambda s: s.shift(1).expanding().mean())
        f[f"{col}_past_mean"] = past
        f[f"{col}_shift"] = (df[col] - past).fillna(0)
    f["len_ratio_vs_own_history"] = (df["n_words"] / f["n_words_past_mean"]).replace([np.inf, -np.inf], np.nan)
    return f


# --------------------------------------------------------------------------------------
# 4. Level 3 — game state at the time of the message
# --------------------------------------------------------------------------------------
def game_state_features(df: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)
    f["game_score"] = df["game_score"]
    f["score_delta"] = df["score_delta"]
    f["receiver_score"] = df["game_score"] - df["score_delta"]
    f["year"] = df["year"]
    f["season_idx"] = df["season"].map({"Spring": 0, "Fall": 1, "Winter": 2})
    f["game_time"] = (df["year"] - 1901) * 3 + f["season_idx"]
    f["relative_message_index"] = df["relative_message_index"]
    f["sender_stronger"] = (df["score_delta"] > 0).astype(int)
    return f


# --------------------------------------------------------------------------------------
# 5. Assemble + column lists per level
# --------------------------------------------------------------------------------------
def build_features(df: pd.DataFrame, politeness: bool = False) -> pd.DataFrame:
    """Return df + every feature column (all levels). Safe to compute on all folds at once: every feature is either
    per-message or causal within a conversation, and no conversation crosses folds."""
    df = df.sort_values(["game_id", "conversation_id", "relative_message_index"]).reset_index(drop=True).copy()
    df["text"] = df["text"].fillna("")
    style = stylometric_features(df["text"])
    out = pd.concat([df, style], axis=1)
    if politeness:
        pol = politeness_features(out)
        if pol is not None:
            out = pd.concat([out, pol], axis=1)
    out = pd.concat([out, context_features(out), game_state_features(df).drop(columns=["game_score", "score_delta", "year", "relative_message_index"])], axis=1)
    out["text_masked"] = out["text"].map(mask_geography)
    out["prev_text_masked"] = out["prev_text"].map(mask_geography)
    return out


STYLE_FEATURES = STYLE_COUNTS + [f"rate_{k}" for k in LEXICONS] + ["words_per_sentence", "i_minus_we_rate"]
CONTEXT_FEATURES = ["has_prev", "prev_speaker_same", "prev_n_words", "gap_abs_index", "prev_msg_suspected",
                    "prev_msg_suspected_missing", "sender_suspected_partner_before", "speaker_msgs_before_in_thread",
                    "len_ratio_vs_own_history"] + [f"{c}_shift" for c in SHIFT_BASES]
GAME_FEATURES = ["game_score", "score_delta", "receiver_score", "year", "season_idx", "game_time",
                 "relative_message_index", "sender_stronger"]

NEVER_FEATURES = ["id", "fold", "game_id", "conversation_id", "speaker", "receiver", "speaker_country", "receiver_country",
                  "reply_to", "absolute_message_index", "is_lie", "speaker_intention", "receiver_perception",
                  "receiver_suspects", "deception_quadrant"]


def tabular_columns(level: int, df: pd.DataFrame | None = None) -> list[str]:
    cols = []
    if level >= 1:
        cols += STYLE_FEATURES
        if df is not None:
            cols += [c for c in df.columns if c.startswith("polite_")]
    if level >= 2:
        cols += CONTEXT_FEATURES
    if level >= 3:
        cols += GAME_FEATURES
    return cols


def text_columns(level: int, mask_geo: bool = True) -> list[str]:
    cur, prev = ("text_masked", "prev_text_masked") if mask_geo else ("text", "prev_text")
    return [cur] if level < 2 else [cur, prev]


def make_tfidf(**overrides) -> TfidfVectorizer:
    """Project defaults: 1-3 grams, min_df=5, max_df=0.90, NO stopword removal (function words carry signal)."""
    params = dict(ngram_range=(1, 3), min_df=5, max_df=0.90, lowercase=True, stop_words=None, sublinear_tf=True,
                  token_pattern=r"(?u)\b[\w']+\b|[!?]")
    params.update(overrides)
    return TfidfVectorizer(**params)


def make_level_pipeline(level: int, model, mask_geo: bool = True, df: pd.DataFrame | None = None,
                        tfidf_kwargs: dict | None = None, prev_tfidf_kwargs: dict | None = None) -> Pipeline:
    """One sklearn Pipeline per level: everything (vectorizers, imputer, scaler) is fitted on whatever you .fit() it on."""
    tfidf_kwargs = tfidf_kwargs or {}
    tcols = text_columns(level, mask_geo)
    parts = [("text", make_tfidf(**tfidf_kwargs), tcols[0])]
    if level >= 2:
        parts.append(("prev_text", make_tfidf(**(prev_tfidf_kwargs or {"ngram_range": (1, 2), "min_df": 5})), tcols[1]))
    num = tabular_columns(level, df)
    if num:
        parts.append(("tabular", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num))
    return Pipeline([("features", ColumnTransformer(parts, remainder="drop", sparse_threshold=1.0)), ("model", model)])
