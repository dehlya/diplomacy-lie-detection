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


# ---------------------------------------------------------------- Level 1: style (stylometry)
# Word lists (lowercase). Multi-word entries are matched as phrases. Apostrophes are normalised (’ → ').
LEXICONS = {
    "first_sing":  ["i", "me", "my", "mine", "myself", "i'm", "im", "i'll", "i've", "i'd"],
    "first_plur":  ["we", "us", "our", "ours", "ourselves", "we're", "we'll", "we've", "let's", "lets"],
    "second":      ["you", "your", "yours", "yourself", "you're", "you'll", "you've", "u", "ur"],
    "third":       ["he", "she", "him", "her", "his", "hers", "they", "them", "their", "theirs", "they're"],
    "reassure":    ["honestly", "honest", "promise", "promised", "trust", "truly", "swear", "sincerely", "frankly",
                    "genuinely", "believe me", "really", "definitely", "absolutely", "certainly", "seriously"],
    "hedge":       ["maybe", "perhaps", "probably", "possibly", "might", "think", "guess", "seems", "likely",
                    "unsure", "not sure", "sort of", "kind of", "kinda", "i suppose"],
    "modal":       ["would", "could", "should", "can", "will", "may", "must", "shall"],
    "negation":    ["not", "no", "never", "nothing", "none", "nobody", "neither", "nor", "don't", "dont", "can't", "cant",
                    "won't", "wont", "isn't", "aren't", "wasn't", "weren't", "didn't", "doesn't", "wouldn't",
                    "couldn't", "shouldn't", "haven't", "hasn't", "hadn't", "ain't"],
    "future":      ["will", "going to", "gonna", "plan", "planning", "next", "soon", "later", "tomorrow", "future"],
    "apology":     ["sorry", "apologize", "apologise", "apologies", "my bad", "regret"],
    "gratitude":   ["thanks", "thank", "thx", "ty", "appreciate", "appreciated", "grateful"],
    "alliance":    ["ally", "allies", "alliance", "together", "team", "partner", "partners", "friend", "friends",
                    "deal", "agreement", "cooperate", "cooperation", "working with"],
    "threat":      ["attack", "attacking", "stab", "stabbed", "betray", "betrayed", "backstab", "kill", "destroy",
                    "war", "against", "hostile", "enemy", "punish"],
    "agreement":   ["yes", "yeah", "yep", "yup", "sure", "ok", "okay", "agreed", "agree", "sounds good", "deal", "alright"],
}
_WORD = re.compile(r"[a-z0-9']+")
_LEX_RE = {name: re.compile(r"(?<![a-z0-9'])(?:" + "|".join(re.escape(w) for w in sorted(ws, key=len, reverse=True))
                            + r")(?![a-z0-9'])") for name, ws in LEXICONS.items()}
_RE_EMOJI = re.compile(f"[{EMOJI}]")

STYLE_FEATURES = (["log_words", "log_chars", "n_lines", "n_sentences", "avg_word_len", "words_per_sentence",
                   "n_question", "n_exclam", "has_question", "n_ellipsis", "n_emoji", "caps_ratio", "allcaps_words",
                   "loc_rate", "country_rate"]
                  + [f"{k}_rate" for k in LEXICONS])


def stylometric_features(df):
    """One row of style features per message (Level 1). Computed from the message alone → no leakage.

    Counts of lexicon words are divided by the number of words (rates), so long messages don't dominate.
    """
    import numpy as np
    import pandas as pd

    rows = []
    for raw, masked, n_lines in zip(df["text"], df["text_masked"], df["n_lines"]):
        t = raw.replace("’", "'").replace("‘", "'")
        low = t.lower()
        words = _WORD.findall(low)
        n = max(len(words), 1)
        letters = [c for c in t if c.isalpha()]
        sentences = max(len(re.findall(r"[.!?]+(?:\s|$)", t)), 1)
        r = {
            "log_words": np.log1p(len(words)), "log_chars": np.log1p(len(t)), "n_lines": n_lines,
            "n_sentences": sentences, "avg_word_len": np.mean([len(w) for w in words]) if words else 0.0,
            "words_per_sentence": len(words) / sentences,
            "n_question": t.count("?"), "n_exclam": t.count("!"), "has_question": int("?" in t),
            "n_ellipsis": len(re.findall(r"\.\.\.|…", t)), "n_emoji": len(_RE_EMOJI.findall(t)),
            "caps_ratio": sum(c.isupper() for c in letters) / max(len(letters), 1),
            "allcaps_words": sum(1 for w in re.findall(r"\b[A-Z]{2,}\b", t) if w not in ("I", "OK")),
            "loc_rate": masked.count("LOCTOKEN") / n, "country_rate": masked.count("COUNTRYTOKEN") / n,
        }
        for k, rx in _LEX_RE.items():
            r[f"{k}_rate"] = len(rx.findall(low)) / n
        rows.append(r)
    return pd.DataFrame(rows, index=df.index)[STYLE_FEATURES]


def add_style_columns(df):
    """Adds the STYLE_FEATURES columns (needs text_masked → call add_text_columns first)."""
    st = stylometric_features(df)
    return df.join(st.drop(columns=[c for c in st.columns if c in df.columns]))   # n_lines already exists


def make_level1(model, text_col: str = "text_masked_game", use_words: bool = True, use_style: bool = True,
                style_cols=None, **tfidf_overrides) -> Pipeline:
    """Level 1 = words (TF-IDF) + style features (standardised). use_words=False → style only."""
    from sklearn.preprocessing import StandardScaler

    parts = []
    if use_words:
        parts.append(("words", make_tfidf(**tfidf_overrides), text_col))
    if use_style:
        parts.append(("style", StandardScaler(), list(style_cols or STYLE_FEATURES)))
    return Pipeline([("features", ColumnTransformer(parts)), ("model", model)])


# ---------------------------------------------------------------- Level 2: context (past messages only)
CONTEXT_FEATURES = [
    "is_first_msg",            # first message of the conversation
    "prev_same_speaker",       # the sender also wrote the previous message (double-texting)
    "own_run",                 # how many own messages in a row right before this one
    "log_gap_abs",             # log(1 + messages sent in the whole game since the previous message of this chat)
    "log_conv_pos",            # log(1 + messages before this one in the conversation)
    "own_share_so_far",        # share of the conversation so far written by the sender
    "len_shift",               # log_words − sender's mean log_words in this conversation so far
    "i_shift",                 # first_sing_rate − sender's mean so far in this conversation
    "q_shift",                 # has_question − sender's mean so far in this conversation
    "len_shift_game",          # log_words − sender's mean over all their earlier messages in the game
    "reply_len_ratio",         # log_words − log_words of the partner's last message
    "partner_asked_question",  # the partner's last message contained "?"
    "partner_last_len",        # log_words of the partner's last message
]
SUSPICION_FEATURES = [         # from receiver annotations of EARLIER messages — reported with and without
    "prev_msg_suspected",                # the previous message of the chat was suspected by its receiver
    "prev_msg_suspected_missing",        # … that annotation is missing
    "sender_suspected_partner_before",   # the sender (as receiver) already suspected one of the partner's messages
    "sender_suspect_share",              # share of the partner's earlier messages the sender suspected
]


def context_features(df):
    """Level 2 features. Every value uses only messages sent BEFORE the current one (never labels).

    Needs text_masked_game (add_text_columns) and the style columns (add_style_columns).
    Returns a DataFrame with CONTEXT_FEATURES + SUSPICION_FEATURES + prev_text + prev_partner_text.
    """
    import numpy as np
    import pandas as pd

    out = {}
    d = df.sort_values(["conversation_id", "relative_message_index"])
    for _, g in d.groupby("conversation_id", sort=False):
        last_text = {}                          # speaker -> last masked text
        last_len, last_q = {}, {}               # speaker -> log_words / has '?' of their last message
        own_n = {}; own_len = {}; own_i = {}; own_q = {}   # running sums per speaker
        suspicions = {}                         # speaker (as receiver) -> list of their 0/1 annotations so far
        prev = None                             # previous row of this conversation
        n_before = 0; run = 0
        for idx, r in zip(g.index, g.itertuples(index=False)):
            s, partner = r.speaker, r.receiver
            n = own_n.get(s, 0)
            row = {
                "is_first_msg": int(prev is None),
                "prev_same_speaker": int(prev is not None and prev.speaker == s),
                "own_run": run if (prev is not None and prev.speaker == s) else 0,
                "log_gap_abs": np.log1p(r.absolute_message_index - prev.absolute_message_index) if prev is not None else 0.0,
                "log_conv_pos": np.log1p(n_before),
                "own_share_so_far": n / n_before if n_before else 0.5,
                "len_shift": r.log_words - own_len[s] / n if n else 0.0,
                "i_shift": r.first_sing_rate - own_i[s] / n if n else 0.0,
                "q_shift": r.has_question - own_q[s] / n if n else 0.0,
                "reply_len_ratio": r.log_words - last_len[partner] if partner in last_len else 0.0,
                "partner_asked_question": last_q.get(partner, 0),
                "partner_last_len": last_len.get(partner, 0.0),
                "prev_text": prev.text_masked_game if prev is not None else "",
                "prev_partner_text": last_text.get(partner, ""),
            }
            sus = suspicions.get(s, [])
            row["prev_msg_suspected"] = int(prev is not None and prev.receiver_suspects == 1)
            row["prev_msg_suspected_missing"] = int(prev is None or pd.isna(prev.receiver_suspects))
            row["sender_suspected_partner_before"] = int(any(v == 1 for v in sus))
            row["sender_suspect_share"] = float(np.mean(sus)) if sus else 0.0
            out[idx] = row
            # ---- update the running state with the current message (used only by LATER messages)
            run = run + 1 if (prev is not None and prev.speaker == s) else 1
            own_n[s] = n + 1
            own_len[s] = own_len.get(s, 0.0) + r.log_words
            own_i[s] = own_i.get(s, 0.0) + r.first_sing_rate
            own_q[s] = own_q.get(s, 0.0) + r.has_question
            last_text[s], last_len[s], last_q[s] = r.text_masked_game, r.log_words, r.has_question
            if not pd.isna(r.receiver_suspects):                    # the partner's annotation of THIS message
                suspicions.setdefault(partner, []).append(int(r.receiver_suspects))
            prev = r; n_before += 1
    res = pd.DataFrame.from_dict(out, orient="index").loc[df.index]
    # sender's verbosity over the whole game so far (all their conversations, by absolute message order)
    gd = df.sort_values(["game_id", "absolute_message_index"])
    game_mean = gd.groupby(["game_id", "speaker"]).log_words.transform(lambda x: x.shift(1).expanding().mean())
    res["len_shift_game"] = (df.log_words - game_mean.loc[df.index]).fillna(0.0)
    return res[CONTEXT_FEATURES + SUSPICION_FEATURES + ["prev_text", "prev_partner_text"]]


def add_context_columns(df):
    return df.join(context_features(df))


def make_level2(model, context_cols=None, use_prev_text: bool = True, use_words: bool = True,
                text_col: str = "text_masked_game", prev_col: str = "prev_partner_text") -> Pipeline:
    """Level 2 = Level 1 (words + length) + the partner's previous message (2nd TF-IDF) + context features."""
    from sklearn.preprocessing import StandardScaler

    num = ["log_words"] + list(CONTEXT_FEATURES if context_cols is None else context_cols)
    parts = []
    if use_words:
        parts.append(("words", make_tfidf(), text_col))
    if use_prev_text:
        parts.append(("prev_words", make_tfidf(ngram_range=(1, 2)), prev_col))
    if num:
        parts.append(("numeric", StandardScaler(), num))
    return Pipeline([("features", ColumnTransformer(parts)), ("model", model)])


# columns that must never be model inputs (identity of players / countries, labels, human annotations)
NEVER_FEATURES = ["id", "speaker", "receiver", "speaker_country", "receiver_country", "game_id", "conversation_id",
                  "is_lie", "receiver_suspects", "deception_quadrant", "fold", "reply_to"]
