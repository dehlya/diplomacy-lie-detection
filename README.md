# Multi-Level Conversational Deception Detection in Diplomacy

**Course:** Machine Learning — HEG Genève (Autumn 2026)
**Project title:** Multi-Level Conversational Deception Detection in Diplomacy
**Dataset:** *Deception in Diplomacy* — Cornell ConvoKit `diplomacy-corpus` (Peskov et al., ACL 2020)

> [!TIP]
> **New to the project?** Start with [`PROJECT_GUIDE.md`](PROJECT_GUIDE.md): every concept explained in plain words, then the project step by step (setup → baselines → levels 0–3 → test run → error analysis → presentation) with the grading checklist.

> [!NOTE]
> **Status (27 Nov 2026) — Milestone 1 reached:** `diplomacy_clean.csv` built and checked · `src/evaluate.py` and `src/features.py` working · Level 0 TF-IDF baseline running · leakage tests pass. See [Current results](#current-results-validation) and [Implementation notes](#implementation-notes-read-this).

---

## 1. Executive summary & professor's guidance

Our goal is to build and evaluate a **supervised binary classifier** that detects **intentional deception** (`is_lie = 1`) in strategic 1-on-1 negotiations.

Based on our professor's evaluation, our core contribution is not just training a single black-box classifier — it is conducting a **systematic multi-level ablation study** on:

- **Lexical & stylometric selection:** which words, n-grams and psycholinguistic markers signal deception versus normal strategic coordination (and avoiding game-specific noun overfitting).
- **Context window progression (Levels 0 → 3):** quantifying how much predictive signal comes from an isolated message alone compared to adding previous-turn context, speaker behavioural baselines, and game-state power asymmetry.

## 2. Dataset & ground-truth definition

**Source:** `diplomacy-corpus` — 12 full online games of *Diplomacy* (deterministic strategy game with no dice; alliances and betrayals decide the winner). See [implementation notes](#implementation-notes-read-this) for how we load it.

**Volume & pre-defined splits** (`meta.acl2020_fold`):

| Split | Conversations | Utterances | Games | Use |
| --- | --- | --- | --- | --- |
| **Train** | 184 | 13,132 | 9 (1, 2, 3, 5, 6, 7, 8, 9, 10) | fitting |
| **Validation** | 20 | 1,416 | 1 (11) | strictly for feature selection, hyper-parameters and threshold tuning |
| **Test** | 42 | 2,741 | 2 (4, 12) | locked until final evaluation |

**Labels:**
- **Target ($y$):** `is_lie = 1` when `meta.speaker_intention == False` (the sender marked the message as an intentional lie in real time); 0 otherwise.
- **Human benchmark:** `meta.receiver_perception == False` records whether the recipient suspected a lie (**22.6 % Lie-F1 on Test** — verified, see notebook 01).
- **Class imbalance:** ~95 % truth (0) vs ~5 % lie (1) — precisely 4.5 % train, 4.0 % validation, **8.8 % test**.

> [!IMPORTANT]
> **Mandatory rule:** raw accuracy (~95 %) is trivial and excluded as a primary metric. Every experiment must report **Lie-F1 (minority class), Macro-F1, PR-AUC, and Precision / Recall** — `src/evaluate.py` returns all of them.

## 3. Experimental architecture: the 4 context levels

Every team member's features and models map onto four progressive information levels, evaluated under identical Train / Val / Test splits:

| Level | Information scope | What the model sees | Research question |
| --- | --- | --- | --- |
| **0** | Isolated message (lexical only) | current text only (TF-IDF n-grams + filtered vocabulary) | Which specific words and phrases correlate with lying without any context? |
| **1** | + stylometry & politeness | Level 0 + psycholinguistic markers (hedging, reassurance lexicons, pronoun shifts, PolitenessStrategies, punctuation / length) | Do structural writing cues outperform raw vocabulary? |
| **2** | + previous-message context | Level 1 + preceding turn (`prev_text` at $t-1$), recipient's prior suspicion flag, and speaker's rolling length / politeness delta up to $t-1$ | How much does knowing what was just said — and how the speaker's style shifted — improve detection? |
| **3** | + game-state power dynamics | Level 2 + `game_score`, `score_delta` (sender − receiver), `year`, `relative_message_index` | Does the structural incentive to betray (board power asymmetry) unlock the highest catch rate? |

In code: `make_level_pipeline(level, model, mask_geo=True)` in `src/features.py` builds the exact feature set of each level.

## 4. Vocabulary & lexical filtering strategy ("what words to take into account")

A major pitfall in Diplomacy NLP is letting TF-IDF memorise board-specific proper nouns (e.g. "Munich", "Black Sea", "Galicia", "fleet") that happen to appear in a Train-set betrayal but do not generalise to Test games.

**Mandatory preprocessing & feature-selection rules**

1. **Named-entity / map-token filtering (ablation check):** compare unfiltered vocabulary vs domain-filtered vocabulary (masking European country, province and sea names with a standard Diplomacy map gazetteer) so the model learns deceptive phrasing rather than geography.
   → `mask_geography(text, game_terms=False)` · columns `text_masked`, `prev_text_masked`.
2. **Stopword handling — keep function words!** Do **not** use `stop_words="english"`. Standard stopword lists delete high-signal deception markers:
   - first-person pronouns: *I, me, my* vs *we, us, our* (psychological distancing)
   - negations & modals: *not, never, would, could, might, should* (hedging and plausible deniability)
   - intensifiers / reassurance adverbs: *honestly, truly, definitely, actually, promise, trust*
3. **Vocabulary pruning & statistical selection:** `min_df=5`, `max_df=0.90`, fitted on Train only (`make_tfidf()` defaults). Rank the top discriminative n-grams (`ngram_range=(1, 3)`) with χ², mutual information, and the log-odds ratio with Dirichlet prior (Fighting Words) — include the top 20 "lie-indicative" vs "truth-indicative" phrases in the report (notebook 02).

## 5. Strict leakage-prevention rules

- **Zero cross-game / cross-conversation leakage:** never shuffle utterances across `acl2020_fold`. Fit all vectorizers, scalers, encoders and feature selectors exclusively on Train (they live inside a sklearn `Pipeline`).
- **No raw speaker IDs:** `speaker` is dropped before training (players are game-scoped IDs) — listed in `NEVER_FEATURES`.
- **Causal rolling features only:** any speaker-baseline feature (e.g. `len_ratio_vs_own_history`) uses an expanding window shifted by 1 within `conversation_id`, so turn $t$ never peeks at future messages.
- **Checked automatically:** `python -m tests.test_leakage` truncates every conversation at a random point, rebuilds the features, and verifies that no remaining row changes.

## 6. Repository structure & setup

```text
diplomacy-lie-detection/
├── data/
│   ├── raw/                   # downloaded source files (gitignored)
│   └── processed/
│       └── diplomacy_clean.csv
├── notebooks/
│   ├── 01_eda_and_human_baseline.ipynb
│   ├── 02_lexical_selection_and_level0_1.ipynb
│   ├── 03_context_features_and_level2_3.ipynb
│   └── 04_transformer_and_error_analysis.ipynb
├── src/
│   ├── extract.py             # raw data -> clean CSV with fold splits
│   ├── features.py            # Level 0-3 feature pipeline (leak-free)
│   └── evaluate.py            # shared metrics (Lie-F1, Macro-F1, PR-AUC, threshold tuning)
├── tests/
│   └── test_leakage.py        # causality + fold + ID checks
├── results/
│   └── results.csv            # every logged run (log_result)
├── requirements.txt
└── README.md
```

**Shared environment setup**

```bash
python -m venv .venv
source .venv/bin/activate        # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
python -m spacy download en_core_web_sm          # only for ConvoKit PolitenessStrategies
python -c "import nltk; nltk.download('punkt')"
```

**Run everything (from the repo root)**

```bash
python -m src.extract          # -> data/processed/diplomacy_clean.csv (downloads raw data if missing)
python -m tests.test_leakage   # or: python -m pytest tests -q
jupyter lab notebooks/
```

**How every model is evaluated**

```python
from src.extract import load_clean
from src.features import build_features, make_level_pipeline
from src.evaluate import splits, tune_threshold, evaluate_scores, log_result
from sklearn.linear_model import LogisticRegression

df = build_features(load_clean()); train, val = splits(df)          # test locked: get_test(df, unlock=True)
pipe = make_level_pipeline(3, LogisticRegression(class_weight="balanced", C=0.1, max_iter=3000), mask_geo=True)
pipe.fit(train, train.is_lie)
s = pipe.predict_proba(val)[:, 1]
thr = tune_threshold(val.is_lie, s)                                   # threshold chosen on Validation
log_result("my model", level=3, split="Validation", metrics=evaluate_scores(val.is_lie, s, thr))
```

## 7. Team roles & deliverables

| Role | Owner | Concrete deliverables |
| --- | --- | --- |
| **1. Data Pipeline & EDA Lead** | Teammate 1 | • `src/extract.py` generating `diplomacy_clean.csv` with `acl2020_fold` ✅<br>• EDA plots: class imbalance, lie rate by year and `score_delta`, the 4 `deception_quadrant` counts (notebook 01, started)<br>• Exact human baseline (Lie-F1, precision, recall) on Test ✅ |
| **2. Lexical & Stylometry Lead (Levels 0–1)** | Teammate 2 | • Diplomacy geography / map-term filter ✅ and stopword-retention rules ✅<br>• Top deceptive vs truthful n-grams via χ² / Fighting Words (notebook 02, first version)<br>• Psycholinguistic features ✅ (pronoun ratios, hedging / reassurance counts) + ConvoKit PolitenessStrategies (hook ready, needs `convokit`); Level 0 & 1 baselines (LogisticRegression ✅, LinearSVC) |
| **3. Context, Game-State & GBDT Lead (Levels 2–3)** | Teammate 3 | • Causal `prev_text` lags ✅, previous-message suspicion ✅, expanding speaker shift ratios ✅, `score_delta` features ✅<br>• `all-MiniLM-L6-v2` embeddings (`[prev_text] [SEP] [text]`) + tabular features in LightGBM across Levels 0 → 3<br>• Validation-set threshold tuning (`tune_threshold` ✅) and SHAP plots |
| **4. Deep NLP & Evaluation Lead** | Teammate 4 | • Maintain `src/evaluate.py` ✅ so every model uses identical metrics and threshold logic<br>• Fine-tune DeBERTa-v3-small or RoBERTa-base: single-turn vs two-turn (`[prev_text] [SEP] [text]`)<br>• Final Test evaluation table across all levels; Deceived vs Cassandra error-analysis dialogues for the slides |

## 8. Timeline & milestones

| Milestone | Content | Status |
| --- | --- | --- |
| **1 — Data & baseline freeze** | `diplomacy_clean.csv` shared + `evaluate.py` locked + Level 0 TF-IDF baseline running | ✅ done 27 Nov |
| **2 — Lexical & feature ablations** | vocabulary filtering results + Level 1 & Level 2 feature tables validated on the Validation fold | first numbers in notebooks 02–03 |
| **3 — Full Level 0–3 comparison & transformer** | LightGBM + transformer trained, thresholds tuned on Validation, single final evaluation run on Test | — |
| **4 — Report & slides** | final ablation table (Levels 0 → 3 vs human baseline), top deceptive n-grams, SHAP plots, qualitative dialogue examples | — |

---

## Current results (Validation)

Same model for every level (TF-IDF + logistic regression, `class_weight="balanced"`, `C=0.1`, masked vocabulary), threshold tuned on Validation. From notebook 03; all runs are logged in `results/results.csv`.

| | Lie-F1 | Macro-F1 | PR-AUC | Precision | Recall |
| --- | --- | --- | --- | --- | --- |
| Level 0 — text | 0.148 | 0.519 | 0.083 | 0.089 | 0.429 |
| Level 1 — + style | 0.183 | 0.557 | 0.091 | 0.123 | 0.357 |
| Level 2 — + context | 0.203 | 0.590 | 0.131 | 0.348 | 0.143 |
| **Level 3 — + game state** | **0.242** | **0.607** | **0.142** | 0.279 | 0.214 |
| Human receivers (same game) | 0.082 | 0.523 | — | 0.085 | 0.080 |

> Validation has only **56 lies**: one true positive more or less moves Lie-F1 by ~0.02. Read trends, not decimals; settle close calls with `GroupKFold(groups=train.game_id)` on Train.

**First lexical findings (Train, Fighting Words z-scores, notebook 02):** lie-indicative — *solo*, *the solo*, *five way draw*, *frankly*, *I*, *and I*, *selfish*, *I really want*, *an alliance*; truth-indicative — *?*, *yeah*, *what*, *are you*, *do you*, concrete place tokens (`LOCTOKEN`, `COUNTRYTOKEN`). Liars talk about themselves and the endgame; truth-tellers ask questions and talk about concrete moves.

## Implementation notes (read this)

| Topic | Spec | What we do | Why |
| --- | --- | --- | --- |
| **Data source** | `pip install convokit`, `Corpus(filename=download("diplomacy-corpus"))` | `src/extract.py` downloads the **authors' original files** ([DenisPeskov/2020_acl_diplomacy](https://github.com/DenisPeskov/2020_acl_diplomacy)) | ConvoKit's download server had an **expired TLS certificate** (27 Nov 2026). Same 17,289 messages and folds; ConvoKit is still used optionally for PolitenessStrategies |
| **Field names** | `meta.speaker_intention`, `meta.receiver_perception`, `meta.score_delta`, `meta.acl2020_fold` | columns `speaker_intention`, `receiver_perception`, `score_delta`, `fold` (+ `is_lie`, `receiver_suspects`, `deception_quadrant`) | raw files use `sender_labels`, `receiver_labels`, `game_score_delta` |
| **Conversations** | 246 | 252 lines in the raw files, 6 empty → 246 | |
| **Test lie rate** | ~5 % | **8.8 %** (game 4: 12.5 %) | thresholds tuned on Validation (4.0 %) will be conservative on Test — say so in the report |
| **Human baseline** | ~22.5 % | **0.226 on Test**, but 0.117 on Train and 0.082 on Validation | always compare models and humans **on the same fold** |
| **"Recipient's prior suspicion flag"** (Level 2) | — | `prev_msg_suspected` (was the previous message suspected by its receiver?) and `sender_suspected_partner_before` (did the current sender suspect the partner earlier in the thread?) | causal, but they come from **receiver annotations** that a deployed system wouldn't have → report Level 2 **with and without** them |
| **Never features** | drop `speaker` | `NEVER_FEATURES` also excludes past `is_lie` labels, `receiver_suspects` of the current message, country names and IDs | target leakage |

## Reference

Denis Peskov, Benny Cheng, Ahmed Elgohary, Joe Barrow, Cristian Danescu-Niculescu-Mizil, Jordan Boyd-Graber. 2020. *It Takes Two to Lie: One to Lie, and One to Listen.* Proceedings of ACL 2020.
