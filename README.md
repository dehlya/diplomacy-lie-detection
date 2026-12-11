# Multi-Level Conversational Deception Detection in Diplomacy

**Course:** Machine Learning — HEG Genève (Autumn 2026)
**Project title:** Multi-Level Conversational Deception Detection in Diplomacy
**Dataset:** *Deception in Diplomacy* — Cornell ConvoKit `diplomacy-corpus` (Peskov et al., ACL 2020)

> [!TIP]
> **New to the project?** Start with [`PROJECT_GUIDE.md`](PROJECT_GUIDE.md): every concept explained in plain words, then the project step by step (setup → baselines → levels 0–3 → test run → error analysis → presentation) with the grading checklist.

> [!NOTE]
> **Status (10 Dec 2026):** data import and cleaning ✅ · data exploration ✅ (`notebooks/01_eda.ipynb`, findings in [`EDA_FINDINGS.md`](EDA_FINDINGS.md)) · evaluation code + baselines ✅ (`src/evaluate.py`, `notebooks/02_baselines.ipynb`; Lie-F1 to beat: **0.082** Validation / **0.226** Test, humans). word analysis + Level 0 ✅ (`notebooks/03_words_and_level0.ipynb`: Lie-F1 **0.137** on Validation). Level 1 ✅ (`notebooks/04_level1_style.ipynb`: style adds little beyond words except length; words + length PR-AUC **0.098**). Level 2 ✅ (`notebooks/05_level2_context.ipynb`: Validation PR-AUC **0.135**, Lie-F1 **0.164**; with annotations 0.173 / 0.200). **Next:** Level 3 (game state) + LightGBM. What is left to do: [`CHECKLIST.md`](CHECKLIST.md).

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
- **Human benchmark:** `meta.receiver_perception == False` records whether the recipient suspected a lie (**22.6 % Lie-F1 on Test**, recomputed from our clean data).
- **Class imbalance:** ~95 % truth (0) vs ~5 % lie (1) — precisely 4.5 % train, 4.0 % validation, **8.8 % test**.

> [!IMPORTANT]
> **Mandatory rule:** raw accuracy (~95 %) is trivial and excluded as a primary metric. Every experiment must report **Lie-F1 (minority class), Macro-F1, PR-AUC, and Precision / Recall** — `src/evaluate.py` (to write) must return all of them.

## 3. Experimental architecture: the 4 context levels

Every team member's features and models map onto four progressive information levels, evaluated under identical Train / Val / Test splits:

| Level | Information scope | What the model sees | Research question |
| --- | --- | --- | --- |
| **0** | Isolated message (lexical only) | current text only (TF-IDF n-grams + filtered vocabulary) | Which specific words and phrases correlate with lying without any context? |
| **1** | + stylometry & politeness | Level 0 + psycholinguistic markers (hedging, reassurance lexicons, pronoun shifts, PolitenessStrategies, punctuation / length) | Do structural writing cues outperform raw vocabulary? |
| **2** | + previous-message context | Level 1 + preceding turn (`prev_text` at $t-1$), recipient's prior suspicion flag, and speaker's rolling length / politeness delta up to $t-1$ | How much does knowing what was just said — and how the speaker's style shifted — improve detection? |
| **3** | + game-state power dynamics | Level 2 + `game_score`, `score_delta` (sender − receiver), `year`, `relative_message_index` | Does the structural incentive to betray (board power asymmetry) unlock the highest catch rate? |

To build: `make_level_pipeline(level, model, mask_geo=True)` in `src/features.py`, which builds the exact feature set of each level.

## 4. Vocabulary & lexical filtering strategy ("what words to take into account")

A major pitfall in Diplomacy NLP is letting TF-IDF memorise board-specific proper nouns (e.g. "Munich", "Black Sea", "Galicia", "fleet") that happen to appear in a Train-set betrayal but do not generalise to Test games.

**Mandatory preprocessing & feature-selection rules**

1. **Named-entity / map-token filtering (ablation check):** compare unfiltered vocabulary vs domain-filtered vocabulary (masking European country, province and sea names with a standard Diplomacy map gazetteer) so the model learns deceptive phrasing rather than geography.
   → to build: `mask_geography(text, game_terms=False)` · columns `text_masked`, `prev_text_masked`.
2. **Stopword handling — keep function words!** Do **not** use `stop_words="english"`. Standard stopword lists delete high-signal deception markers:
   - first-person pronouns: *I, me, my* vs *we, us, our* (psychological distancing)
   - negations & modals: *not, never, would, could, might, should* (hedging and plausible deniability)
   - intensifiers / reassurance adverbs: *honestly, truly, definitely, actually, promise, trust*
3. **Vocabulary pruning & statistical selection:** `min_df=5`, `max_df=0.90`, fitted on Train only. Rank the top discriminative n-grams (`ngram_range=(1, 3)`) with χ², mutual information, and the log-odds ratio with Dirichlet prior (Fighting Words) — include the top 20 "lie-indicative" vs "truth-indicative" phrases in the report (notebook 02).

## 5. Strict leakage-prevention rules

- **Zero cross-game / cross-conversation leakage:** never shuffle utterances across `acl2020_fold`. Fit all vectorizers, scalers, encoders and feature selectors exclusively on Train (they live inside a sklearn `Pipeline`).
- **No raw speaker IDs:** `speaker` is dropped before training (players are game-scoped IDs) — keep them in a `NEVER_FEATURES` list.
- **Causal rolling features only:** any speaker-baseline feature (e.g. `len_ratio_vs_own_history`) must use an expanding window shifted by 1 within `conversation_id`, so turn $t$ never peeks at future messages.
- **To check automatically:** write `tests/test_leakage.py`, which truncates every conversation at a random point, rebuilds the features, and verifies that no remaining row changes.

## 6. Repository structure & setup

```text
diplomacy-lie-detection/
├── data/
│   ├── raw/                   # downloaded source files (gitignored)
│   └── processed/
│       └── diplomacy_clean.csv
├── notebooks/
│   ├── 01_eda.ipynb             # ✅ data visualisation (36 figures → results/figures/)
│   ├── 02_baselines.ipynb       # ✅ evaluation code demo + baselines (always truth/lie, random, humans)
│   ├── 03_words_and_level0.ipynb # ✅ word analysis (Fighting Words, robustness, chi2) + Level 0 model + one-change-at-a-time TF-IDF comparisons
│   ├── 04_level1_style.ipynb    # ✅ Level 1: style features, with/without word lists, words + length
│   ├── 05_level2_context.ipynb  # ✅ Level 2: context features, with/without annotations, feature-family ablation, ladder L0→L2
│   ├── 06_roc_auc_curves.ipynb  # ✅ ROC / PR curves and AUC per level (Validation + per game group)
│   ├── 07_level3_game_state.ipynb           # TO BUILD
│   └── 08_test_run_and_error_analysis.ipynb     # TO BUILD
├── src/
│   ├── extract.py             # ✅ raw data -> clean CSV with fold splits
│   ├── evaluate.py            # ✅ shared metrics, threshold tuning, splits + Test lock, baselines, results log
│   ├── plotstyle.py           # ✅ shared chart colours and style
│   └── features.py            # ✅ tokenizer, geography masking, TF-IDF, Level 0, Level 1 style, Level 2 context · Level 3 TO BUILD
├── tests/
│   ├── test_evaluate.py       # ✅ python -m tests.test_evaluate
│   └── test_leakage.py        # ✅ cut games at random moments → features unchanged; folds; no IDs
├── results/
│   ├── figures/               # ✅ EDA figures for the slides
│   └── results.csv            # ✅ every logged run (log_result) — baselines so far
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
jupyter lab
```

**How every model will be evaluated** (planned API — these helpers are to write)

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
| **1. Data Pipeline & EDA Lead** | Teammate 1 | • `src/extract.py` generating `diplomacy_clean.csv` with `acl2020_fold` ✅<br>• EDA plots: class imbalance, lie rate by year and `score_delta`, the 4 `deception_quadrant` counts (notebook 01)<br>• Exact human baseline (Lie-F1, precision, recall) on Test |
| **2. Lexical & Stylometry Lead (Levels 0–1)** | Teammate 2 | • Diplomacy geography / map-term filter and stopword-retention rules<br>• Top deceptive vs truthful n-grams via χ² / Fighting Words (notebook 02)<br>• Psycholinguistic features (pronoun ratios, hedging / reassurance counts) + ConvoKit PolitenessStrategies; Level 0 & 1 baselines (LogisticRegression, LinearSVC) |
| **3. Context, Game-State & GBDT Lead (Levels 2–3)** | Teammate 3 | • Causal `prev_text` lags, previous-message suspicion, expanding speaker shift ratios, `score_delta` features<br>• `all-MiniLM-L6-v2` embeddings (`[prev_text] [SEP] [text]`) + tabular features in LightGBM across Levels 0 → 3<br>• Validation-set threshold tuning (`tune_threshold`) and SHAP plots |
| **4. Deep NLP & Evaluation Lead** | Teammate 4 | • Write and maintain `src/evaluate.py` so every model uses identical metrics and threshold logic<br>• Fine-tune DeBERTa-v3-small or RoBERTa-base: single-turn vs two-turn (`[prev_text] [SEP] [text]`)<br>• Final Test evaluation table across all levels; Deceived vs Cassandra error-analysis dialogues for the slides |

## 8. Timeline & milestones

| Milestone | Content | Status |
| --- | --- | --- |
| **1 — Data & baseline freeze** | `diplomacy_clean.csv` shared + `evaluate.py` locked + Level 0 TF-IDF baseline running | data ✅ · `evaluate.py` and Level 0 to build |
| **2 — Lexical & feature ablations** | vocabulary filtering results + Level 1 & Level 2 feature tables validated on the Validation fold | — |
| **3 — Full Level 0–3 comparison & transformer** | LightGBM + transformer trained, thresholds tuned on Validation, single final evaluation run on Test | — |
| **4 — Report & slides** | final ablation table (Levels 0 → 3 vs human baseline), top deceptive n-grams, SHAP plots, qualitative dialogue examples | — |

---

## Implementation notes (read this)

| Topic | Spec | What we do | Why |
| --- | --- | --- | --- |
| **Data source** | `pip install convokit`, `Corpus(filename=download("diplomacy-corpus"))` | `src/extract.py` downloads the **authors' original files** ([DenisPeskov/2020_acl_diplomacy](https://github.com/DenisPeskov/2020_acl_diplomacy)) | ConvoKit's download server had an **expired TLS certificate** (27 Nov 2026). Same 17,289 messages and folds; ConvoKit is still used optionally for PolitenessStrategies |
| **Field names** | `meta.speaker_intention`, `meta.receiver_perception`, `meta.score_delta`, `meta.acl2020_fold` | columns `is_lie` (= not `speaker_intention`), `receiver_suspects` (= not `receiver_perception`), `score_delta`, `fold`, `deception_quadrant` | raw files use `sender_labels`, `receiver_labels`, `game_score_delta`; the two original label columns are dropped because they are exact opposites of `is_lie` / `receiver_suspects` (one of them is the target itself → leakage risk) |
| **Line breaks in messages** | — | 813 messages (mostly order lists like `Con - Ank`) had line breaks: joined with ` \| ` and the original count kept in `n_lines`; CSV saved as UTF-8 with BOM | one CSV line = one message, so the file opens correctly in Excel and editors |
| **Conversations** | 246 | 252 lines in the raw files, 6 empty → 246 | |
| **Test lie rate** | ~5 % | **8.8 %** (game 4: 12.5 %) | thresholds tuned on Validation (4.0 %) will be conservative on Test — say so in the report |
| **Human baseline** | ~22.5 % | **0.226 on Test**, but 0.117 on Train and 0.082 on Validation | always compare models and humans **on the same fold** |
| **"Recipient's prior suspicion flag"** (Level 2) | — | planned: `prev_msg_suspected` (was the previous message suspected by its receiver?) and `sender_suspected_partner_before` (did the current sender suspect the partner earlier in the thread?) | causal, but they come from **receiver annotations** that a deployed system wouldn't have → report Level 2 **with and without** them |
| **Never features** | drop `speaker` | `NEVER_FEATURES` must also exclude past `is_lie` labels, `receiver_suspects` of the current message, country names and IDs | target leakage |

## Reference

Denis Peskov, Benny Cheng, Ahmed Elgohary, Joe Barrow, Cristian Danescu-Niculescu-Mizil, Jordan Boyd-Graber. 2020. *It Takes Two to Lie: One to Lie, and One to Listen.* Proceedings of ACL 2020.
