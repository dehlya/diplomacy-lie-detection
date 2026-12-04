# Project guide — explanations and step-by-step

> **Where we are (4 Dec):** only the **data import and cleaning** exist (`src/extract.py` → `data/processed/diplomacy_clean.csv`). Everything else — features, evaluation code, leakage tests, notebooks, models — is **to build**, following Part B from Step 1. Function names in this guide (`build_features`, `make_level_pipeline`, `evaluate_scores`, `tune_threshold`, …) are the **planned** names, not existing code.

This guide explains **what** we are doing and **why**, then walks through the project **step by step**, from installing the repo to presenting on 18 December. The technical spec (levels, rules, roles) is in [`README.md`](README.md); this file is the "how to go through it" companion.

**Contents**

- [Part A — Explanations](#part-a--explanations)
  - [A1. The task in one paragraph](#a1-the-task-in-one-paragraph)
  - [A2. The data](#a2-the-data)
  - [A3. Labels and the four quadrants](#a3-labels-and-the-four-quadrants)
  - [A4. Why accuracy is useless here, and what we measure instead](#a4-why-accuracy-is-useless-here-and-what-we-measure-instead)
  - [A5. Train / Validation / Test, and why we split by game](#a5-train--validation--test-and-why-we-split-by-game)
  - [A6. Data leakage — the traps in this dataset](#a6-data-leakage--the-traps-in-this-dataset)
  - [A7. The four context levels](#a7-the-four-context-levels)
  - [A8. The features, in plain words](#a8-the-features-in-plain-words)
  - [A9. The models, from simple to complex](#a9-the-models-from-simple-to-complex)
  - [A10. The decision threshold](#a10-the-decision-threshold)
  - [A11. Reading the results honestly](#a11-reading-the-results-honestly)
  - [A12. How the code is organised](#a12-how-the-code-is-organised)
- [Part B — Step by step](#part-b--step-by-step)
- [Part C — Presentation and grading checklist](#part-c--presentation-and-grading-checklist)
- [Part D — FAQ and pitfalls](#part-d--faq-and-pitfalls)

---

## Part A — Explanations

### A1. The task in one paragraph

In the board game *Diplomacy*, seven players negotiate in private 1-on-1 chats, form alliances and betray each other — there is no dice, so **words are the whole game**. While playing, every sender marked each of their own messages as **truthful or a lie**, and every receiver marked whether they **believed** it. We train a classifier that reads a message (and, step by step, its context) and predicts **`is_lie`**: was this message an intentional lie? Our contribution, as asked by the professor, is an **ablation study**: *which words and writing cues give lies away*, and *how much each extra layer of context* (style → previous message → game situation) improves detection.

### A2. The data

| | |
| --- | --- |
| Source | Peskov et al., *It Takes Two to Lie: One to Lie, and One to Listen*, ACL 2020 |
| Size | **17,289 messages** in **246 conversations** from **12 games** |
| One row | one message: who sent it, to whom, in which conversation and game, its text, both labels, the game state (sender's supply centres, gap with the receiver, year, season) |
| File | `data/processed/diplomacy_clean.csv` (built by `python -m src.extract`) |

A **conversation** = all messages between two countries in one game (e.g. `Game1-germany-italy`). A **game** has many conversations happening in parallel.

### A3. Labels and the four quadrants

| Column | Meaning |
| --- | --- |
| `is_lie` | **our target**: 1 if the sender marked the message as a lie (the raw `sender_labels` is False) |
| `receiver_suspects` | 1 if the receiver thought it was a lie, 0 if they believed it, empty if they didn't annotate (~9 %) |
| `deception_quadrant` | the combination of both: |

| | receiver believed | receiver suspected |
| --- | --- | --- |
| **truth** | Straightforward | **Cassandra** (unjustified suspicion) |
| **lie** | **Deceived** (successful lie) | **Caught** (failed lie) |

`receiver_suspects` gives us the **human baseline**: use the receivers' suspicion as if it were a model's prediction, and compute its scores.

### A4. Why accuracy is useless here, and what we measure instead

Only about **5 %** of messages are lies. A "model" that always answers *truth* is right 95 % of the time — and catches **zero** lies. So we never judge a model by accuracy.

All our metrics come from the **confusion matrix** of the lie class:

| | predicted truth | predicted lie |
| --- | --- | --- |
| **truly truth** | TN | FP (false alarm) |
| **truly lie** | FN (missed lie) | TP (caught lie) |

| Metric | Formula | Plain meaning |
| --- | --- | --- |
| **Precision** | TP / (TP + FP) | of the messages we flag as lies, how many really are |
| **Recall** | TP / (TP + FN) | of the real lies, how many we catch |
| **Lie-F1** (main metric) | 2·P·R / (P + R) | one number balancing both; 0 if either is 0 |
| **Macro-F1** | mean of the F1 of class "lie" and class "truth" | overall balance between the two classes |
| **PR-AUC** | area under the precision–recall curve | quality of the model's *scores*, over all thresholds; random ≈ the lie rate (0.04–0.09) |

sklearn has them all (`precision_score`, `recall_score`, `f1_score(pos_label=1)`, `f1_score(average="macro")`, `average_precision_score`). Wrap them in one helper, `evaluate_scores(y_true, scores, threshold)` in `src/evaluate.py` (Step 2), so everyone computes them the same way.

### A5. Train / Validation / Test, and why we split by game

| Fold | Games | Messages | Lie rate | Used for |
| --- | --- | --- | --- | --- |
| **Train** | 1, 2, 3, 5, 6, 7, 8, 9, 10 | 13,132 | 4.5 % | fitting models |
| **Validation** | 11 | 1,416 | 4.0 % | choosing features, settings, thresholds — **comparing** models |
| **Test** | 4, 12 | 2,741 | **8.8 %** | **one final run** at the end, to report |

Why by game: messages of the same game (and same players) are related — same alliances, same writing habits, the same events discussed. A random split would put almost-identical messages on both sides, and the model would look better than it is on a **new** game, which is what we want to predict. The official folds already split by game.

Two consequences:
- **Validation is small** (56 lies): one more or one fewer caught lie moves Lie-F1 by about 0.02. Read trends, not decimals. When two options are close, settle it with cross-validation **grouped by game** inside Train.
- **Test has twice the lie rate**. A threshold tuned for 4 % lies will be cautious on 8.8 %. We report this — we don't re-tune on Test.

### A6. Data leakage — the traps in this dataset

**Leakage** = the model uses information it couldn't have when a new message arrives → great scores that collapse in reality.

| Trap | Why it's leakage | What we must do |
| --- | --- | --- |
| Random split across messages | the same games/players on both sides | official game-level folds; `GroupKFold(groups=game_id)` |
| Fitting TF-IDF / scaler on all data | the vocabulary and means "see" Validation/Test | everything inside a sklearn `Pipeline`, fitted on Train only |
| Player or country IDs as features | the model memorises "this player lies a lot" | never use `speaker`, `receiver` or the countries as features (keep a `NEVER_FEATURES` list) |
| Country / place names in the text | a betrayal in Train mentions "Munich" → Munich looks suspicious | build a `text_masked` column that replaces them with `COUNTRYTOKEN` / `LOCTOKEN` (map gazetteer) |
| "Has this player lied before?" | uses past **labels**, unknown at prediction time | not a feature |
| Rolling averages including the current message | the feature contains the answer's own message | `shift(1)` + expanding mean; write a test that cuts conversations short and checks no feature changes |
| Receiver annotations as features | humans annotated live, but a deployed system wouldn't have them | allowed for the *previous* message only, reported **with and without** |
| Choosing anything on Test | Test becomes a second validation set | keep Test aside, e.g. a `get_test(df)` helper that refuses unless `unlock=True` |

### A7. The four context levels

Each level **adds** information to the previous one; the same splits and metrics everywhere, so the difference between two levels measures the value of what was added.

| Level | The model sees | Question it answers |
| --- | --- | --- |
| **0** | the message's words only (TF-IDF n-grams) | which words and phrases go with lying? |
| **1** | + writing style (length, pronouns, hedges, reassurance, punctuation…) | do *how* people write beat *what* they write? |
| **2** | + the previous message and how the sender's style shifted vs their own past messages | does knowing the context of the conversation help? |
| **3** | + the game situation (supply centres, power gap, year, turn) | does the incentive to betray (power asymmetry) help? |

In code (to build): one function, e.g. `make_level_pipeline(level, model, mask_geo=True)`, that builds exactly the right inputs for each level — so every model sees the same features.

### A8. The features, in plain words

**Level 0 — words.** TF-IDF turns each message into a long vector: one entry per word or word sequence (1–3 words), weighted by how frequent it is in this message and how rare overall. Settings: `min_df=5` (ignore n-grams seen in fewer than 5 messages), `max_df=0.90` (ignore those in more than 90 %), **no stopword removal** — "I", "we", "not", "would" are exactly the words that carry deception cues.

**Level 1 — style** (to build: `stylometric_features`):

| Group | Examples | Why it might matter |
| --- | --- | --- |
| length & punctuation | words, sentences, `?`, `!`, `...`, emoji, capitals | liars over-explain; truths ask questions |
| pronouns | *I/me/my*, *we/us/our*, *you*, *they* | self-focus vs "us" talk (psychological distancing) |
| reassurance | *honestly, promise, trust, truly, swear, really* | over-insisting on honesty |
| hedges & modals | *maybe, perhaps, think* · *would, could, should* | plausible deniability |
| negation, future, alliance, threat, apology, gratitude words | | strategic framing |
| rates | each count ÷ number of words | so long messages don't dominate |

**Level 2 — context** (to build: `context_features`, all computed from messages *before* the current one):

| Feature | Meaning |
| --- | --- |
| `prev_text` | the previous message in the conversation (second TF-IDF block) |
| `prev_speaker_same` | the sender is writing twice in a row |
| `gap_abs_index` | how much happened in the game between the two messages |
| `prev_msg_suspected` | was the previous message suspected by its receiver |
| `sender_suspected_partner_before` | has the current sender suspected the partner earlier in this conversation |
| `len_ratio_vs_own_history`, `*_shift` | is this message longer / more "I" / more reassuring than this sender usually writes **in this conversation** |

**Level 3 — game state** (to build: `game_state_features`; the raw columns are already in the clean CSV): `game_score` (sender's supply centres), `receiver_score`, `score_delta` (sender − receiver), `sender_stronger`, `year`, `season_idx`, `game_time`, `relative_message_index`.

### A9. The models, from simple to complex

| Tier | Model | Strength | Where |
| --- | --- | --- | --- |
| baselines | always-truth, human receivers | references every result must be compared to | notebook 01 |
| 1 | TF-IDF + **logistic regression** (`class_weight="balanced"`) / LinearSVC | fast, interpretable (word weights), strong on text | notebooks 02–03 |
| 2 | **MiniLM sentence embeddings** + tabular features → **LightGBM** | captures meaning beyond exact words; trees combine features non-linearly | notebook 03 |
| 3 | fine-tuned **DeBERTa-v3-small / RoBERTa** on `text` vs `prev [SEP] text` | best language understanding; slow, needs a GPU | notebook 04 |

`class_weight="balanced"` makes each lie count ~20× more than a truth during training, otherwise the model learns to always say "truth".

### A10. The decision threshold

Models output a **score** (e.g. a probability). We flag a lie when the score is above a **threshold**. The default 0.5 is arbitrary — with rare lies it is usually wrong. A helper `tune_threshold(val.is_lie, scores_val)` (to write) tries every threshold on **Validation** and keeps the one with the best Lie-F1. That threshold is then **frozen** and used on Test.

Lower threshold → more flagged → recall ↑, precision ↓. Higher → the opposite. PR-AUC doesn't depend on the threshold, which is why we report it too.

### A11. Reading the results honestly

No model results yet. The reference points, computed from the clean data: the **human receivers** score a Lie-F1 of about **0.08 on Validation** (game 11) and **0.23 on Test** (games 4 and 12); always answering "truth" scores **0**.

How to talk about the results once you have them:
- The ablation's finding is the **difference between levels**, not one big number.
- Expect low scores **in absolute terms**: lying is hard to detect, even for the people playing.
- 56 validation lies → differences of ±0.02 are noise. Confirm important comparisons with grouped cross-validation on Train.
- Compare models and humans on the **same fold**.

### A12. How the code is organised

```
EXISTS
src/extract.py   raw files ──► diplomacy_clean.csv   (+ checks)       python -m src.extract

TO BUILD
src/evaluate.py  scores  ──► metrics, threshold       evaluate_scores / tune_threshold / log_result   (Step 2)
src/features.py  clean df ──► all features            build_features(df)                               (Steps 3–6)
                 level   ──► sklearn Pipeline         make_level_pipeline(level, model)
tests/           leakage tests                        python -m tests.test_leakage                     (Step 6)
notebooks/01-04  analyses, one per role
results/results.csv  every logged run (model, level, split, metrics)
```

---

## Part B — Step by step

Each step: **goal → how → done when**. Only Step 0 is done; the timeline is the lab calendar. From Step 2 on, snippets use the helper names you write in Steps 2–3.

| Date | Lab | Steps |
| --- | --- | --- |
| 27 Nov | dataset check, proposal | 0 ✅ |
| **4 Dec** | **baseline, models** | 1–8 |
| 11 Dec | error analysis, slides | 9–12 |
| 18 Dec | **presentations** | 13 |

### Step 0 — Set up and import the data ✅ (everyone, 15 min)

```bash
git clone <repo-url> && cd diplomacy-lie-detection
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python -m src.extract             # rebuilds data/processed/diplomacy_clean.csv
```

**Importing the data.** You never download anything by hand: `python -m src.extract` does it.

1. It downloads the 3 raw files (`train.jsonl`, `validation.jsonl`, `test.jsonl`) from the authors' GitHub into `data/raw/` (not committed to git).
2. It flattens them: each raw line is a whole conversation with lists of messages → one row per message.
3. Messages written over several lines (e.g. order lists) are put on one line, with ` | ` where the line breaks were; `n_lines` keeps how many lines there were.
4. It adds the clean columns (`is_lie`, `receiver_suspects`, `deception_quadrant`, `score_delta`, `year`, `season`…), runs sanity checks (17,289 rows, 12 games, lie rates) and saves `data/processed/diplomacy_clean.csv`.

Then in any notebook (run Jupyter from the repo root):

```python
from src.extract import load_clean

df = load_clean()                          # the clean CSV, one row per message
train = df[df.fold == "Train"]
val   = df[df.fold == "Validation"]        # don't touch df[df.fold == "Test"] until Step 10
print(df.shape, train.is_lie.mean().round(3), val.is_lie.mean().round(3))   # (17289, 21) 0.045 0.04
```

Done when: `python -m src.extract` prints the fold summary and the snippet above runs. ✅

### Step 1 — Understand the data ✅ (Teammate 1, `notebooks/01_eda.ipynb`)

Goal: know the dataset before modelling (graded: *"What did the data teach you before modelling?"*).
Done in notebook 01 (36 figures, incl. Part C: lie rate under two conditions at once, also saved in `results/figures/`): class balance, lie rate per game and per year, lie rate vs `score_delta`, the four quadrants, examples.
Facts you should find (checked on the clean data): ~5 % lies; test 8.8 %; lies peak in 1907; the lie rate is higher when the sender is **stronger** than the receiver (7.1 % vs 4.1 %); receivers believed 691 of 802 annotated lies.

### Step 2 — Shared evaluation code + baselines (Teammate 4 + Teammate 1)

Goal: one evaluation file everyone uses, and the numbers every model must beat.

Write `src/evaluate.py` with:

| Helper | Does |
| --- | --- |
| `evaluate_scores(y, scores, threshold)` | Lie-F1, Macro-F1, precision, recall, PR-AUC (+ TP/FP/FN/TN) |
| `tune_threshold(y_val, s_val)` | the threshold with the best Lie-F1 on Validation |
| `splits(df)` / `get_test(df, unlock=False)` | Train + Validation; Test only when unlocked |
| `human_baseline(df, fold)` | `receiver_suspects` used as a prediction, annotated rows only |
| `log_result(model, level, split, metrics, notes)` | appends one row to `results/results.csv` |

The human baseline is only a few lines:

```python
from sklearn.metrics import f1_score
d = df[(df.fold == "Validation") & df.receiver_suspects.notna()]
f1_score(d.is_lie, d.receiver_suspects.astype(int))   # ≈ 0.08 (Test: ≈ 0.23)
```

Always-truth baseline: Lie-F1 = 0. Done when both are logged in `results/results.csv`.

### Step 3 — Level 0 (Teammate 2, notebook 02)

Goal: a first working text model. Start with plain sklearn, then move the pieces into `src/features.py` (`make_tfidf`, `make_level_pipeline`) once they work:

```python
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

pipe = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 3), min_df=5, max_df=0.90, sublinear_tf=True),   # no stop_words!
    LogisticRegression(class_weight="balanced", C=0.1, max_iter=3000))
pipe.fit(train.text, train.is_lie)
s = pipe.predict_proba(val.text)[:, 1]          # scores → threshold → metrics (Step 2 helpers)
```

The same thing once the helpers exist:

```python
from sklearn.linear_model import LogisticRegression
from src.extract import load_clean
from src.features import build_features, make_level_pipeline
from src.evaluate import splits, tune_threshold, evaluate_scores, log_result

df = build_features(load_clean()); train, val = splits(df)
pipe = make_level_pipeline(0, LogisticRegression(class_weight="balanced", C=0.1, max_iter=3000), mask_geo=True)
pipe.fit(train, train.is_lie)
s = pipe.predict_proba(val)[:, 1]
thr = tune_threshold(val.is_lie, s)
log_result("L0 tfidf+logreg", 0, "Validation", evaluate_scores(val.is_lie, s, thr))
```

### Step 4 — Vocabulary filtering (Teammate 2, notebook 02)

Goal: show the model learns *phrasing*, not *geography*.
Write `mask_geography(text)`: a list of the map's countries, provinces and their 3-letter codes (Ank, Con, Smy, Bud…) replaced by `COUNTRYTOKEN` / `LOCTOKEN`, optionally game terms ("fleet", "army", "supply center", "S", "holding") too — some messages are pure order lists like `Bud S Ser - Rum`. Then compare the model on raw vs masked text. Extract the top-20 lie vs truth n-grams with **Fighting Words** (log-odds with Dirichlet prior) and χ².

### Step 5 — Level 1, the style features (Teammate 2) — *this week*

Goal: does style beat vocabulary?
1. Write `stylometric_features(df)` (A8 table: counts and rates of pronouns, hedges, reassurance… + length and punctuation). Optionally add ConvoKit **PolitenessStrategies** (`pip install convokit`, `python -m spacy download en_core_web_sm`).
2. Run Level 1 with logistic regression **and** LinearSVC; small grid on `C` (0.01, 0.1, 1).
3. Optional extra ablation: **style only** (Level 1 tabular features without TF-IDF) — answers "do writing cues alone outperform vocabulary?".

Done when: a Level 1 row per model in `results.csv`, and a short table "words vs style vs both".

### Step 6 — Level 2 and 3 with the reference model (Teammate 3) — *this week*

Goal: the context ladder with one model. Write `context_features` and `game_state_features` (A8, all past-only), run Levels 0 → 3 with logistic regression, then:
1. **Level 2 with vs without** the suspicion features (`prev_msg_suspected`, `prev_msg_suspected_missing`, `sender_suspected_partner_before`) — required because they come from human annotations.
2. A **leakage test** `tests/test_leakage.py`: cut every conversation at a random point, rebuild the features, check that no remaining row changed.
3. A **grouped cross-validation** check on Train for the ladder, to show the trend is not validation noise:

```python
from sklearn.model_selection import GroupKFold, cross_val_score
for level in range(4):
    pipe = make_level_pipeline(level, LogisticRegression(class_weight="balanced", C=0.1, max_iter=3000))
    sc = cross_val_score(pipe, train, train.is_lie, groups=train.game_id,
                         cv=GroupKFold(n_splits=3), scoring="average_precision")
    print(level, sc.mean().round(3), "±", sc.std().round(3))
```

Done when: ladder table on Validation + CV (mean ± std) on Train, and the leakage test passes.

### Step 7 — LightGBM + embeddings (Teammate 3) — *this week → 11 Dec*

Goal: the stronger "Tier 2" model on the same ladder.
1. Embed `text_masked` (Level 0–1) and `context_text` (Level 2–3) with `sentence-transformers` `all-MiniLM-L6-v2` (384 numbers per message). Compute once, save to `data/processed/embeddings_*.npy`.
2. Concatenate with `tabular_columns(level)` → `lightgbm.LGBMClassifier(is_unbalance=True, n_estimators=…, learning_rate=…)`; tune on Validation (few settings, not hundreds).
3. Threshold with `tune_threshold`, log with `log_result`.
4. **SHAP** on the best Level 3 model: which features push towards "lie" (expect `score_delta`, `len_ratio_vs_own_history`, first-person rate…).

Done when: L0–L3 rows for LightGBM + a SHAP summary plot saved in `results/`.

### Step 8 — Transformer (Teammate 4) — *4 → 11 Dec*

Goal: the "Tier 3" model, single turn vs two turns.
1. On Colab (GPU): fine-tune `microsoft/deberta-v3-small` (or `roberta-base`) on `text_masked` (single turn) and on `context_text` (`prev [SEP] text`).
2. Class-weighted loss (or oversample lies), 2–4 epochs, keep the epoch with the best **Validation Lie-F1**.
3. Save Validation and (later) Test **scores** as `.npy` so the final table can be built without retraining.

Done when: two rows (single / two-turn) in `results.csv`.

### Step 9 — Freeze the choices (everyone) — *by 11 Dec*

Goal: decide, **using Validation only**, which models and settings go into the final table. For each model and level: one pipeline, one threshold. Write them down (e.g. in `results/final_config.md`). After this, no more changes.

### Step 10 — The single Test run (Teammate 4) — *11 Dec*

```python
from src.evaluate import get_test, evaluate_scores, log_result, human_baseline
test = get_test(df, unlock=True)                    # only now
for name, (pipe, thr, level) in frozen_models.items():
    s = pipe.predict_proba(test)[:, 1]
    log_result(name, level, "Test", evaluate_scores(test.is_lie, s, thr))
human_baseline(df, "Test")                          # 0.226
```

Report it even if it's disappointing. Mention the 8.8 % lie rate.

### Step 11 — Error analysis (Teammate 4 + everyone) — *11 Dec*

Goal: *"Where and why does your best model fail?"* (25 % of the grade).
1. Predicted vs true by **quadrant**: does the model catch lies humans missed (**Deceived**)? Does it accuse truths humans also doubted (**Cassandra**)?
2. Errors by `year`, `score_delta`, message length, conversation.
3. Read 5–10 real examples of each error type, with the previous message. Pick 2–3 for the slides.

```python
test = test.assign(score=s, pred=(s >= thr).astype(int))
pd.crosstab(test.deception_quadrant, test.pred, margins=True)
test[(test.is_lie == 1) & (test.pred == 0)].sample(5)[["prev_other_text", "text"]]
```

### Step 12 — Slides and notebook clean-up — *11 → 17 Dec*

- Notebooks run top to bottom (*Restart & Run All*) and produce **exactly** the numbers on the slides (10 % of the grade).
- Use `results/results.csv` as the single source for every number.
- Commit everything; tag the version presented.

### Step 13 — Present (18 Dec) and review another group

See Part C.

---

## Part C — Presentation and grading checklist

**The presentation must answer** (from the lab brief):

| Question | Our answer comes from |
| --- | --- |
| What do you predict, and why does it matter? | A1; lie detection in negotiations, humans are bad at it (0.08–0.23 Lie-F1) |
| What did the data teach you before modelling? | Step 1: imbalance, 1907 peak, stronger players lie, quadrants |
| Which models did you try, and how did you compare them fairly? | Steps 3–8: same folds, same metrics, thresholds on Validation, leakage tests |
| What score does a simple baseline get? | always-truth (0), human receivers, Level 0 logistic regression |
| Where and why does your best model fail? | Step 11 |
| What are the limits of your analysis? | 12 games only, 56 validation lies, test lie rate shift, self-reported labels, annotation-based features |

**Grading (presentation 70 %)**

| Points | Criterion | Make sure you show |
| --- | --- | --- |
| 20 | problem framing, data understanding | the task, the labels, the imbalance, 2–3 EDA findings |
| **30** | **method: splits, baseline, no leakage, fair comparison** | game-level folds, baselines, `Pipeline`, leakage test, threshold on Validation, Test used once |
| 25 | results and error analysis | Level 0→3 table vs humans, top n-grams, SHAP, quadrant errors, real examples |
| 15 | communication, Q&A | everyone can explain every choice (AI tools are allowed, unexplained choices count against you) |
| 10 | notebook runs and matches the slides | *Restart & Run All* before presenting |

**Peer review (30 %)** of another group: summary 10 · strengths 20 · method concerns 30 · question / next step 25 · tone 15. Use Part A6 (leakage) and A11 (honest reading) as your checklist when reviewing them. Bonus +0.25 per good question during other presentations (max +0.5).

---

## Part D — FAQ and pitfalls

**"My score is much better than everyone's."** Suspect leakage first: did you fit something on all data, use a label-derived feature, or look at Test? Run your leakage test (Step 6).

**"Validation says model A beats B by 0.01."** That's noise with 56 lies. Use `GroupKFold` CV on Train, or call it a tie.

**"Should I remove stopwords?"** No — function words are the signal here (A8).

**"The model flags almost everything."** The threshold is too low or the model is weak; check precision, look at the PR curve, and remember PR-AUC.

**"Can I use `receiver_suspects`?"** Never for the current message (it's the human prediction we compare against). For the previous message only, and report with/without.

**"Can I re-run on Test after a fix?"** No. If you must change something after the Test run, say so explicitly in the report.

**"The notebook can't find `src`."** Run Jupyter from the repo root, or start each notebook with `import sys; sys.path.insert(0, "..")`.

**"Where do I put new results?"** Always `log_result(...)` → `results/results.csv`. Slides only use numbers from there.
