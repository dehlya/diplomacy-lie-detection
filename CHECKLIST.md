# Project checklist

Tick a box (`- [x]`) when it's done **and pushed**. Details and code for each step are in [`PROJECT_GUIDE.md`](PROJECT_GUIDE.md) (Part B); what we learned from the data is in [`EDA_FINDINGS.md`](EDA_FINDINGS.md).

> **Where we are (11 Dec):** data ✅, exploration ✅, evaluation code + baselines ✅, word analysis + Level 0 ✅ (Lie-F1 0.137 on Validation vs humans 0.082), Level 1 ✅ (style ≈ length; words + length chosen), Level 2 ✅ (context: Validation Lie-F1 0.164, 0.200 with annotations). The presentation is on **18 Dec** → 7 days left for steps 5–10. Priority order: baselines → Level 0–3 with logistic regression → one stronger model → Test run → error analysis → slides. The transformer is a bonus, not a must.

## Timeline

| Date | Goal |
| --- | --- |
| **10–11 Dec** | evaluation code, baselines, word analysis, Level 0 and Level 1 |
| **12–13 Dec** | Level 2 and 3, leakage test, LightGBM |
| **14 Dec** | freeze choices, **single Test run** |
| **15–16 Dec** | error analysis, figures for slides |
| **17 Dec** | slides done, notebooks re-run top to bottom, rehearsal |
| **18 Dec** | **presentation** + peer review |

---

## 0. Setup and data ✅

- [x] Repo on GitHub, structure, README, guide
- [x] `src/extract.py`: download → one row per message → checks → `diplomacy_clean.csv`
- [x] One line per message (line breaks → ` | `, `n_lines`), CSV readable in Excel
- [x] Duplicate label columns removed (`speaker_intention`, `receiver_perception`)
- [x] Missing values checked (only receiver annotations 8.7 % and `reply_to` of first messages)
- [ ] Every teammate can run `python -m src.extract` on their own machine

## 1. Data exploration ✅ — `notebooks/01_eda.ipynb`

- [x] Every column on its own (Part A)
- [x] Truth vs lie, one condition at a time (Part B)
- [x] Truth vs lie, two conditions at once (Part C)
- [x] Figures saved in `results/figures/`
- [x] Findings written down → [`EDA_FINDINGS.md`](EDA_FINDINGS.md)
- [ ] Pick the 3–4 EDA figures for the slides

## 2. Evaluation code and baselines ✅ — `src/evaluate.py`

- [x] `evaluate_scores(y, scores, threshold)` → Lie-F1, Macro-F1, precision, recall, PR-AUC, TP/FP/FN/TN
- [x] `tune_threshold(y_val, s_val)` → best Lie-F1 threshold on **Validation** (checked against brute force)
- [x] `splits(df)` → Train, Validation; `get_test(df, unlock=False)` refuses until the end
- [x] `log_result(...)` → appends one row to `results/results.csv`; `summary_table()`
- [x] Tests: `python -m tests.test_evaluate` (7 × OK)
- [x] Baselines "always truth" (0), "always lie" (0.076 Val / 0.161 Test), random (0.04 / 0.06) logged — `notebooks/02_baselines.ipynb`
- [x] **Human baseline** logged on Validation and Test, annotated messages only (**0.082 / 0.226**)

## 3. Word analysis ✅ — `notebooks/03_words_and_level0.ipynb`

- [x] Tokenizer keeps `I`, `?`, `!`, emojis (`TOKEN_PATTERN` in `src/features.py`), **no stopword removal**
- [x] Table: % of lies vs % of truths containing each word (Train only, words in ≥ 10 lies) — all inflated ×1.4 by length
- [x] Fighting Words z-scores → top 20 lie words / top 20 truth words
- [x] **Robustness: number of different players per word** → 21 of the top-30 lie words come from 1–2 players; robust lists (≥ 5 players)
- [x] χ² as a second check
- [x] Geography masking (`mask_geography`: countries, provinces, 3-letter codes, checked on real messages) → raw vs masked
- [x] Real example messages per top word

## 4. Level 0 — words only ✅

- [x] TF-IDF (1–3 grams, `min_df=5`, `max_df=0.9`) + logistic regression (`class_weight="balanced"`) in a `Pipeline`
- [x] Raw vs geo-masked vs geo+game-masked text
- [x] Grid on `C` (0.01, 0.1, 1) — chosen on **GroupKFold CV on Train**; threshold from out-of-fold Train scores → honest Validation scores
- [x] Logged in `results.csv` — chosen: geo+game masked, C = 0.01 → **Lie-F1 0.137** on Validation (humans 0.082), PR-AUC 0.086

## 5. Level 1 — + style ✅ — `notebooks/04_level1_style.ipynb`

- [x] `stylometric_features` (29): length, `n_lines`, `?`, `!`, emojis, capitals, place/country rates, word-family rates (I / we / you, reassurance, hedges, modals, negation…)
- [x] Rates = count ÷ number of words
- [x] Lies vs truths per feature (Cohen's d + bootstrap interval + direction in each of the 9 games)
- [x] Compare: words only / length only / word lists only / structure only / style only / words + style / words + length
- [x] Hand-written word lists tested: they add **nothing** (lists 0.055 = no lists 0.054 CV PR-AUC)
- [x] Logged — chosen: **words + length**, C = 0.1 → CV PR-AUC 0.070 (= Level 0), Validation PR-AUC 0.098, Lie-F1 0.136
- [ ] (optional, skipped) ConvoKit politeness

## 6a. Level 2 — + context ✅ — `notebooks/05_level2_context.ipynb`

- [x] `context_features` (past only): partner's last message (text, length, question), position in chat, double-texting, time gap, **shifts vs the sender's own habits** (length, "I", questions, in the chat and in the game)
- [x] Level 2 **with and without** the receiver-annotation features of earlier messages
- [x] **Leakage test** `tests/test_leakage.py`: cut every game at random moments, rebuild features, nothing changes (and a deliberately leaky feature is caught) — `python -m tests.test_leakage`
- [x] No IDs / countries in features (`NEVER_FEATURES`, tested)
- [x] Ladder Level 0 → 2 on Validation + GroupKFold by game on Train (mean ± std) + **fold-by-fold paired comparison**
- [x] Logged — Level 2: Validation PR-AUC **0.135**, Lie-F1 **0.164** (CV 0.072) · + annotations: PR-AUC **0.173**, Lie-F1 **0.200** (CV 0.081); helps in 4 of 5 game groups
- [x] Extra comparisons: Level 0 one change at a time (tokenizer = no difference in CV; removing stopwords hurts; Naive Bayes < random) · Level 2 feature families (position matters most, turn-taking useless)
- [x] Every notebook ends with an "In one picture" chart + plain explanation
- [x] `06_roc_auc_curves.ipynb`: ROC-AUC 0.69 → 0.73 on Validation; per game group Level 2 is best (0.645 vs 0.612), wins in 7 of 9 Train games — pooled CV curve is misleading (score scales differ between folds)

## 6b. Level 3 — + game state — `notebooks/07_level3_game_state.ipynb`

- [ ] `game_state_features`: `score_delta`, `game_score`, `year`, `season`, position, conversation size so far
- [ ] Interaction features (EDA Part C): `score_delta × late game`, `score_delta × length`
- [ ] Handle the game 5 quirk (scores = 0 after Fall 1909)
- [ ] Extend the leakage test to the game-state features
- [ ] Full ladder Level 0 → 3 on Validation + GroupKFold by game on Train
- [ ] Logged

## 7. Stronger model

- [ ] LightGBM on the Level 3 features (+ TF-IDF or MiniLM embeddings), `is_unbalance=True`
- [ ] Few settings, chosen on Validation
- [ ] SHAP: which features push towards "lie"
- [ ] (bonus) transformer DeBERTa/RoBERTa on Colab: single message vs previous + message

## 8. Final evaluation — once

- [ ] Choices frozen (models, features, thresholds) and written in `results/final_config.md`
- [ ] `get_test(df, unlock=True)` — **one run**, all models + human baseline on the same messages
- [ ] Final table: Level 0 → 3, best model, humans — Lie-F1, precision, recall, PR-AUC
- [ ] Note in the report: Test has 8.8 % lies (game 4) → threshold from Validation is conservative

## 9. Error analysis

- [ ] Confusion matrix of the best model on Test
- [ ] Model vs humans by quadrant: % of **Deceived** lies the model catches; does it also accuse the **Cassandra** truths?
- [ ] Errors by year, power gap, message length, game
- [ ] 5–10 real missed lies and false alarms, with the previous message; pick 2–3 for slides

## 10. Slides and presentation (18 Dec)

The 6 questions to answer:

- [ ] What do we predict and why does it matter?
- [ ] What did the data teach us before modelling? (EDA)
- [ ] Which models, and how did we compare them fairly? (folds by game, Validation for choices, Test once, no leakage)
- [ ] What does a simple baseline get? (always-truth, humans, Level 0)
- [ ] Where and why does the best model fail?
- [ ] What are the limits? (12 games, 56 validation lies, Test lie rate shift, self-reported labels)

Grading checks:

- [ ] Problem framing and data understanding (20)
- [ ] Method: splits, baseline, no leakage, fair comparison (**30**)
- [ ] Results and error analysis (25)
- [ ] Every teammate can explain every choice (15)
- [ ] Notebooks *Restart & Run All* and give exactly the numbers on the slides (10)
- [ ] Rehearsal with timing

## 11. Peer review (30 % of the grade)

- [ ] Summary of the other group's project (10)
- [ ] Strengths (20)
- [ ] Method concerns: splits, leakage, metrics, baseline (30)
- [ ] A question / next step (25)
- [ ] Respectful tone (15)
- [ ] Ask good questions during other presentations (+0.25 each, max +0.5)
