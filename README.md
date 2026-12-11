# Lie detection in Diplomacy messages

Intro to Machine Learning, HEG Genève, 2026.

Our question: can a model tell, from one message sent during a game of Diplomacy, if the sender is lying?

Normally you can't know if someone lied in a negotiation. In this dataset the senders labelled their own messages as true or not, and the receivers said if they believed them. So we can measure how well a model detects lies, and compare it with the people who received the messages.

## Data

Peskov et al., *It Takes Two to Lie: One to Lie, and One to Listen* (ACL 2020). 12 online games, 17,289 messages, 5 % lies.

| Set | Games | Messages | Lies |
| --- | --- | --- | --- |
| Training (official Train + Validation) | 1, 2, 3, 5, 6, 7, 8, 9, 10, 11 | 14,548 | 647 (4.4 %) |
| Test (official Test) | 4, 12 | 2,741 | 240 (8.8 %) |

## Method

1. **Data → decisions** ([notebook 01](notebooks/01_data_and_decisions.ipynb)). Each chart answers one question and leads to one decision:
   - 4.4 % lies → no accuracy. We use lie F1, precision, recall and ROC-AUC, with balanced class weights.
   - The lie rate goes from 2 % to 12 % depending on the game → split by game, cross-validation grouped by game.
   - Longer messages, early messages and stronger senders lie more → simple numeric features. The other columns carry almost no information, so we left them out.
   - Receivers catch 11.6 % of lies → human baseline.
2. **Four levels** ([notebook 02](notebooks/02_levels.ipynb)), compared with 5-fold `GroupKFold` cross-validation on the training set:

   | Level | Features | ROC-AUC (CV) |
   | --- | --- | --- |
   | 0 | baselines: always "truth", random, human receivers | 0.50 |
   | 1 | words: `TfidfVectorizer(min_df=5)`, with a tokenizer that keeps "I" | 0.617 ± 0.043 |
   | 2 | + `n_words`, `conv_pos` (log, standardised) | 0.639 ± 0.050 |
   | 3 | + `score_delta`, `receiver_score` (standardised) | **0.663 ± 0.027** |

   - **Model:** `LogisticRegression(class_weight="balanced")`, with `C` chosen by `GridSearchCV`. It beats the other classifiers from the course on the same inputs: random forest 0.631, perceptron 0.624, decision tree 0.616, kNN 0.591.
   - **Other ideas tested:** lying back after being lied to has no effect. The sender's own previous lie is the strongest signal in the data (28 % vs 3 %), but only the sender knows it, so it's never used. Eight other simple features changed the score by less than 0.005.
3. **Threshold, test, errors** ([notebook 03](notebooks/03_test_and_errors.ipynb)). The threshold is chosen on out-of-fold training predictions, then the model is evaluated on the test games, then error analysis.

## Results on the test games

| | F1 | Precision | Recall |
| --- | --- | --- | --- |
| Always "lie" | 0.161 | 0.088 | 1.000 |
| Human receivers (2,475 answered messages) | 0.226 | 0.255 | 0.203 |
| Final model (same 2,475 messages) | 0.226 | 0.138 | 0.623 |
| Final model (all 2,741 messages) | 0.238 | 0.146 | 0.642 |
| First model, clean test run (all messages) | **0.245** | 0.165 | 0.475 |

Our first model (default tokenizer, `score_delta` only) was tested once. We then improved the model in cross-validation only (0.642 → 0.663), but on the test games both rank lies the same (ROC-AUC 0.692 vs 0.695). The gain was within the noise between folds.

The model gets the same F1 as the humans, in the opposite way: humans rarely accuse, the model accuses often. It fails on short lies and on honest long messages from strong players.

**Compared with the paper** (Peskov et al., same 2 test games, lie F1 × 100): human receivers 22.5, their logistic regressions 19.1–24.6, their best model (a neural network that reads the whole conversation) 27.0, **ours 23.8**. What they had that we didn't: the previous messages of the conversation, word order, and word lists from earlier deception research.

## Open end: the model as an assistant ([notebook 04](notebooks/04_open_end_assistant.ipynb))

When the model and the humans accuse the same number of messages (165), the humans are right more often (42 vs 31). But the receiver knows their own suspicion when they read a message, so the model can use it as an input. Together they do better than each alone (test lie F1 0.247 vs 0.226 for the humans and 0.225 for the model alone, on the messages the receivers answered). The effect is small (207 lies in the test), so we can't be sure it would hold on other games.

## Running it

```
pip install -r requirements.txt
python prepare_data.py        # downloads the raw data if needed, writes data/processed/diplomacy_clean.csv
```

Then run the notebooks in order (01 to 04), from top to bottom. Figures go to `results/figures/`, tables to `results/`.

## Files

```
prepare_data.py          raw JSONL files → one row per message, with sanity checks
notebooks/
  01_data_and_decisions  what the data showed, and what we decided because of it
  02_levels              tokenization, levels 0–3, model comparison, other ideas (training set only)
  03_test_and_errors     threshold, test runs, what the model learnt, error analysis, limits
  04_open_end_assistant  side experiment: model + the receiver's own suspicion
results/                 cv_results.csv, test_results.csv, figures/
presentation.pptx        the slides of our presentation (18 December)
```
