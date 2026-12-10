# What the data shows — exploration findings

Comments on the 36 figures of [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) (all in [`results/figures/`](results/figures/)). Every number comes from `data/processed/diplomacy_clean.csv`; every lie rate in the figures has its 95 % interval. Each finding ends with **→ what it means for the project**.

**In one sentence:** lies are rare (5 %), longer than truths, told mostly by **stronger players to much weaker ones late in the game**, they come **in runs**, and humans miss **86 %** of them — especially in exactly those situations.

---

## 1. The dataset itself

![](results/figures/A02_folds.png)

- **17,289 messages, 246 conversations, 12 games.** Split by whole games: Train 76 % (9 games), Validation 8 % (1 game), Test 16 % (2 games).
- Only 3 columns have empty cells: the receiver's annotation (1,506 messages, 8.7 %, spread evenly over the folds) and `reply_to` (the first message of each conversation). Our target `is_lie` and the text are complete.
- Most of the talking happens **early**: 1901–1902 = 46 % of all messages; Spring and Fall have 44 % each, Winter 13 %.
- Messages are short (median **14 words**); 120 are 1–2 characters (`ok`, `?`, `👍`) — real replies, kept.
- Conversations go from 1 to 675 messages (median 30). Countries talk mostly to neighbours (England–Germany ~1,080 messages each way).
- ⚠️ **Data quirk:** in game 5, every country's score falls to 0 after Fall 1909 (not filled in after the game ended).

→ Small dataset, very unequal games. The game-5 scores must be handled before using `game_score` / `score_delta`.

## 2. Lies are rare — and Test has more

![](results/figures/01_imbalance.png)

- **5.1 % lies** overall: Train 4.5 %, Validation 4.0 % (only **56 lies**), **Test 8.8 %**.
- Games range from **2 % lies** (games 2, 3) to **12.5 %** (game 4). Test = game 4 (the most deceptive game) + game 12 (4 %).

→ Accuracy is useless (95 % by always saying "truth"): we use Lie-F1, precision, recall, PR-AUC. Validation results are noisy (±1 lie ≈ ±0.02 F1). A threshold tuned on Validation (4 %) will be cautious on Test (8.8 %) — expect lower recall on Test and say why.

## 3. Power: the stronger player lies — to the weaker one

![](results/figures/05_score_delta.png)
![](results/figures/C01_size_x_gap.png)

- Lie rate is **2–4 %** when the sender is weaker, ~5 % when equal, **12–13 %** when the sender has 3+ more supply centres than the receiver.
- Being big alone is not enough: players with 9+ centres lie only 2–4 % to equals, but **15 %** to players 3+ centres smaller.
- The effect holds in **all three folds** (Test higher everywhere).

→ `score_delta` (the gap with the receiver) is the key game-state feature for Level 3; `game_score` alone mostly duplicates it.

## 4. Time: an endgame phenomenon

![](results/figures/03_time.png)
![](results/figures/C02_phase_x_gap.png)

- Lies peak in **1906–1907** (10 % in 1907; **Spring 1907 = 13 %**, the most deceptive moment in the dataset). Spring > Fall/Winter (6 % vs ~4.5 %).
- The power effect is mostly **late**: stronger player in 1906–10 → **16 %**; in mid-game the gap barely matters.
- Lies come in **bursts** in specific games and years (game 6 in 1906: 35 %), not as a constant background.

→ `year` and `season` matter, and above all **year × power gap**: an interaction a linear model can't capture alone → LightGBM or interaction features at Level 3.

## 5. Length: lies are longer

![](results/figures/13_length.png)
![](results/figures/C04_gap_x_length.png)

- Median **21 words for lies vs 14 for truths**. Lie rate rises from ~2 % (1–5 words) to ~13 % (80+ words). Multi-line messages lie a bit more (8–9 %).
- Short replies are almost never lies, whatever the situation. **Long + stronger sender → 15 %**.

→ Length is a simple, real Level 1 feature. In word analysis, **normalise by length** (otherwise every word looks "liar-like").

## 6. Conversations and players

![](results/figures/C06_conv_x_position.png)
![](results/figures/10_players.png)

- **Short conversations lie more** (~8 % under 50 messages vs ~3 % over 400): rivals, not allies. A third of all conversations contain no lie.
- **Long conversations start honest (2–3 %) and lies rise at the end** (5 %): trust built, then betrayed.
- **Top 20 % of players → 64 % of all lies**; a third of players lie in < 2 % of their messages. Country pairs differ a lot (Italy → England 11 %, England → Italy 3 %).

→ Conversation context matters (Level 2/3). Player and country IDs must **never** be features: the model would learn *who* lies, useless in a new game.

## 7. Lies come in runs

![](results/figures/15_previous_message.png)
![](results/figures/C10_runs_x_gap.png)

- If my previous message to this partner was a lie, my next one is a lie **29 %** of the time (vs **3.7 %**). For a stronger sender: **35 %**.
- Being lied to does **not** make people lie back (~6 % vs 5 %).

→ A deception is a **campaign**, not one message. Past labels can't be features, but the sender's **recent behaviour and style shifts** in the conversation can (Level 2).

## 8. Humans are bad lie detectors — exactly where it matters

![](results/figures/07_humans.png)
![](results/figures/C08_humans_by_condition.png)

- Receivers believed **86 % of lies** (691 *Deceived* vs 111 *Caught*). They suspect 13.8 % of lies vs 4.5 % of truths: better than chance, but weak.
- They are **not more suspicious of stronger players**, and catch only **8 %** of lies late in the game — where lies are most frequent.
- Caught and successful lies look **the same** on power gap and length.

→ The human baseline is low (Lie-F1 ≈ 0.08 Validation, ≈ 0.23 Test) and humans ignore the game-state cues. Our pitch: **a model that uses context and game state can beat humans precisely where they fail.**

---

## For the slides — suggested figures

| Slide | Figure |
| --- | --- |
| The problem: rare lies | `01_imbalance.png` |
| Humans miss 86 % | `07_humans.png` |
| Power and timing | `C02_phase_x_gap.png` |
| Lies are longer | `13_length.png` or `C04_gap_x_length.png` |
| Lies come in runs | `C10_runs_x_gap.png` |

## Limits to mention

- Only **12 games**, with very different players and lie rates → results may depend on who played.
- **56 lies in Validation** → small differences between models are noise; confirm with grouped cross-validation.
- Labels are **self-reported** by the sender during the game.
- These are **correlations**, not causes.
