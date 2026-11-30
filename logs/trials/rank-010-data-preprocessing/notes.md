# rank-010: data preprocessing (pack, audit, player-disjoint split)

- **Date:** 2026-11-08
- **Track:** rank (競賽二)
- **Ask:** the user asked for "data preprocessing for task2", meaning analyse the data and apply what it calls for.
- **Why now:**
  - rank-005 and rank-006 concluded that the next real gain needs a training change.
  - Any retrain needs two things first:
    1. a split by player, because test players are not in the training set (rank-004) and the rank-001 split can never be made player-disjoint (rank-006);
    2. a data format that doesn't lock in the model input. The tutorial stores 1.7 GB of fixed 500-plane shards, and extracting them took 166 min on Kaggle.
- **Model:** none trained, nothing uploaded. `best_model.pth` (rank-001) was used only for the equivalence check.
- **Code:**
  - `src/go_data.py`: format, SGF parse, capture replay, `render_tutorial`, loaders, `RankGames` dataset.
  - `src/preprocess.py`: `build`, `audit`, `split`, `check`.
- **Python:** `ai-cup-go\.venv\Scripts\python.exe -I -X utf8`, run from `Task2_Project/`.
- **Outputs:** in `data/`, git-ignored, about 1 GB, rebuilt by the commands below. The logs and `audit.txt` are copied here.

## Commands and run times

```
python -I -X utf8 src\preprocess.py build --nproc 5   # 133 s (10 level files in parallel, ~60 s each)   -> build.log
python -I -X utf8 src\preprocess.py audit             # ~1 min                                             -> audit.txt
python -I -X utf8 src\preprocess.py split             # seconds                                            -> split.log
python -I -X utf8 src\preprocess.py check --model     # ~2 min: 71 s without --model, plus 42 s GPU         -> check.log
python -I -X utf8 src\preprocess.py check             # re-run after the last code edit (audit §6-7)    -> check_final.log, PASS (374 s, PC throttled)
```

## The format

- **Per move:**
  - `train_moves.npy` (int16): the point, `y*19+x`, PASS = 361. Same encoding as `Task1_Project/src/sgf_utils.py`.
  - `train_cap.npy` (int16): the index of the move that removed that stone, or `n_moves` if it never is.
- **Why that is enough:** together they define every board in the game. So the model input is built in the data loader, and no feature files are stored.
- **Per game:** `train_games.csv`, in `train_D … train_6D` file order. Columns:
  - `gid`, `level`, `row` (0-based data row, the same as rank-007's `train_<LEVEL>:<row>`)
  - `player_id`, `game_id`, `rank`, `color`
  - `n_moves`, `start`
  - format flags, capture counts, and `h64` (a 64-bit hash of the move sequence)
- **Test:** `test_*` is the same, plus `question_id`, `test_split`, `num_games`, `k` and `hd`. Rows are in the order public then private, `k` = 1…20, which is the order `rank_logits.py` uses.
- **Size:** 444 MB + 444 MB of arrays, plus a 98 MB table.

## Analysis (`audit.txt`)

**Nothing needs cleaning.**
- All 1,000,000 training and 10,000 test SGFs match the official format exactly: `(;SZ[19][HD[n]];B[..];W[..]…)`, black first, strictly alternating.
- There are no passes, illegal moves, suicides or extra SGF properties.
- **No duplicates:** 0 identical move sequences inside training, 0 between test and training, and 0 inside test.
  - rank-004's 392 repeated 40-move prefixes are therefore different games that share an opening, not copies.
- So `train_drop.csv` is empty. The drop rules are still coded (copy of a val game, repeat of the same player and colour, nonstandard format) so a future data version is handled.

**Labels and players:**
- Each of the 8,007 players is in exactly one level, and `rank` always equals the file's level.
- Every level has exactly 100,000 games and exactly 50.0% white. Test is 51.8% white.
- Players per level are very uneven:

| level | D | C | B | A | 1D | 2D | 3D | 4D | 5D | 6D |
|---|---|---|---|---|---|---|---|---|---|---|
| players | 890 | 817 | 1,048 | 1,582 | 433 | 610 | 618 | 640 | 658 | 711 |
| median games per player | 44 | 45 | 37 | 24 | 87 | 75 | 64 | 60 | 64 | 63 |

  - A per-game model sees about 3.7× more distinct A players than 1D players for the same 100k games.
- Test: 800 questions of 5–20 games (median 12.5), always one colour per question.

**Game length:**
- Train and test match. Per 20-move bin the shares differ by at most 0.007. Both medians are 228–229, both minimums 100.
- Test's maximum is 367 against 445 in training, but only 93 training games (0.009%) are longer than 367. That fits sampling, not a filter.
- **The length cue is weak:** the mean falls only from 227.8 (D) to 213.5 (6D), and the 10th percentile from 156 to 138.
  - rank-005 found the CNN leans on length 3–4× more than the labels justify. That is not explained by any train/test shift; the model over-learns a weak cue.
- **HD:** training SGFs never carry `HD`. In test, 2,280 games are `HD[1]` (22.8%), and their length distribution matches the `HD[0]` games.

**Captures:**
- About 13 stones are captured per game at every level: the mean is 12.8–13.9 and the median 9–10.
- About 2.5% of games have no capture at all.
- No level signal, so this is not worth a feature.

## Analysis, part 2: level signals and test-vs-train shift (added after the user asked whether the audit was enough)

The first audit checked integrity and a few marginal distributions only. It did not ask which signals separate the levels, or how test differs from training beyond length.

**Code:**
- `preprocess.py audit` now has sections 6–7.
- Trial scripts: `hd_vs_cnn.py`, `test_shift.py`, `hand_features_lr.py`, each with its `.txt` output.
- `_game_stats` was cross-checked against a plain per-move loop on 300 random train and 300 random test games: 0 mismatches. `audit.txt` came out byte-identical after the function was made order-independent.

**6. Simple per-game signals (audit §6).** These are the target player's own moves only.

| statistic | D → 6D | Spearman with level, per game | per player |
|---|---|---|---|
| share on the 1st line | 0.104 → 0.082 | −0.14 | **−0.41** |
| mean distance to the opponent's previous move | 2.97 → 3.26 | +0.19 | **+0.43** |
| share ≥ 5 away from it (tenuki-like) | 0.183 → 0.213 | +0.18 | **+0.41** |
| game length | 227.8 → 213.5 | −0.09 | −0.24 |
| share on the 2nd line | 0.161 → 0.165 | +0.04 | +0.12 |
| target made the last move | 0.485 → 0.504 | +0.01 | +0.08 |
| captures | flat | −0.01 | +0.01 |

- **How strong this is together:** a classifier on just these per-question means (player-disjoint 5-fold CV on the 5,141 rank-007 questions) scores **0.300** (argmax) and **0.310** (expscore).
  - For comparison: always "A" 0.174, length alone 0.180, rank-004's Naive Bayes 0.339, the CNN about 0.50, humanSL 0.508.
  - So the signal is real but weak. It can't replace the CNN. Whether it adds to a CNN trained on the new split can now be tested on the new val.
- **Test means look like a balanced mix:** they sit at the average of the 10 level means (1st line 0.092 vs 0.094; distance 3.14 vs 3.12). That is consistent with a roughly balanced test (S003's assumption).
- **6D opens differently:** it plays its first move on the 4-4 point less often, 0.609 against 0.67–0.72 for the other levels.

**7. Board orientation (audit §7).**
- Black's first move lands in the upper-right quadrant 75–84% of the time.
- D is the least conventional: 0.753 upper-right and 0.171 lower-right, against about 0.10 for the others.
- **Players are habitual:** 93–95% of a player's first 10 black games use the same quadrant.
- **So orientation carries player habit plus a small level cue at D.** This partly supports rank-009's second explanation. 8-fold augmentation would erase that cue.

**8. `HD[1]` vs the S002 CNN (`hd_vs_cnn.txt`).**
- **Across all games:** the CNN's expected level is 3.72 for `HD[1]` games and 4.34 for `HD[0]` games.
- **Within one player:** inside the same mixed question the gap is only −0.09 ± 0.06 levels. So the CNN doesn't read a player's `HD[1]` games differently.
- **Instead, `HD[1]`-heavy questions get weaker answers:** Spearman is −0.30 between a question's `HD[1]` share and S002's answer. The mean answer is 3.03 when more than half the games are `HD[1]`, against 5.10 when none are.
- **So `HD[1]` share marks weaker players, at least by the CNN's estimate.** It is an unlabeled lead only: training has no HD tags, so it can't be calibrated.

**9. Test differs from training in ways a training-player val set can't show (`test_shift.txt`).** Errors are cluster SEs over questions or players.

| | target made the last move | black's 1st move lower-left | upper-right |
|---|---|---|---|
| training | 0.500 ± 0.002 (per level 0.485–0.518) | 0.040 ± 0.001 | 0.817 ± 0.004 |
| test, all | **0.528 ± 0.006** | **0.069 ± 0.007** | 0.792 ± 0.011 |
| test `HD[0]`, target black | 0.525 ± 0.010 | 0.072 ± 0.014 | 0.785 ± 0.021 |
| test `HD[1]`, target black | 0.510 ± 0.018 | **0.157 ± 0.033** | **0.636 ± 0.040** |

- **The test players are not drawn quite like the training players.**
  - The last-move rate sits above every training level, so the level mix can't explain it.
  - Off-convention orientations are 2–4× more common, mostly in `HD[1]` games.
- **Why it matters:** rank-009 showed the CNN scores 2–3 points worse per game on rotated boards. Part of the test is therefore out of distribution for the current model, and any held-out-player val set will miss it.
- **Implication for retraining:** canonicalising the orientation (rotating each game so black's first move is upper-right) or symmetry augmentation could help on test even if it looks neutral on val. Only Public can judge that.

**Not checkable with this data:**
- rank drift over time: there are no dates;
- game results: there is no `RE` tag, and the last mover is only a proxy;
- opponent strength: the opponent is never a dataset player;
- komi and rules.

## Applied: player-disjoint split (`split.log`)

- **Rule:** val players are rank-007's held-out question players, taken in rank-007's random `order` per level.
  - Per level, k is the smallest k ≥ 40 whose players hold at least 10% of the level's games.
  - The val questions are those players' rank-007 questions. Because of k ≥ 40, they contain all 400 questions of the rank-008 humanSL pilot (`order < 40`). The humanSL features already computed can therefore be stacked with a CNN trained on the new split, without re-running KataGo.
- **Result:**

| | players | games |
|---|---|---|
| train | 7,492 | 894,359 |
| val | 515 | 105,641 (10.6%) |

| level | D | C | B | A | 1D | 2D | 3D | 4D | 5D | 6D |
|---|---|---|---|---|---|---|---|---|---|---|
| val players = val questions | 45 | 51 | 54 | 97 | 40 | 40 | 42 | 50 | 48 | 48 |
| val share of games | .105 | .102 | .102 | .102 | .131 | .104 | .100 | .104 | .104 | .102 |

- The val questions average 12.31 games, against 12.50 on test.
- **Asserts passed:** no player and no move sequence is in both train and val.

## Checks (`check.log`)

| check | result |
|---|---|
| `render_tutorial` vs `utils.SGFParseRankPrediction`, 2,000 random training games | 0 mismatches (bit-exact) |
| the same, 1,000 test games (500 `HD[1]`) | 0 mismatches |
| `train_moves.npy` vs Task 1's independent parse (`Task1_Project/data/moves.bin`), plus player / rank / game / colour / start / length per game | identical |
| rank-007 game references resolve to the right player and colour | 0 wrong |
| `best_model.pth` on the packed test games vs rank-003's saved S002 logits (10,000 games, same batches) | max abs diff **0**, argmax agreement 1.0000 |

**Speed:**
- Per game, rendering costs 0.44 ms against sgfmill's 17.6 ms, and parsing plus replay costs 0.43 ms. These figures come from a 400-game smoke test.
- `RankGames` random access runs at 2,267 games/s on one core. rank-001's training consumed about 125 games/s, so one loader worker covers the GPU about 18×.
- The tutorial's 166-minute extraction step and its 1.7 GB of shards are no longer needed.

## Independent verification (fresh sub-agent, own scripts; all 7 criteria PASS)

The verifier was given only the criteria and the file list, not these results.

| criterion | evidence |
|---|---|
| C1 renderer bit-exact | New seed (12345). 50 games per level, plus the 30 shortest and 30 longest (100 and 445 moves, so both the padding and the truncation paths ran): 560 games, 0 mismatches. 320 test games, 160 of them `HD[1]`: 0 mismatches |
| C2 replay = sgfmill | Code read against `boards.py:173-215`. 200 games replayed directly with sgfmill: the removal index of every stone equals `train_cap.npy` |
| C3 integrity | Starts are contiguous. Over all 224M moves, `cap` stays within `[i, n]` and no point is out of range. Player, game, rank and colour match the raw CSVs for all 1M rows (all 10 levels). The test table matches all 10,000 rows |
| C4 split | 8,007 players, each in one split. Val is exactly the first k per level by rank-007 `order`, k = 40–97. Every level has val share ≥ 0.10 |
| C5 no shared games | Hashes computed from the arrays, not the `h64` column. All 1M training games are distinct; train vs val has 0 hits and train vs test 0 |
| C6 val questions | 515 rows, identical to the rank-007 rows of the val players. All 6,340 game references resolve to the right player and colour |
| C7 `RankGames` | Lengths 894,359 / 105,641. 20 random items per split match. It pickles without copying the arrays |

**Verifier's side notes:**
- `TRAIN_DIR` reads through the `tutorial/training` junction. It points at the same files as `Go_Dataset/training`.
- The drop rules never fire on this data, so the split's assert is the live duplicate guard.

## Limits

- **515 val questions give about ±0.02 per score**, the same noise as Public. They are also unbalanced (A 97, 1D/2D 40).
  - For balanced comparisons, use the first 40 per level, which is the rank-008 set, or reweight per level.
  - A larger val set costs training players. 10% matches the tutorial's 100k val size, so it was kept.
- **1D keeps about 3% fewer training games** (86,858 against about 89,700 for the other levels). The minimum of 40 val players removes 13.1% of 1D's games, because 1D players are few and very active. Class weights could even this out if it matters.
- **Selection bias:** only players with at least 20 games of one colour can be val players, as in rank-007. Active players are over-represented.
- **The current CNN cannot be scored on this val set.** rank-001 trained on all these players. Only models trained on the new split can use it, and old-model vs new-model comparisons still need Public or the rank-003 val.
- **Not done:**
  - No change to the model input. Adding the target colour, history length or symmetry augmentation belongs to the retraining trial. `RankGames` already returns each game's colour.
  - Nothing has been uploaded to Kaggle. The training kernel would need these arrays as a dataset (about 900 MB) and a loader built on `RankGames`.

## Decision

- Use `data/` and `RankGames` for any retraining.
- Use `data/val_questions.csv` and the `val` split for its validation.
- The next step is the user's call: a colour-aware CNN retrain on the new split, about 10 h on a Kaggle T4.
- **Points the analysis adds to that retrain:**
  - Decide on orientation handling: canonicalise, augment, or leave it. Only Public can show the test-side effect (part 9).
  - Stack the simple per-question signals and test that on the new val (part 6).
  - Keep the `HD[1]` share as an unlabeled lead (part 8).
