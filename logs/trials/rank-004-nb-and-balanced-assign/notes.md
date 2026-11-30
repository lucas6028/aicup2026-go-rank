# rank-004: does the Task 1 technique (Naive Bayes + forced assignment) transfer to rank?

- **Date:** 2026-11-08
- **Track:** rank (競賽二)
- **Question:** Task 1 (team, `Task1_Project/`) gets public 0.9757 from Naive Bayes on hand-made move tokens plus a
  one-to-one assignment. Does any part of that help Task 2?
- **Data:** `Task1_Project/data/{moves.bin,index.csv}` (1M training games), `Go_Dataset/task2_tests`, and the saved
  S002 logits in `rank-003-aggregation-rules/rank_logits_{val,test}.npz`. Nothing was trained, nothing uploaded.
- **Python:** `Task1_Project\.venv` (numpy, scipy, pandas), `PYTHONUTF8=1`. Scripts were run from a scratch folder;
  copies are here. They import `common2.py` and use absolute paths into the team clone.

## Commands (all CPU; run times from the script output where printed)

```
python check_tok.py     # vectorised tokenizer == Task1 features.game_tokens on 200 random games   (not timed)
python dedup.py         # test games vs training games, 40-move prefix hash, all 8 symmetries      (3 s)
python nb_rank.py       # B: player-overlap test; C: Naive Bayes with ranks as candidates          (80 s)
python assign_rank.py   # balanced-assignment rule on the S002 logits                              (4.5 s)
python bbse.py          # is the test rank distribution balanced? (confusion-matrix check)         (not timed, seconds)
```

## Results

**A. Exact duplicates: none.** 0 of 10,000 test games share a 40-move prefix with any training game, in any of
the 8 orientations. (Within training, 392 of 1M prefixes repeat, so the hash works; a rotated training game was
recovered as a positive control.)

Also found: test SGFs carry `HD[0]`/`HD[1]` (2,280 of 10,000 games are `HD[1]`, mixed inside 510 of 800
questions). Training SGFs have no `HD` tag at all, so nothing can be learned about it from training.

**B. Are test players training players? No.** Task 1's NB (weights op4 bg4 rs2 ln1 sf2) matched each question
against all 8,007 training players of the same colour. Calibration used 600 held-out questions (60 players per
rank, 5–20 games, same size mix as test):

| top-1 vs top-2 gap | 50% | 75% | 90% |
|---|---|---|---|
| (a) true player in gallery | 2.04 | 5.58 | 12.40 |
| (b) true player masked out | 1.68 | 3.32 | 5.60 |
| **test** | **1.74** | **3.60** | **5.73** |

Above the 99th percentile of (b): 10 / 800 test questions (1.25%), against 11.7% for (a). Test looks like (b):
the test players are not in the training set, so "identify the player, copy their rank" cannot work. Even
in case (a) it only scored 0.442 (player top-1 accuracy 0.295 among 8,007 candidates). Copying the rank of the
nearest *other* players (style neighbours) scores 0.23.

**C. Naive Bayes with the 10 ranks as candidates, players disjoint (honest split): 0.339 at best.**

| features | score | exact |
|---|---|---|
| always "A" | 0.174 | — |
| op / bg / rs / ln / sf / len alone | 0.293 / 0.316 / 0.311 / 0.241 / 0.314 / 0.236 | 0.17–0.22 |
| Task 1 weights | **0.339** | 0.230 |
| all equal | 0.305 | 0.197 |

The CNN (S002) gets public 0.517. NB alone is far behind; whether it adds anything in an ensemble was not tested
(the current val split is by game, not by player, so an NB built on it would identify the player and leak).

**D. Balanced assignment (the rank analogue of Task 1's one-to-one step).** Force each rank to be answered at
most N/10 times, maximising the summed expected score `prod_p @ GAIN.T` (`linear_sum_assignment`).

| rule | local val (balanced, 2,000 q) |
|---|---|
| logprob-argmax (S002) | 0.5016 |
| **balanced, cap = N/10** | **0.5363 (+0.035 ± 0.007)** |
| balanced, cap ×1.1 / ×1.25 | 0.512 / 0.511 |
| truth in proportion to players per rank (A 79 … 1D 22 of 400), 200 draws, cap 40 | +0.008 mean (10/50/90 pct −0.013 / +0.007 / +0.030) |
| heavy made-up skew (D,C ×3 … 4D–6D ×0.5), argmax vs balanced | 0.54 vs **0.37** |

- The val set is balanced by construction, so this self-test cannot validate the assumption. It only shows the
  upside if the test is balanced, and the downside if it is not.
- The gain is fragile: loosening the cap to ×1.1 drops it to +0.011, so nearly all of it comes from matching an
  exactly uniform truth. Val players also appear in training, so +0.035 is optimistic.
- Under the more realistic non-uniform alternative (ranks in proportion to players, as Task 1's `make_val_exam.py`
  samples) it still roughly ties (+0.008), because S002 itself over- and under-predicts some ranks (e.g. 1D: 80
  answers for 200 true).
- Evidence on the test: S002's answer counts are close to what the model gives on balanced data. L2 gap 23.6 (pub)
  and 22.9 (priv), against 14.2 / 19.5 / 25.0 (50/90/99 pct) for truly balanced 400-question val subsets. Test
  players are unseen, so test predictions are noisier and the gap is inflated. Compatible with balanced, not proof.
- On test it changes 190 / 400 public and 130 / 400 private answers versus S002.

## Upload candidate (2026-11-08, after the user judged it worth one slot)

- `src/rank_aggregate.py` gained the rule `logprob-balanced`: on test it balances public and private separately
  (40 answers per level each); on val it balances all 2,000 (200 per level). It imports scipy only for this
  rule, so `scipy==1.17.1` was added to `requirements.txt` and `requirements-lock.txt` and installed into
  `ai-cup-go\.venv`.
- Checks:
  - `--rule logprob-argmax` still regenerates S002 byte-identical.
  - `logprob-balanced` val score 0.5363, same as `assign_rank.py`.
  - Test: 320 / 800 answers change vs S002, the same 190 + 130 as before.
  - Format matches `sample_submission_rank.csv` (header, 800 rows, same order), with 40 per level per split.
- Command:
  ```
  python -X utf8 src\rank_aggregate.py logs\trials\rank-003-aggregation-rules --compare logs\submissions\2026-11-04_2348_rank_logprob-argmax.csv --rule logprob-balanced --write logs\trials\rank-004-nb-and-balanced-assign\submission_logprob-balanced.csv
  ```
- Files: `submission_logprob-balanced.csv` (the candidate), `rank_aggregate_balanced.txt` (output above).
- **How to read the public score:** S002 is 0.5174 and the noise is about ±0.02. Around 0.55 means the test is
  probably balanced, so keep it. Around 0.50 or lower means re-upload S002. In between tells you little.

## Result: S003

- Uploaded 2026-11-08 10:22:24 by the user (own AIdea account). File copied byte-identical to
  `logs/submissions/2026-11-08_1022_rank_logprob-balanced.csv`. The leaderboard showed the name truncated
  (`submission_logpr...csv`), so this assumes the uploaded file is this one.
- **Public 0.5283, rank 65/97.** S002 was 0.5174 (34/53 at the time; the board has since grown from 53 to 97 teams).
- **Reading:** +0.011 is inside the ±0.02 noise, so it doesn't show the test is exactly balanced. It does rule
  out the case that hurts: a strongly skewed test would have dropped Public to around 0.35. What's left is
  "balanced" (expected about +0.035 locally, optimistic) or "roughly player-proportional" (about +0.008), and
  both are ≥ S002 in expectation.
- **Kept S003 as the last upload.** This overrides the earlier rule of thumb above ("in between → lean back to
  S002"), which didn't account for the public result ruling out the bad case. It still assumes Private was
  generated like Public.

## Decision

- **NB / player matching for rank: drop.** No overlap with training players; NB alone 0.34 vs CNN 0.52.
- **Balanced assignment: a conditional candidate for one public upload.** The user uploaded it as S003 and it
  was kept (see Result above). Expected +0.035 if the test is exactly 40 per rank, about +0.01 if it follows the player mix, large
  loss only under heavy skew. Public noise is about ±0.02, so a single upload can only catch a big win or a big
  loss. If it loses, re-upload S002, since only the last upload counts.
