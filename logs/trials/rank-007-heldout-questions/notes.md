# rank-007: a question set where every question is a different player

- **Date:** 2026-11-08
- **Track:** rank (競賽二)
- **Why:** rank-006 step A.
  - New per-question feature sources (humanSL, SE, engine features) need an evaluation in which the classifier that combines them is fit and tested on different players.
  - The rank-001 val split can't provide that: every player has training games (rank-006).
- **Code:** `src/heldout_questions.py`, written by a sub-agent from a spec. Claude checked the output independently (below).
- **Output:** `heldout_questions.csv`, 5,141 questions, about 1.3 MB.
  - Columns: `question_id, level, label, order, player_id, color, n_games, games`.
  - `games` holds `train_<LEVEL>:<row>` references into `tutorial/training`, where `row` is the 0-based pandas data-row index.
- **Python:** `ai-cup-go\.venv\Scripts\python.exe -I -X utf8`, CPU. `build` takes about 8 s and `check` about 22 s.

## How questions are built

```
python -I -X utf8 src\heldout_questions.py build      # seed 0
python -I -X utf8 src\heldout_questions.py check      # 3 questions per level vs the raw CSVs -> PASS
```

- **Eligibility:** a (player, colour) pair needs at least 20 games, so every drawn game count can be honoured. A player is eligible if at least one of their colours is.
  - The first version required only 5 games. That capped 1,720 of 7,190 draws and pulled the mean down to 11.08 games, so it was replaced.
- **Per level, seeded with `default_rng(0)`:**
  1. Permute the eligible players.
  2. One question per player: pick an eligible colour uniformly.
  3. Draw `n` from the 800 test `num_games` values.
  4. Sample `n` of that colour's games without replacement.
- **Matching the test set:** each question has one colour throughout, as in the test set.
- **Subsampling:** `order` is the random position within a level, so "first k per level" is a valid random subsample (`load_heldout(per_level=k)`).

## Checks

**Sub-agent:**
- `check`: PASS.
- Two builds give a byte-identical CSV (SHA-256 `ece496a4…e7cd700`).
- The build asserts:
  - no capped draws;
  - every player in exactly one level and at most one question;
  - `n_games` between 5 and 20.

**Claude, run separately on the CSV:**
- 5,141 questions and 5,141 unique players. The sub-agent's "4,741 in total" was an addition slip; its own per-level counts sum to 5,141.
- `n_games` equals the number of listed games in every row.
- Every game reference points into its own level's file. No game is used twice.
- `order` runs 0…n−1 within each level.
- Colours: 2,654 W and 2,487 B.

| level | D | C | B | A | 1D | 2D | 3D | 4D | 5D | 6D |
|---|---|---|---|---|---|---|---|---|---|---|
| questions | 559 | 465 | 555 | 698 | 373 | 471 | 481 | 463 | 521 | 555 |

**Game counts:** the mean is 12.34 here and 12.50 on test. Quantiles (10th / 50th / 90th):
- here: 5 / 10 / 20
- test: 5 / 12.5 / 20

## Limits

- **Selection bias:** only players with at least 20 games of one colour are used, which leans towards active players. Whether test players are chosen the same way is unknown.
- **Not a check for the current CNN:** every one of these players has games in the CNN's training split (rank-001 split by game). A CNN score on these questions is still optimistic.
- **Not a test-set proxy:** levels here are balanced only when you take the first k per level.

## Decision

Use for rank-008 (humanSL pilot) and any later calibrated per-question classifier.
