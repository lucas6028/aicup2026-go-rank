# rank-021: data profile (statistics of training v1.1 and the rank test set)

- **Date:** 2026-11-12
- **Track:** rank (競賽二)
- **Ask:** "explore the data, analyze and statistics output to artifact".
- **Model:** none. Nothing trained, nothing uploaded. CPU only.
- **Data:** raw CSVs only. Training v1.1 (`ai-cup-go/data/aicup2026-go-dataset-v1.1/training/`, 10 files, HD tags) and
  `ai-cup-go/data/aicup2026-go-dataset/test_2/tests/rank_prediction_test_{public,private}.csv`. No sampling. It does not
  read `Task2_Project/data/` (so it is an independent re-count of rank-010 and rank-016).
- **Python:** `ai-cup-go\.venv\Scripts\python.exe -I -X utf8`.
- **Output:** the page <https://claude.ai/artifact/R2zfpn7w2BX2zfXwQJawMb> (private to the user's claude.ai account).
  Its page source is `dashboard_page.html` and its eight data files are `datasets/*.csv`.

## Commands and run times

```
python -I -X utf8 eda.py  <train_v1.1_dir> <tests_dir> eda_stats.json   # 188 s (152 s parsing with 5 processes)
python -I -X utf8 eda2.py <tests_dir>                                    # under a minute, needs eda_stats.json.train.pkl from eda.py
python -I -X utf8 make_csv.py                                            # writes dash/*.csv (make dash/ first)
```

`eda.py` caches the parsed per-game table as `eda_stats.json.train.pkl` (not copied here, about 150 MB).

## Re-counts that agree with rank-010 / rank-016

1,000,000 training and 10,000 test records in the strict official format; 0 duplicates inside training, inside test and
between them; 8,007 players, none in two levels; players and games per player per level; game-length quantiles; test
HD {0: 7,720, 1: 2,280}; HD shares per level.

One number differs from the rank-016 text: HD>=2 is **36,421 games = 3.6%** of training. rank-016 section 3 says 4.2%, but
its own table (1.5 + 1.0 + 1.1) also gives 3.6.

## New in this trial

1. **Test question sizes are fixed:** exactly 100 questions at each of 5, 10, 15 and 20 games in each split.
2. **Test against a level-balanced training reference** (one unit per player and colour with >= 5 HD<=1 games, mean per
   level, then the ten levels equally; z = gap in standard errors of the mean over 800 questions; `datasets/shift.csv`):
   - HD[1] share 22.8% vs 18.9%, z +4.2. Inside the range of level means (11.8 to 33.5), so a mix tilted to D/C would
     also give it.
   - Player made the last move 53.4% vs 51.1%, z +3.2, above every level mean (48.1 to 53.1). No level mix explains it.
   - Opponent move distance z -2.8, own second-line share z +2.6, early 3-3 z +2.6. All small in absolute terms.
   - Length, own/opponent first-line share, own distance, first-move kinds: |z| <= 1.5.
   - The test level mix is unknown, so these are gaps against an assumed balanced mix, not proven shifts.
3. **Public vs private:** largest gap over 13 question-level statistics is 1.4 standard errors.
4. **Variance split of simple per-game statistics** (players with >= 10 HD<=1 games, method of moments;
   `datasets/signals.csv`): level explains 0.06% to 4.5% of per-game variance; 83% to 97% is game-to-game.
   - Opponent distance to the previous move: only 4.9% of variance is between players of one level, against 13.2% for
     the player's own distance. So at 20 games level explains 32.3% of the opponent average and 19.6% of the own
     average (limits 47.9% and 24.3%). Per-player Spearman with level: 0.60 (opponent) vs 0.46 (own).
   - Same direction as rank-020 e1 and the permove_opp gain in rank-017, now with a reason: opponents change every game,
     so their average carries less personal style.
5. **Concentration:** top 10% of players hold 44.4% of games; inverse-Simpson effective players 2,655 of 8,007
   (per level 168 at 1D to 563 at A).
6. **HD>=2 at 6D:** the labelled player is Black in 27.5% of them (59% to 77% at D to 5D), and 6D has the largest HD>=2
   share (8.3%).

## Decision

No pipeline change made. Candidates this points to, none tested: opponent-side versions of any own-side feature that
is not yet mirrored; checking whether the +2.3 point last-move gap matters for calibration.

## Not done

- No engine or model-based statistic; nothing about move quality.
- Opponent identity (rank-020) is not recomputed.
- The z values use an assumed level-balanced test mix. No multiple-comparison correction over the 13 statistics.
- The variance split treats levels as ten equal groups and ignores colour and HD[1] effects.
- The page was run in a local jsdom harness (0 errors at 900 px and 368 px wide); it was not seen in a real browser.
