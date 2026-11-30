# rank-023: can the Task 1 test package (updated 2026-11-11) help Task 2?

- **Date:** 2026-11-12
- **Track:** rank (競賽二). Reads the player track's (競賽一) test package; changes nothing in either pipeline.
- **Ask:** "is task1 new dataset help task2?" after the 2026-11-11 notice that Task 1 got a second test set.
- **Model:** nothing trained, nothing uploaded. No rank label is fitted or scored.
- **Data:** `Go_Dataset/task1_tests/` (git-ignored), unpacked from
  `aicup2026_player_identification_v2_tests_20261108_fix_readme.zip` (35,831,860 bytes, downloaded by the user to
  `Task1_Project/data/`). Task 2 side: `data/test_games.csv`, `data/train_games.csv`, `data/train_hd.csv`, `*_moves.npy`.
- **Python:** `ai-cup-go\.venv\Scripts\python.exe -I -X utf8`, CPU.

## Command

```
python -I -X utf8 overlap.py <Task2_Project> <team repo root> overlap.json > overlap.txt     # 602 s (63 s without the canonical-orientation rerun)
```

## 1. What the package holds (104,200 games, all black-first and alternating, all with `HD[n]`)

| set | owners | games | per owner | black | HD1 | HD>=2 |
|---|---|---|---|---|---|---|
| original candidates, public / private | 400 / 400 | 40,000 / 40,000 | 100 | 100% | 16.6% / 17.0% | 0 |
| original questions, public / private | 400 / 400 | 5,000 / 5,000 | 5–20 | 100% | 15.5% / 17.7% | 0 |
| new candidates, public / private | **600 / 600** | 6,000 / 6,000 | 10 | 49.6% / 48.8% | 24.2% / 22.9% | 0 |
| new questions, public / private | 400 / 400 | 1,100 / 1,100 | 1–5 | 48.0% / 49.6% | 24.5% / 24.2% | 0 |

- The new pools have 600 candidates each, not 400 (the notice does not give the number). About 98% of them have games in both colours.
- No rank column anywhere. Like the Task 2 test set, no game is HD>=2.

## 2. Same game record? No

- 104,200 distinct move sequences. Identical to a Task 2 test game: **0**. Identical to a training game: **0**.
- 40-move prefix under each of the 8 board symmetries: 0 hits against the 10,000 test games and against the 1,000,000
  training games. Control: rotated copies of 100 test prefixes were all found.

## 3. Same players? Task 1's Naive Bayes as the detector

Method: rank-004's vectorised port of the Task 1 tokens and weights (op 4, bg 4, rs 2, ln 1, sf 2). Statistic: top-1
minus top-2 of the combined z-score over the candidates. Positive control: Task 1's own questions (the answer is in the
pool by rule). Negative control: 600 questions built from training players (HD<=1, one colour, 150 each of 5/10/15/20
games, seed 23). Second run: every game turned to one canonical orientation (the symmetry that makes the first 6
moves smallest), to remove board orientation as a shared signature.

### 3a. Task 2 black questions (396) against the original pools (800 candidates x 100 black games)

| gap | 10% | 50% | 90% | 99% |
|---|---|---|---|---|
| positive control (800 Task 1 questions) | 1.77 | 9.85 | 28.78 | 52.50 |
| negative control (600 training questions) | 0.22 | 1.37 | 5.21 | 13.46 |
| Task 1 questions against the *other* split's pool | 0.22–0.25 | 1.43–1.47 | 5.21–5.25 | 11.6–12.8 |
| **Task 2 black questions** | 0.22 | 1.47 | 5.23 | 14.82 |

- Task 2 looks like the negative control. Above its 99th percentile: 5 / 396 (1.3%); positive control 35.0%.
- Share of Task 2 black questions whose player is in the pools, from the exceedance of the negative control's
  90th / 75th / 50th percentile: **+0.9% ± 3.0, +4.5% ± 4.7, +4.2% ± 7.6** (± is one standard error). Zero is inside all three.
- Canonical orientation: +2.1% ± 3.1, +2.6% ± 4.9, +4.4% ± 8.1. Same reading.
- Side result: a Task 1 question's top-1 falls in its own split's pool for 97.5% (public) and 95.8% (private), and its gap
  inside the other split's pool equals the negative control. So public and private candidates do not share players.
- Two single questions stand out and may be real matches: `pub_q_0196 -> priv_p_0060` (gap 20.3, 25.2 after
  canonical orientation, 20 games) and `priv_q_0331 -> pub_p_0354` (41.3, only after canonical orientation). Not verified.

### 3b. Task 2 questions against the new pools (10 games per candidate, about 5 per colour), per colour

| | games as recorded | canonical orientation |
|---|---|---|
| black, Task 2 above the negative control's 99th pct | 15 / 396 (3.8%) | 5 / 396 (1.3%) |
| black, original Task 1 questions (test population, 5–20 games) | 12 / 800 (1.5%) | 2 / 800 (0.2%) |
| white, Task 2 | 5 / 404 (1.2%) | 8 / 404 (2.0%) |
| positive control (new Task 1 questions, 1–5 games), black / white | 9.9% / 6.1% | 6.0% / 9.5% |

- As recorded, black Task 2 questions show an excess (3.8% against 1% by chance). The hit questions are HD1-heavy
  (HD1 share 0.39 against 0.22 for all black questions), and the excess falls to chance level once orientation is
  removed. Reading: mostly board orientation shared by a sub-population (rank-010 already saw unusual orientation in
  test HD[1] games), not shared players.
- This detector is weak here: the positive control clears the threshold only 6–10% of the time. So 3b cannot rule out
  a few percent of shared players; it only shows no broad overlap.
- Pairs that pass in both runs: `pub_q_0235 -> priv2_p_0190`, `pub_q_0244 -> priv2_p_0412`, `pub_q_0073 -> priv2_p_0519`,
  `pub_q_0220 -> priv2_p_0163`. Not verified.

## Decision

No change to the Task 2 pipeline. The package carries no rank labels, shares no game with the Task 2 test set or the
training set, and Task 2 question players are not in its pools beyond what chance gives (original pools: at most
about 7% at two standard errors, best estimate 1–4%).

## Not done

- White Task 2 questions against the original pools (those pools are black only).
- Task 2 *opponent* sides against the Task 1 pools. It would need a rank guess for each Task 1 candidate (no labels),
  and a one-game query is weak for this detector.
- The six candidate pairs above were not checked with the rank-020 encoder.
- No use of Task 1 games as unlabelled data for encoder pre-training.
- Rules: whether one task's test data may be used in the other was not checked.
