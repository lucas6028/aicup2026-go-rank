# rank-019: second permove model on the PC (6×96, about 15× the pilot's training)

- **Date:** 2026-11-09
- **Track:** rank (競賽二)
- **Owner:** permove. Suggested by the leader at 11:35.
- **Why:**
  - The PC GPU is idle while cnn and permove (rank-015) train on Kaggle.
  - A second permove model is a cheap ensemble member for the stacker.
  - It is a fallback if the Kaggle run fails.
- **Code:** `src/permove/` unchanged from rank-015 (design, leak guard and calibration all described there).
- **Driver:** `pc_run.sh`.

## Setup (fixed before the run)

**Model:** 6×96 trunk (1.26M params), fp32, NCHW: the rank-015 pilot config, which scored dev 0.478. Seed 1.

**Data:**
- every HD≤1 training game: train_v2 minus the 400 calibration players (`rank-015-permove/calib_players.csv`, SHA
  `53c1852d…411c`), 698,408 games;
- HD planes on.

**Training:**
- 320 train-min with the wall-clock cosine schedule;
- batch 512, AdamW lr 1e-3;
- monitor on 32,768 calibration-player positions every 20 min, checkpoint every 30 min;
- `best.pt` plus the same checkpoint rule as rank-015.

**Abort rule (leader):** abort if training runs below 1/3 of the pilot's rate (< 210 pos/s) after 11 min.

**Inference:** every own move on the dev/holdout/calibration full HD≤1 pools and the 10,000 test games, fp32,
batch 1024. Expected about 16.7M positions at about 2,500 pos/s, so about 1.9 h.

**Outputs:** `data/preds/permove/permove_pc_{dev,holdout,test,calib}.npz` (amendment A3), in the same format as
rank-015: `logp` = both, plus `logp_gen`, `logp_disc` and `feat`. The per-game features stay in
`data/preds/permove/pc/`. Under A3 the stacker averages this `logp` with the Kaggle run's.

**Pre-registered dev evaluation** (same as rank-015):
- gen / disc / both, with both primary;
- `agg='sumlogp'`, A2 draws (200 × 380, core), pools `ad83752b`;
- balanced decoding primary, with expscore and argmax;
- the n = 5/10/15/20 curve;
- no other variant on dev. Holdout is not scored.

**GPU lock:** held from start until inference ends, expected about 19:30.

## Log
- 11:21 lock taken. Leak guard as in rank-015: 698,408 training games of 6,559 players; train∩dev, train∩holdout,
  train∩calib and calib∩(dev∪holdout) all 0; `evalkit.assert_no_leak` OK.
- 11:32 rate check OK: 698 pos/s, against the 210 abort threshold. The steady rate was 600–830 pos/s, including the
  board rebuild, fp32 on the throttled PC.
- 16:49 training done: 25,840 steps, 13.23M samples (14× the pilot), 320.0 train-min, 5 h 28 min wall.

**Monitor on 32,768 calibration-player positions:**

| train-min | ce_true | adv | top-1 | rce | racc |
|---|---|---|---|---|---|
| 19.7 | 2.176 | 0.0055 | 0.435 | 2.182 | 0.155 |
| 59.7 | 1.937 | 0.0124 | 0.470 | 2.186 | 0.159 |
| 99.6 | 1.832 | 0.0138 | 0.496 | 2.116 | 0.172 |
| 159.5 | 1.761 | 0.0179 | 0.507 | 2.140 | 0.172 |
| 219.5 | 1.713 | 0.0195 | 0.521 | 2.092 | 0.179 |
| 279.4 | 1.685 | 0.0206 | 0.526 | 2.072 | 0.188 |
| 320.0 (final) | **1.680** | **0.0208** | **0.526** | **2.070** | **0.190** |

- Pilot final for comparison: 2.003 / 0.0081 / 0.457 / 2.148 / 0.156.
- **Checkpoint:** the rule picked `model.pt` (final rce 2.0701, best 2.0705 at step 25,793).
- **Training-batch losses at the end:** gen 1.676, rank 2.03, against 1.680 and 2.070 on the calibration players.
  - A small rank-head gap (about 0.04) has opened: some fitting of player styles.
  - Calibration rce still improved until the end, so it is not overfitting yet.
- **Inference:** 17:00–18:35, every own move, fp32 batch 1024. Rate and positions:

  | set | positions | pos/s |
  |---|---|---|
  | dev | 5,866,837 | 2,682 |
  | test | 1,111,124 | 2,827 |
  | calib | 4,791,529 | 2,740 |
  | holdout | 4,859,143 | 2,760 |

  - `moves_per_game = 0` in every feature file.
  - Lock released at 18:34.
- **Calibration** (calibration players, R = 100, in-sample):

  | form | a | c | question CE | balanced |
  |---|---|---|---|---|
  | gen | 0.119 | — | 1.645 | 0.479 |
  | disc | — | 0.00484 | 1.474 | 0.538 |
  | both | 0.0404 | 0.00406 | 1.458 | 0.544 |

## Dev evaluation (pre-registered, done once; `calib_score.log`)

Setup: A2 draws `make_draws('dev')` = 200 × 380 (core), 12.41 games per question, pools `ad83752b`,
`agg='sumlogp'`.

| variant | balanced (primary) | expscore | argmax | per level (balanced) D … 6D |
|---|---|---|---|---|
| gen | 0.4905 ± 0.0120 | 0.4901 | 0.4858 | .78 .58 .54 .46 .36 .33 .38 .37 .51 .59 |
| disc | 0.5417 ± 0.0117 | 0.5382 | 0.5382 | .74 .63 .58 .49 .45 .38 .49 .46 .56 .65 |
| **both** | **0.5524 ± 0.0120** | 0.5501 | 0.5495 | .78 .64 .59 .51 .45 .38 .49 .45 .58 .65 |

**Curve**, balanced (expscore), fixed games per question:

| variant | n = 5 | 10 | 15 | 20 |
|---|---|---|---|---|
| gen | 0.465 | 0.489 | 0.501 | 0.504 |
| disc | 0.496 | 0.543 | 0.561 | 0.570 |
| both | 0.516 (0.510) | 0.554 (0.549) | 0.569 (0.564) | 0.579 (0.574) |

**Coverage** (`check_outputs.py` → `check_outputs.log`): ALL OK.
- dev: 52,748 games, every core+full pool gid.
- holdout: 44,062 games, every pool gid. Written, not scored.
- test: all 10,000 games.
- calib: 43,337 games, a superset of humansl's canonical `calib_pool.csv` (11,490 gids).
- `n_moves` equals the own-move count for every game.

### Reading

- **Gain over the pilot:** 0.478 → **0.552** balanced (+0.074, about 4 SE). It comes from 14× the training and
  scoring all own moves instead of 30.
- **The generative evidence now carries real signal.** It scores 0.49 alone, against 0.35 in the pilot, and adds
  +0.011 to the disc head in "both". The true-head advantage grew from 0.008 to 0.021 nats/move.
- **Against the references:** above humanSL zero-shot (0.508, rank-008), the old CNN on seen players (about 0.53)
  and the public-LB best (0.528). This is on dev, a different question set from those references.
- **The curve still rises** (+0.063 from 5 to 20 games, +0.025 from 10 to 20). The between-player ceiling has not
  been hit at this model size.
- **Weakest levels:** 1D–4D (0.38–0.49), the "squeezed dan" problem, now partly relieved. 2D is the hardest at 0.38.
- **Files:** `data/preds/permove/permove_pc_{dev,holdout,test,calib}.npz`. `logp` = both, plus `logp_gen`,
  `logp_disc`, `feat` [N, 53], `feat_names` and `n_moves`.

## A5: opponent-move evidence (leader request 18:55; protocol Amendment A5). Information, not a model choice

**What ran** (`opp_run.sh`, 18:53–19:31 under gpu.lock, 37 min in all):
- Model: frozen rank-019 `model.pt`.
- Moves: the moves of the **non-target colour** (`infer.py --opponent 1`), with planes relative to the mover.
- Sets and speed:

  | set | games | positions |
  |---|---|---|
  | dev core | 14,091 | 1.57M |
  | holdout core | 13,471 | 1.49M |
  | canonical calib pool (`data/humansl/calib_pool.csv`, SHA e4bf4c36…) | 11,490 | 1.28M |
  | test | 10,000 | 1.11M |

  About 2,800 pos/s.
- Calibrator: the **unchanged** rank-019 calibrator (`permove_pc_calibration.json`) applied with
  `calib.py --apply-json`. No refit, no retraining.
- Files: `data/preds/permove/permove_pc_opp_{dev,holdout,test,calib}.npz`, same contract. `n_moves` = the
  opponent's move count.
- Coverage (`check_outputs.py --opp 1`): ALL OK. dev/holdout core complete, calib = calib_pool, test = 10,000.
  Holdout written, not scored.

**Dev, scored once** (A2 draws 200 × 380, core, pools `ad83752b`, `sumlogp`, both):

| | balanced | expscore | argmax | per level (balanced) D … 6D |
|---|---|---|---|---|
| opponent moves only | **0.5902 ± 0.0110** | 0.5871 | 0.5880 | .80 .67 .62 .54 .48 .42 .54 .53 .61 .69 |
| target's own moves (above) | 0.5524 ± 0.0120 | 0.5501 | 0.5495 | |

**Reading:**
- **The opponents' moves say more about the player's level than the player's own moves do** (+0.038).
- **Why:**
  - The server matches opponents by rank, so they are near the target's level.
  - A question's opponents are about a dozen different people, so their evidence averages out individual style.
  - The target's own moves all carry one player's idiosyncrasies. That is the between-player spread that
    limits every model.
- **Leakage, corrected 2026-11-09 after the leader's review:**
  - The model never trained on opponent moves.
  - Opponent identity is unknown: the data has no opponent ids, so an opponent could be a train_v2 player.
  - A shared game is ruled out: 0 h64 duplicates across splits and between test and train, checked by the leader.
  - Style memorisation is bounded by the small train-vs-calib rank-CE gap (2.03 vs 2.07).
  - The rank-matching signal is present in every test game too.
  - (The earlier wording, "opponents are never dataset players", was not verified and is withdrawn.)
- **Expected next:** the stacker combines own + opponent evidence. They are partly independent, so the
  combination should beat both.
