# rank-030: stack / direction-A weights, and the level mix of the test set (label-free prior per question size)

- **Date:** 2026-11-19
- **Track:** rank (競賽二)
- **Ask (user goal, 2026-11-19):** dev / holdout validation and public both ≥ 0.78 "with the same setup (only
  difference is test set)"; no overfitting, no hyperparameter over-tuning, no data leakage. PC GPU free, Kaggle GPU
  3 h left. Public leader 0.85. We are at S018: dev 0.7754, holdout 0.7855, public 0.7640.
- **Model:** nothing trained. Every input is an S018 product (frozen L1 stack, direction A fit `e2dp`). CPU only,
  except a 5-fold probe on saved embeddings (section 2, analysis only).
- **Python:** `ai-cup-go\.venv\Scripts\python.exe -X utf8`, run from `Task2_Project/`.
- **Code:** `r30.py` (this folder). Exploration scripts of sections 1–2 are copied to `explore/`.

## 0. Decision the user has to make (read this first)

Part (2) below uses a property of how the test set was assembled, not a better reading of playing strength:

- The test set does not hold 80 players per level. Label-free estimates say level A is about 1.5–1.7 times as
  common as the average level and 1D about half as common. That is the level mix of the **training players**
  (1,576 A players, 427 1D players with HD ≤ 1 games), so the test players look like a random sample of the same
  player population, not a per-level sample.
- The setup uses this as a prior: for a question of n games, levels are weighted by how many training players of
  that level own at least n games of one colour. One number (how far to move from the uniform prior) is estimated
  from the answered question set itself, without labels.
- **No test label is used.** What is used: the training labels' histogram, the test questions' sizes, and the
  pipeline's own answers on the test set (transductive). Whether adapting to the unlabelled test set counts as
  acceptable is the user's call, as it was for opponent identity (rank-020 section 0). Part (1), the two weights,
  does not depend on this decision; a weights-only candidate is written as well.

## 1. What was found (2026-11-19, exploration; scripts in `explore/`)

### 1.1 How the data set was assembled (raw files only)

- Every training file is 50,000 rows with the labelled player as black followed by 50,000 as white (`t5_order.py`:
  colour of adjacent rows equal 100% of the time). The files were filled per level and colour, by game.
- Players per level in training (HD ≤ 1 games): D 890, C 815, B 1,046, **A 1,576, 1D 427**, 2D 605, 3D 611, 4D 637,
  5D 656, 6D 706. Games per player: A 63 on average, 1D 231.
- File size by level (`t1_sizes.py`): players with 5–9 games are 254 A, 81 B, 24 C, 10 D and 6 dan players in total.
  Small files are kyu files.
- dev / calib / holdout hold only players with ≥ 20 games of one colour (rank-007's eligibility rule), 38–46 per
  level. Players with fewer games: 3,067 of 6,592 gallery players, none in calib, 14 in dev, 18 in holdout.
- Not a new id per rank (`h1_alterego.py`): 297 of 5,320 players have a near-duplicate style centroid (cosine ≥ 0.9),
  two thirds of them at the same level. Too few to use.
- Test questions are not time-ordered runs (`t4_rematch.py`): the same recognised opponent twice in one question is
  1.5–1.8 times as common as on dev, not the many-fold a run of consecutive games would give.

### 1.2 The test level mix (label-free; `p2_bbse.py`, `p4_mle.py`, `p6_em.py`, `p8_struct.py`)

Three estimators, each using dev + calib only to learn how the pipeline answers per true level:

| estimator | D | C | B | A | 1D | 2D | 3D | 4D | 5D | 6D |
|---|---|---|---|---|---|---|---|---|---|---|
| maximum likelihood on the hard answers, summed over sizes | 93 | 73 | 97 | **132** | **26** | 81 | 82 | 70 | 84 | 63 |
| the same with the stack alone / direction A alone | 91 / 80 | 60 / 97 | 106 / 85 | 148 / 133 | 21 / 22 | 59 / 100 | 74 / 71 | 107 / 63 | 58 / 83 | 76 / 66 |
| EM on the calibrated posteriors, bias taken out with dev + calib | 83 | 74 | 89 | **141** | **50** | 89 | 61 | 81 | 68 | 63 |
| uniform (what every decoder so far assumed) | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 80 |
| V1 = training players with ≥ n same-colour games, summed over sizes | 91 | 79 | 94 | 122 | 52 | 69 | 69 | 70 | 74 | 79 |

- Bootstrap SE of one cell is about 15 questions (and the 1D / 2D split is poorly identified). Robust part: A is
  far above 80, 1D far below; kyu share 0.50–0.55 for n ≤ 15 and 0.39–0.46 for n = 20 (uniform: 0.40).
- Structural candidates compared on the test answers (multinomial log-likelihood; no label):
  uniform −1848.5, **V1 −1840.9**, "descending fill" from a pool of 800 (small questions filled with small files)
  −1849.8, the same with a pool of 1,600: −1841.6. V1 has no fitted number and fits best.
- The EM estimate on dev and calib themselves (true mix uniform) is biased the same way on both
  (A × 0.57, 1D × 1.5, 2D × 0.65): the posterior over-assigns 1D. A level-offset vector fitted to remove it does
  not change the score (section 1.3), so it is left alone; the estimators above correct for it.
- Earlier evidence that fits: S013 (no balance constraint) beat S012 (80 per level) by +0.014 on public; rank-020
  section 13.3 saw "kyu levels over-predicted in both splits"; rank-026 saw the off-equilibrium small questions.

### 1.3 Calibration variants (cross-fitted between calib and dev; `p5_calib.py`; this READ DEV, six variants at once)

| variant (fitted on calib → scored on dev; fitted on dev → scored on calib) | dev paired | calib paired |
|---|---|---|
| one temperature / one per size | +0.0001 / −0.0002 | +0.0000 / +0.0001 |
| temperature per size + level offsets | +0.0002 ± 0.0027 | +0.0008 ± 0.0021 |
| **one weight for the stack, one for direction A** | **+0.0049 ± 0.0026** | **+0.0020 ± 0.0030** |
| the same per size (8 numbers) / + level offsets (17 numbers) | +0.0054 / +0.0057 | +0.0019 / +0.0025 |

- The two-weight form is the smallest one that gains; more numbers add nothing. Fitted values agree: calib
  (0.59, 0.85), dev (0.52, 0.75). The stack is down-weighted more than A: with the stronger identity model of
  rank-024 the stack's evidence overlaps with A's more than weight 1 allows. (rank-024 section 1 tried weights
  with rank-020's weaker A and found nothing.)

## 2. Players with small files (analysis only; `e1_smallfile.py`)

About a fifth of the test questions should come from players with fewer than 20 games of one colour (V1: 36% of
n = 5, 27% of n = 10, 14% of n = 15), and local validation holds none. Checked on all 7,680 labelled players with
≥ 5 same-colour games, one test-like question each: direction A from the all-players pool-B probabilities, with the
target's own confident sides removed from every candidate's personal profile (so the target's label is not in his
own evidence), and a 5-fold (by player) level probe on the saved style embeddings as a stand-in for a strength model.

| files (max games of one colour) | players | A alone, n = 5 | probe alone, n = 5 |
|---|---|---|---|
| 5–9 | 947 | 0.631 | 0.499 |
| 10–14 | 539 | 0.698 | 0.535 |
| 15–19 | 276 | 0.671 | 0.543 |
| 20–39 | 423 | 0.693 | 0.557 |
| 40–79 | 312 | 0.634 | 0.513 |
| 80+ | 531 | 0.637 | 0.571 |

- **Direction A works on small-file players as on the others** at the same question size. The strength probe is
  somewhat more compressed toward the middle for them (D players read +1.3 levels instead of +0.9, 6D −1.2 instead
  of −0.9). No sign of a population the pipeline cannot read; nothing was built on this.
- Level A is the hardest level for direction A (0.54 small files, 0.63 large) and the most common level on test.
- Not measured: the real stack on small-file players (its base models trained on them; cnn_v2 has 129 unseen ones
  in its internal-validation slice, the per-move models none).

## 3. Setup C6 (frozen before the reads below)

See the docstring of `r30.py`. In short:

1. `z = ws × stack + wa × LLa`, (ws, wa) by cross-entropy on labelled draws 0–7 (2 numbers).
2. Prior for a question of n games: `V1_n(L) ** lam`, V1 = level histogram of the training players with ≥ n HD ≤ 1
   games of one colour (the scored part's players left out); `lam` from the grid 0, 0.25, …, 2 by the likelihood of
   the question set's own uniform-prior answers under the labelled draws' confusion matrix; kept only if it beats
   `lam = 0` by 1.92 nats (5% likelihood-ratio test), otherwise the prior stays uniform.
3. Expected-score decoding, no balance constraint.

Design history, for the record: the rule first had no threshold; on calib it then picked `lam = 0.25` on three of
eight balanced draws (cost 0.002) and on dev `lam = 0.5` on one draw (exploration read: 0.7801 against 0.7806 with
weights only). The 5% threshold was added for that reason, before the formal reads.

Simulation (`r30_sim.txt`): 800-question sets re-drawn from the labelled draws with level mix `V1 ** lam_true`:

| drawn from | true lam 0 | 0.5 | 1.0 | 1.5 |
|---|---|---|---|---|
| dev: rule − uniform prior | +0.0000 | +0.0008 | +0.0051 | +0.0124 |
| calib: rule − uniform prior | −0.0000 | +0.0026 | +0.0115 | +0.0221 |

The rule costs nothing when the mix is uniform and recovers nearly the whole gain of the true prior otherwise.
The simulation re-draws players with ≥ 20 games only; it covers the level mix, not small files.

## 4. Pre-registration (written before `r30.py dev`, `test`, `holdout` were run in their final form)

- **Dev read 8** (`r30.py dev`): weights and confusion from calib, V1 without the dev players. Reported: S018's
  setup, weights only, C6. Dev was already read in exploration (sections 1.3 and 3); this is the same number
  computed by the final code.
- **Test candidates** (`r30.py test`), written before the holdout read: `candidate_20261119_c6_weights_prior.csv`
  (primary) and `candidate_20261119_c6w_weights_only.csv`. Weights and confusion from calib + dev, V1 from all
  training players.
- **Holdout read 4** (`HOLDOUT_FINAL=1 r30.py holdout`), once, after the candidates exist: weights and confusion
  from calib + dev, V1 without the holdout players, the same three lines. Nothing is chosen from it. The goal's
  local half holds for C6 if dev and holdout are both ≥ 0.78. As before, dev and holdout are each other's gallery
  (rank-024 section 11), so they are not two independent confirmations.
- On balanced local draws the rule is expected to keep `lam = 0`, so C6's local score is the weights-only score;
  the prior's effect can only show on the test set. Expected there, if the mix is V1: about +0.005 to +0.012.

## 5. Results (2026-11-19 01:30; logs `r30_fit.txt`, `r30_dev.txt`, `r30_calib.txt`, `r30_sim.txt`, `r30_test.txt`, `r30_holdout.txt`)

| set (draws 0–7) | S018 setup | weights only | **C6 = weights + prior rule** | paired C6 − S018 | lam chosen |
|---|---|---|---|---|---|
| calib (weights from dev) | 0.7733 | 0.7754 | 0.7754 ± 0.0102 | +0.0020 ± 0.0030 | 0 on all 8 draws |
| **dev read 8** (weights from calib) | 0.7754 | 0.7803 | **0.7803 ± 0.0094** | +0.0049 ± 0.0026 | 0 on all 8 draws |
| **holdout read 4** (weights from calib + dev; once, 01:31, after the candidates) | 0.7855 | 0.7891 | **0.7891 ± 0.0098** | +0.0036 ± 0.0022 | 0 on all 8 draws |

- Weights (stack, A): calib (0.588, 0.845), dev (0.515, 0.746), calib + dev (0.551, 0.791), used for holdout and test.
- By size, holdout: n = 5 0.721 → 0.739, n = 10 0.793 → 0.793, n = 15 0.803 → 0.805, n = 20 0.822 → 0.817.
- **The local half of the goal holds for C6: dev 0.7803, holdout 0.7891.** Dev is 0.03 SE above 0.78: it holds as a
  number, not with a margin.
- On the balanced local sets the rule keeps the uniform prior, so the local numbers are the weights' effect only.
  Forcing `lam = 1` there costs 0.004 (dev) to 0.009 (holdout), as it must on a set that really is balanced.
- **Test (label-free):** `lam` = 1.00; log-likelihood gain over the uniform prior 7.62 nats (0.75: 7.50, 1.25: 6.43);
  public half alone 1.00 (+4.82), private half alone 0.75 (+3.04).
- **Candidates** (not uploaded; the user uploads):

| file | sha256 | answers per level D…6D | differs from S018 (public / private) |
|---|---|---|---|
| `candidates/candidate_20261119_c6_weights_prior.csv` **(primary)** | f64bc4a248f6274c | 84, 84, 96, 115, 52, 77, 79, 74, 69, 70 | 30 / 22, all by one level; by size 24 / 10 / 9 / 9 |
| `candidates/candidate_20261119_c6w_weights_only.csv` | caa817cb34c747dc | 81, 91, 96, 96, 68, 78, 78, 75, 67, 70 | 24 / 20 (2 by more than one level) |

- Public expectation for C6, not a promise: S018's 0.7640 plus about +0.004 (weights) and +0.005 to +0.012 (prior, if
  the mix is V1), so about 0.773–0.780; 30 changed public answers carry about ±0.008 of noise of their own.
  **≥ 0.78 on public is somewhat less than an even bet for this file.**

## 6. Independent verification (fresh agent, own code, 2026-11-19 ~01:40)

Given the criteria and file list only; its script is `verify_r30/v.py` in the session scratchpad. **All criteria pass.**

| criterion | result |
|---|---|
| weights refitted with another optimiser | equal to 0.0001 on calib, dev, calib + dev |
| dev scores recomputed (weights and confusion from calib, V1 without dev players) | 0.7754 / 0.7803 / 0.7803; lam 0 on all draws |
| holdout scores recomputed from the saved arrays (no second run of the read) | 0.7855 / 0.7891 / 0.7891; lam 0 on all draws |
| label hygiene | no test label exists in the code path; holdout labels only in scoring; dev labels in neither weights, confusion nor V1 for the dev read (V1 table recomputed from the raw tables); the rule uses only the set's own answers |
| candidates | both 800 / 800 recomputed, 800 rows, sample order, valid names, SHAs as above |
| test likelihood profile | peak at lam 1.0, +7.62 nats; public 1.0 (+4.82), private 0.75 (+3.04) |
| players per level, balanced local draws | 890, 815, 1046, 1576, 427, 605, 611, 637, 656, 706; same count per level in every draw |

Its findings, all accepted:
1. The two-weight form was picked after six variants were read on dev at once (section 1.3): a mild selection
   effect on dev's +0.0049. Holdout is the first read of that form (+0.0036).
2. The 1.92-nat threshold was added after exploratory reads; it does not touch the local scores (lam is 0 everywhere).
3. **Dev and holdout say nothing about the prior.** Its value rests on the simulation and the label-free test
   likelihood. If the test mix is not close to V1 the prior can hurt (forced on a balanced set: −0.004 to −0.009).
4. Not verified: what the frozen L1 stack was trained on (earlier trials' audits cover it).
5. The ± values treat the weights as fixed, so the paired errors are slightly narrow.
6. The smoothing constant 0.25 and the lam grid are hand-set; the test profile is flat between 0.75 and 1.0.

## 7. Also measured, nothing built (scripts in `explore/`)

- `g1_result.py`: the game result next to a recognised opponent's label. The owner made the last move in 45% / 49% /
  54% of even games against an opponent one level higher / equal / lower; that is 0.004 nats per recognised side
  between neighbouring levels. Nothing to use (rank-024 section 7 said "0.2 nats"; that figure was too high).
- `m1_members.py` (dev, cross-fitted over dev players): a weight per stack member next to direction A is worse than
  one weight for the whole stack (−0.009 ± 0.004); a corrective weight for the opponent-strength member is zero.
  The stack's inner weights do not need refitting next to A.
- On dev, direction A alone now scores 0.7608 and the stack adds 0.02 to it. `e2_curve.py`: A alone by the number of
  opponent sides recognised with p > 0.5 in a question (7,680 gallery questions): 0 → 0.56, 1 → 0.69, 2 → 0.76,
  3 → 0.78, 4–5 → 0.82, 6–8 → 0.85, 9+ → 0.86; a question of 5 games has 1.2 on average, of 20 games 4.5.
  **Recognising more opponents is what separates 0.78 from 0.85**; no cheap way to do that was found here.

- `n1_nobody_level.py`, `a2_parts.py`, `a3_fit.py`: how the unrecognised mass counts. `a2_parts.py` splits S018's
  per-game evidence into pn (nobody) and the recognised part and reproduces the stored LLa exactly (max difference 0)
  for calib, dev and test. A scale on pn (one number, per game condition, with a level slope, or a full table),
  fitted with the two weights and cross-fitted calib ↔ dev (this READ DEV again, six variants): cross-entropy
  improves (dev 0.8125 → 0.8011) but the score does not (dev −0.0012 ± 0.0024, calib +0.0036 ± 0.0032; richer forms
  −0.005 to +0.002). Dropped.

## 8. Pilot: a move-sequence encoder as a second kind of recogniser (started 2026-11-19 02:20; identity only)

- **Why:** section 7's curve says the score follows the number of recognised opponents, and every recogniser so far
  is the same snapshot CNN (two members, 0.40 held-out top-1 each, 0.44 together, 0.45 with exemplars). The one
  different matcher, the opening-token NB, added 4 points of top-1 from 12 moves. A model of a different kind may
  add more than a third CNN (+0.6 points).
- **Model** (`seq_pilot.py`): one token per move (point, own / opponent, move number, displacement from the previous
  move and from the mover's own previous move, "captured later"), transformer encoder, pooled over the player's own
  moves, same cosine classifier, classes and held-out games as `sid_val_d20` (validation gallery; asserted).
  No rank label is read.
- **Run:** Kaggle `aicup2026-go-r24-run` v5 (pushed 02:17, jobs `kaggle/r24/jobs_seq_val_pilot.json`), the last
  ~2.3 h of this week's quota: GPU 0 `seq_val_a` 6 layers × 256, GPU 1 `seq_val_b` 8 layers × 384; first 320 moves,
  batch 256, cosine fitted to a 2.25 h wall budget. On the PC the model runs at 118 games/s (6.3 h for 4 epochs),
  so the PC was not used. PC smoke tests: fp32 and fp16 paths, the budget branch, the final dump.
- **Pre-registered reading (identity only, before any result):** on the 28,045 held-out games, weights for
  CNN + NB + sequence scores chosen on one half of the players, top-1 among the CNN's 50 candidates reported on the
  other half. **Go on (train the leave-out and all-players members after the 2026-11-21 quota reset, refit the
  identity pipeline, one dev read) only if the sequence model adds at least 2 points of top-1 to CNN + NB.**
  Below that it is dropped and S018's recogniser stays.

- **Result (kernel finished 04:17; logs `seq_kaggle_log_gpu0.txt`, `seq_kaggle_log_gpu1.txt`, `seq_check.txt`):**
  - Speed on a T4 was 490 games/s (6 × 256) and 220 games/s (8 × 384), a quarter of what I assumed, so the 2.25 h
    budget held 5.1 and 2.3 epochs instead of 14.
  - Alone, held-out top-1: `seq_val_a` 0.132 (epochs: 0.009, 0.066, 0.105, 0.125, 0.130), `seq_val_b` 0.049. The CNN
    members reach 0.40 each.
  - Check on the report half (13,587 queries): CNN 0.4198, CNN + NB 0.4450, CNN + NB + sequence **0.4450** (the fitted
    weight of the sequence score is 0 for either run and for their average; next to the CNN alone it is −0.003).
  - **By the pre-registered rule the sequence encoder is dropped.** Caveat: it is a five-epoch model, so this says
    "not worth it at this budget", not "the idea cannot work"; a full run would need about 6 h per member on a T4.
  - Kaggle quota for this week is now used up (resets 2026-11-21 08:00).

## 9. S019 on the leaderboard (2026-11-19 08:08:56): C6, public 0.7735, 8/153

- **S019 = C6** (`submissions/2026-11-19_0808_rank_c6-weights-prior.csv`, sha f64bc4a2; uploaded by the user):
  **public 0.7735**, +0.0095 over S018 on 30 differing public questions (those carry about ±0.008 of noise).
  The expectation written before the upload was +0.009 to +0.016, so the step is at its lower end and consistent
  with it; one upload cannot separate the weights' share from the prior's.
- **The goal's numbers for one setup (C6): dev 0.7803, holdout 0.7891, public 0.7735.** The public half is missed by
  0.0065, which is 2.6 questions of 400 and a third of the public score's own noise (±0.02).
- Local minus public: 0.007 (dev) and 0.016 (holdout); for S018 it was 0.011 and 0.021.
- Nothing is chosen from this number. No further candidate exists; the weights-only file was not uploaded.

- After S019 (`a4_rho.py`, `a4_rho.txt`; READ CALIB AND DEV, eight variants, cross-fitted): the pairing table raised to a
  power (0.7, 1.3, 1.6; rows renormalised) and the personal-profile threshold at 0.5 instead of 0.8, with the two
  weights refitted each time. Power 1 is the best or within one SE of it in both directions (dev: −0.004, −0.000,
  −0.003; calib: +0.002, −0.002, −0.004); threshold 0.5 gives +0.0007 ± 0.0015 (dev) and +0.0016 ± 0.0016 (calib).
  Nothing changed: direction A's fitted numbers sit at their optimum for this recogniser.

- `h2_hdcount.py` (gallery testbed): the number of HD[1] games in a question as a population likelihood scores 0.24
  alone (chance 0.17) and adds +0.0009 ± 0.0014 to direction A. Nothing to use.
- **A third large CNN member was already measured and is worth nothing; my recommendation of it (chat, 2026-11-19,
  "expected about +0.003") was wrong.** rank-025's composition G2 = d20 + w192 + d30 has 0.9 points more identity
  top-1 and the same calib score as e2dp (0.7732 against 0.7733). Re-scored here with the two weights fitted
  in-sample on calib for each: e2dp 0.7750, G2 0.7751 (paired +0.0001 ± 0.0023), G1 (d30 + w192) −0.0006 ± 0.0030.
  For comparison, the steps that did move calib: exemplar scores +0.003, personal profiles +0.006 (same scoring).
  **No encoder job was prepared or pushed for the 2026-11-21 reset.** More CNN members of this kind raise top-1 by
  a little and the score not at all.

## Not done

- The weights-only candidate was not uploaded, so the public effect of the prior alone is not measured.
- The real stack on small-file players (section 2).
- A richer prior than one number along V1 (the per-level estimates of section 1.2 are too noisy to fit freely).
- rank-028's 20 × 128 per-move run still waits for the Kaggle quota reset (2026-11-21); the m1 probe above suggests
  a better stack member is worth less than rank-028 assumed, since the stack now adds 0.02 next to A.
