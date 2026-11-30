# rank-024: leave-out gallery (same setup locally and on test) and a per-move personal policy for recognition

- **Date:** 2026-11-14 (started 09:40)
- **Track:** rank (競賽二)
- **Ask (user goal, 2026-11-14):** dev / holdout validation and public both ≥ 0.75 "with the same setup (only
  difference is test set)"; no overfitting, no hyperparameter over-tuning, no data leakage. PC GPU free, Kaggle
  GPU 30 h. Public leader 0.80. We are at S014 0.7403 public (all-players gallery, never validated locally) and
  0.7488 dev / 0.7698 holdout for the validation-gallery pipeline (S013, public 0.7041).
- **Python:** `ai-cup-go\.venv\Scripts\python.exe -X utf8`, run from `Task2_Project/`.
- **Status:** C3 uploaded as S016: public 0.7419 (leaderboard entry). C2 uploaded as S015: public 0.7335 (S014: 0.7403). Dev 0.7705 / holdout 0.7976 did not carry over: direction B2 does not work on test players (section 17). Candidate C3 (no B2) written. A capacity probe is running on Kaggle.

## 0. Plan (written 09:50–10:20, before any result)

1. **Same setup.** S014's gallery holds every labelled player, so dev and holdout players are classes of its
   encoder and it has no local score. The local mirror of "test players are the only ones outside the gallery" is
   a **leave-out gallery**: to score dev, every labelled player except the dev players is in the gallery (calib
   and holdout players included); to score holdout, every labelled player except the holdout players.
   - Two encoders, same recipe as `data/sid/final1` (14 epochs, batch 256, seed 2026):
     `sid_xdev_s2026` (7,349 classes, 860,634 games) and `sid_xho_s2026` (7,361 classes, 876,752 games).
     Trained on Kaggle 2 × T4, one per GPU (`kaggle/r24/`, kernel `aicup2026-go-r24-run` v1, pushed 10:02).
   - All small fitted numbers (match softmax, β, identity calibration, ρ) stay the ones fitted on calib with the
     validation gallery (run1), where calib is outside the gallery. Nothing is fitted on dev or holdout.
2. **More recognised players.** Recognition is what moves the score (rank-020 §13.2). New matcher: a
   factorised personal policy (`src/fpp/`): P(move | position, player) = softmax(base + u_player · G) on top of
   the frozen rank-015 per-move trunk. One trunk pass scores a side under every player; a player nobody trained
   on gets a vector from 5–20 games by a small convex fit (what direction B lacks).
   - Pilot on the PC first (identity only, no rank label): single-game identification on the encoder's held-out
     games, alone and added to the encoder; few-shot recall of calib players' sides at fixed false-match rates.
   - Go on only if it adds clearly to the encoder (several points of top-1) or finds several sides per question.
3. Holdout was scored once (rank-020 §26). It is read again here only once, at the end, for the final pipeline,
   with no choice made on it. Dev is the development set; every dev read is listed below.

## 1. Checks that changed nothing (10:00–10:20; read existing files only)

| check | result |
|---|---|
| dev score by the player's total games (S013 pipeline, draws 0–7) | no trend: 0.785 (≤ 40 games), 0.711, 0.699, 0.756, 0.775, 0.770 (> 300). Low-activity players are not harder, so "test players are less active" does not explain the public gap. |
| self-estimated score of the stack alone, dev vs test | dev 0.697 (true 0.677); test 0.70–0.71 (public true 0.63–0.64). The stack is as confident on test as on dev and 0.05 less right. The gap is not weaker evidence; it is a shift the posterior does not see. |
| stack confidence by question size | self-estimate is flat in n on dev (0.694 → 0.701) while the true score rises 0.612 → 0.719: the stack is over-confident at n = 5 and under-confident at n = 20. |
| combiner fitted on calib (draws 0–7), read on dev (dev read, 4 variants): temperature; weights for stack / A / B; the same with n-dependent stack weight | CE improves 0.934 → 0.885, score does not: expscore 0.7488 → 0.7473 / 0.7471 / 0.7489 / 0.7484. **Dropped.** The product is over-confident (T ≈ 0.69) but the answers do not change. |

| label-free: stack vs opponent-label evidence (A) on test (`d4.py` in the session scratchpad). If test players "looked weaker than their label", the stack would sit below what the recognised opponents' labels say | mean(A − stack) over informative questions: dev +0.013 ± 0.016, calib +0.081, test (validation gallery) +0.019 ± 0.037, test (all-players gallery) −0.059 ± 0.034; the best constant shift of the stack is 0.0 to −0.1 levels on every test subset. **No level shift on test.** A shift correction has nothing to correct. |
| test question order (`d5.py`) | no structure: lag-1 autocorrelation of the expected level by question number 0.03 (private) / −0.01 (public); sizes and colours in random order; training rows are not grouped by player. |

## 2. Kaggle runs (account haoping6028; `kaggle/r24/push.py <jobs.json> "<msg>" [--kernel slug]`)

| kernel / version | pushed | jobs | result |
|---|---|---|---|
| `aicup2026-go-r24-run` v1 | 10:02 | leave-out encoders xdev, xho (seed 2026) | **failed after 7.5 min** at the first held-out evaluation: the renderer emits fp16 on a T4 and `evaluate()` / `infer.embed()` ran the model outside autocast (never hit on the PC, which uses fp32). Training speed 2,100 games/s per T4 (PC: 310). Cost about 0.13 GPU-h. |
| `aicup2026-go-r24-run2` v1 | 10:24 | see below | same bug, same 7.5 min. |
| `aicup2026-go-r24-run` v2 | 10:37 | `sid_xdev_s2026` (GPU 0), `sid_xho_s2026` (GPU 1): 14 epochs, then embeddings of every training and test side | running |
| `aicup2026-go-r24-run2` v2 | 10:38 | validation gallery (6,452 classes, same held-out games as run1 via `--split-seed 2026`): `sid_val_s7` = the run1 recipe with init seed 7 (control and second ensemble member); `sid_val_s7_crop` = the same with `--crop 0.5` (half of the training games cut at a random move in [max(40, n/2), n]) | running |

Fix: autocast in `sid/train.py: evaluate` and `sid/infer.py: embed`; checked on the PC with `FORCE_AMP=1` (new switch
in `cnn_v2/common.fast_settings`). The job list now lives in the kernel script, so two kernels can share the code dataset.

## 3. Personal policy (fpp) pilot on the PC (frozen 6×96 trunk, d = 64, 120 min, identity only)

- Early look at 16% of training (`data/fpp/early`, 600 held-out games): alone top-1 0.068 (encoder 0.398), the true
  player among its 50 best for 0.395; gain over the population policy 0.025 nats per move; among the encoder's 50
  candidates top-1 0.118. Added to the encoder the log-probability of the truth improves (−2.146 → −2.028) but
  top-1 does not (0.392 → 0.389). The quadratic (Fisher) approximation tracks the exact scores (r = 0.97).
- The training gain flattens near 0.03–0.035 nats per move. A 64-number linear change of the policy cannot hold a
  player's specific habits; the opening-token NB gets 0.21 from 12 moves by memorising exact lines.
- Reading: not the step change hoped for. It is finished and measured for the record (below), then ranked against
  the cheaper finds of section 4.

## 4. Direction B: how much is there, and how much do we find? (11:00, existing files only)

- **Oracle (`d6.py`, analysis only).** The all-players encoder has the dev players as classes, so it can say which
  anonymous opponent sides in OTHER players' files are a dev player's, as well as it recognises anybody
  (0.20 recognised sides per own game with p > 0.5; mean 42 per dev player, median 4). Turning those into level
  evidence with the frozen ρ: B-oracle alone 0.747, stack × B-oracle 0.801, **stack × A × B-oracle 0.820**
  (S013 pipeline 0.7488; the real B adds 0.003). So finding the question player's own sides is worth about as
  much again as everything rank-020 gained. It needs a matcher that works from the 5–20 games of a question.
- **What the two existing few-shot matchers do on sides whose player is (pseudo-)known (`d7.py`).** Sides that the
  all-players encoder gives to a calib player with p > 0.9 (15 per calib player and draw; 61% have the question's
  colour). Among the 400 calib questions of a draw, the true question is the best match for 94% of the
  same-colour sides with run1 encoder prototypes (87% for 5-game questions) and for 69% with NB opening profiles.
  At a threshold that 1 in 10,000 unrelated sides passes: 6.2% (prototypes) / 2.5% (NB) of the true sides pass.
  Caveat: the pseudo-truth comes from an encoder of the same family, so it favours the prototypes.
- rank-020 never combined the two for B (J1 = prototypes, J2/J3 = NB; with encoder-only A, prototypes gave
  +0.0086 on calib and NB less). **An unbiased benchmark (`b1_bbench.py`) and a PLDA back-end (`b2_plda.py`)
  follow.**

## 5. Results of the encoder runs (12:15–12:50)

| run (Kaggle T4, fp16) | classes | held-out games top-1 / NLL (12,000 games) | wall |
|---|---|---|---|
| run1 (PC, fp32; rank-020) | 6,452 | 0.384 / 3.60 | 7.6 h |
| `sid_val_s7` (control: same recipe, init seed 7) | 6,452 | 0.386 / 3.58 | 1.3 h |
| `sid_val_s7_crop` (+ time crop 0.5) | 6,452 | 0.390 / 3.55 | 1.4 h |
| `xdev_s2026` (leave-dev-out) | 7,349 | 0.392 / 3.55 | 1.6 h |
| `xho_s2026` (leave-holdout-out) | 7,361 | 0.400 / 3.54 | 1.6 h |

- The T4 control reproduces the PC run. **Time crop: +0.4 points, inside the noise** (SE 0.45). Not a lever.
- **Averaging encoders** (`a1_ens_val.py`, 10,000 common held-out games, identity only): one encoder 0.380–0.391,
  two 0.406–0.411, three 0.418. With the NB opening score added: 0.415 → 0.428–0.429 (two) → 0.4325 (three).
  So +1.3 points of top-1 for a second encoder once NB is in. Worth about +0.003 of score.
- Kaggle `aicup2026-go-r24-run3` (pushed 12:22): `sid_xdev_s7crop`, `sid_xho_s7crop` as second members. Running.

## 6. Direction B rebuilt (`b1`–`b3`, `src/idb2.py`)

**Benchmark `b1_bbench.py` (identity only, unbiased).** Questions = calib draws 0–3; positives = the same calib
player's other own games (5,257 of the question colour, 7,469 of the other colour); distractors = 30,000 random
anonymous opponent sides of gallery games. Recall of the positives at a per-question false-match rate:

| matcher | 1e-3 | 1e-4 | 1e-5 (coarse) |
|---|---|---|---|
| NB opening profile (what rank-020 used for B) | 0.221 | 0.080 | |
| encoder prototype, centred cosine (run1) | **0.380** | **0.144** | 0.064 |
| prototype + 0.25 × NB (γ from one half of the players, other half) | 0.426 | 0.175 | 0.076–0.082 |
| two encoders averaged / three | 0.392 / 0.398 | 0.150 / 0.154 | 0.068 / 0.071 |
| other-colour positives, prototype | 0.028 | 0.003 | |

- The prototype is the better matcher; NB adds 2 points; more encoders add less than 1 point; the other colour
  cannot be matched (a question holds one colour only).
- Back-ends on the same embeddings (`b2_plda.py`, scratch `b2b.py`): PLDA (three ways of estimating the
  covariances, 32–256 dimensions), within-class whitening, per-side normalisation: **all worse** than the plain
  centred cosine (0.10–0.13 at 1e-4 against 0.156 on the same half). Dropped.
- Prototype size (scratch `b4.py`): recall at 1e-4 is 0.040 / 0.069 / 0.112 / 0.133 / 0.154 / 0.161 / 0.164 for
  1 / 2 / 5 / 10 / 20 / 40 / all (95) enrolment games. It saturates at about 20 games: the noise is in the
  single side that is being matched, not in the prototype. So growing a prototype with matched sides cannot help.
- A player that IS a trained class is found only a little better when the class is small (scratch `b5.py`,
  classes with 5–20 training games: 0.14 at 1e-4, 0.09 at 1e-5). The oracle of section 4 needs a full file.
  **So B's reachable gain is a fraction of the oracle's +0.07.**
- The benchmark recall transfers to the real pool (scratch `b6.py`): of the pool sides the all-players encoder
  gives to a calib player (18.5 per player and draw in the question colour), 69% / 21% / 14% pass the 1e-3 /
  1e-4 / 1e-5 thresholds of that player's question. Two to three sides per question are the best of the whole
  pool for their question.
- **Why rank-020's B still found only 0.5 sides per question:** it applies ONE slope and threshold to the raw
  scores of all questions, and each prototype has its own score level and spread over the pool.
- **`src/idb2.py` ("B2"):** every question z-normalises its scores over all pool sides of its colour, keeps its 64
  best sides, weight w = e / (labelled mass + 1 + e) with e = exp(α z + β); evidence and owner-merging as rank-020.
  Two fitted numbers (α, β), on calib cross-entropy.

| calib, draws 0–7, in-sample for the 2 numbers of each B | expscore | balanced | CE | B alone |
|---|---|---|---|---|
| stack (fitted on dev) | 0.6749 | 0.6722 | 1.0853 | |
| stack × A | 0.7480 | 0.7530 | 0.8889 | |
| stack × A × B (rank-020: NB profiles) | 0.7520 | 0.7570 | 0.8827 | 0.406 |
| stack × A × B (encoder prototypes, raw scores, rank-020 formula; `e1`) | 0.7580 | 0.7610 | 0.8696 | 0.443 |
| **stack × A × B2 (prototypes, per-question z)** | **0.7599** | **0.7680** | **0.8526** | **0.575** |

  Paired B2 − rank-020 B: +0.0079 ± 0.0034. By question size (stack × A → × B2): 0.668 → 0.682 (n = 5), 0.757 →
  0.774, 0.762 → 0.778, 0.804 → 0.805 (n = 20). **20-game questions do not move: about 0.80–0.81 looks like the
  ceiling of this kind of evidence** (the stack and both identity directions read the player's level at the time
  of the games; the label is something slightly different). What is left is in the small questions.

## 7. Other checks that found nothing (12:30–12:50)

| check | result |
|---|---|
| community / era structure in who plays whom (scratch `g1.py`; 124,648 confident owner–opponent edges, all-players gallery). Hold out one neighbour of a player, rank everybody by shared neighbours | percentile of the held-out neighbour among players of his level: 0.88 by popularity alone, 0.91 by two-step paths, **0.52 once divided by popularity**. Pairing is random given level and activity. No graph prior to add. |
| "who made the last move" as a proxy for the result, by level difference to a recognised opponent (scratch `g2.py`) | owner made the last move 0.44 / 0.49 / 0.54 at difference −1 / 0 / +1 (even games). 0.2 nats per recognised opponent. Too little to build. |

## 8. Dev reads of this trial (every one)

| # | time | what (fixed before the read) | result |
|---|---|---|---|
| 0 | 10:20 | combiner variants fitted on calib (section 1) | no gain, dropped |
| 1 | 13:05 | **S014's pipeline with the leave-dev-out gallery** (`src/idpipe.py xdev`; encoder `xdev_s2026`, nothing fitted) | **stack × A × B 0.7537 ± 0.0099** expscore (balanced 0.7604; stack × A 0.7539; A alone 0.7262). Validation gallery (rank-020): 0.7488. Paired: +0.0049 ± 0.0049. By size 0.699 / 0.745 / 0.782 / 0.801. |

| 2 | 13:52 | read 1 with rank-020's B replaced by B2 (plain per-question z; α, β from calib) | **0.7600 ± 0.0101** (balanced 0.7655). Paired to read 1: +0.0063 ± 0.0029. B alone 0.607. |
| 3 | 14:20 | read 1 with B2 **and the tail anchor** (section 9; chosen on calib CE before the read; α, β, c from calib) | **0.7643 ± 0.0099** (balanced 0.7700; CE 0.9091). Paired to read 1: **+0.0105 ± 0.0034**. By size 0.716 / 0.759 / 0.789 / 0.807. B alone 0.586. |

| 4 | 15:26 | **F1** = two encoders for direction A (refitted β, identity calibration, (a, c0): section 12) + B2 with the tail anchor on two-encoder prototypes; chosen on calib CE before the read; nothing fitted on dev | **0.7705 ± 0.0097** (balanced 0.7725; CE 0.8945; stack × A 0.7558; A alone 0.7326; B alone 0.586). Paired to read 1: **+0.0168 ± 0.0041**. By size 0.719 / 0.764 / 0.792 / 0.812. |

- Read 1 is the local number of the setup that scored 0.7403 on public. The larger gallery is worth +0.005 on dev,
  not the +0.036 it showed on public (46 changed public answers): most of that public step was luck.

## 9. The tail anchor (13:55–14:15, calib only)

- Calib variants of the B2 weight (scratch `e2.py`, `e3.py`; logs `e2_calib_b2_variants.txt`, `e3_calib_b2_anchor.txt`).
  All in-sample for their 2–3 numbers; "cross" = fitted on one half of the calib players, CE on the other.

| weight | CE | cross CE | expscore |
|---|---|---|---|
| e = exp(α z + β), 64 best sides | 0.8526 | | 0.7594 |
| the same, 32 / 16 / 8 best sides | 0.8462 / 0.8505 / 0.8564 | | 0.7640 / 0.7630 / 0.7599 |
| β + κ × log(question size) | 0.8525 | | 0.7586 |
| labelled mass × 3 / × 0.3 / × 0 | 0.8480 / 0.8577 / 0.8738 | | 0.7609 / 0.7575 / 0.7554 |
| (z − z₆₄) / spread of the tail | 0.8794 | | 0.7538 |
| **e = exp(α (z − c z₆₄) + β)**, 64 best (α 5.36, β −11.60, c 0.767) | **0.8367** | 0.8370 | **0.7694** |
| the same with other anchors (z₃₂, mean z₃₃₋₆₄, mean z₁₇₋₃₂) and 16 / 32 / 64 kept | 0.8367–0.8439 | 0.8367–0.8436 | 0.7663–0.7701 |

- What it says: a side counts by how far it stands above the question's own null tail (its 64th best side), with a
  steep slope. The mean and spread of a question's scores do not describe that tail well enough.
- The anchored weight carries over between configs: sides with weight > 0.5 per question are 0.54 (calib,
  validation gallery), 0.47 (dev, leave-out gallery), 0.53 (test, all-players gallery). With the plain z they were
  0.36 / 0.12. rank-020's B found a third fewer matches on test than on dev; this one does not.

## 10. Test candidate C1 (14:20; not uploaded, the user uploads)

- `candidates/candidate_20261114_allgal_b2a.csv` (800 rows, sample order, sha256 af2a1df218634658): S014's stack and
  direction A unchanged (all-players gallery, encoder `final1`), direction B = B2 with the tail anchor
  (`data/oppid/all/LLb2_test.npz`), expected-score decoding without balance.
- The writer `c1_candidate.py` reproduces the S014 upload byte for byte from the rank-024 products
  (`candidate_20261114_allgal_legacy_check.csv`, sha f1a3d0d2… = S014).
- C1 differs from S014 on 33 public and 34 private questions (61 by one level, 6 by more). Answers per level
  85 / 90 / 96 / 96 / 73 / 67 / 75 / 78 / 68 / 72.
- Local numbers for exactly this setup, with the dev players left out of the gallery instead of the test players:
  **dev 0.7643 ± 0.0099** (read 3). Public expectation: S014 scored 0.7403 with dev 0.7537, so about 0.75 ± 0.02;
  33 changed answers can move the public score by ±0.02 on their own.

## 11. Independent audit of dev read 3 and of C1 (fresh agent, own scripts, 14:30–15:10)

Given the criteria and file list only. **Verdict: no dev-label leak found; every number reproduces.**

| criterion | result |
|---|---|
| V1 encoder `xdev_s2026` | PASS: 7,349 classes (6,452 gallery / 497 holdout / 400 calib), 0 dev; 826,221 training and 34,413 held-out games, 0 dev-owned |
| V2 candidate files | PASS: 14,085 query rows = the dev question games; 0 dev candidates; pool B = exactly the 894,359 non-dev games; no side has its owner as a candidate |
| V3 NB files | PASS: 0 dev columns / candidates; NB recomputed for 71 sides from non-dev profiles, corr 1.000000 |
| V4 `b2_top_dev` | PASS: 194,560 kept sides, 0 dev-owned, 0 games of the question's player, colours right; z recomputed from embeddings for 48 questions: identical rows, max diff 8e-6; label-free |
| V5 evidence with levels scrambled | dev levels scrambled: LLa and LLb2 unchanged (1e-14). **Holdout levels scrambled: they change** (see below) |
| V6 score | PASS: own scorer 0.7643 (balanced 0.7700), 0.7537 for S014's pipeline, stack 0.6774; labels permuted 0.168 |
| V7 fit | PASS: (α, β, c) refitted from calib-only inputs, identical; written 13 s before `LLb2_dev.npz` |
| V8 centre sample, calib pool | PASS: gallery games only |
| V9 duplicates, stack | PASS on what was checked: 0 of 105,641 dev games duplicate a pool game under the 8 symmetries (full length or first 60 plies); the stack on dev is out of fold (devcv 0.6747 vs calib→dev 0.6746) |
| V10 candidate C1 | PASS: 800 rows, sample order, sha af2a1df2; recomputed answers 800/800 identical |

Its findings, all accepted:
1. **Holdout players' labels are evidence inside the dev number** (and dev players' labels will be inside any
   holdout number): that is what "every labelled player except the scored ones is in the gallery" means, and it is
   what happens on test. With holdout levels scrambled dev drops 0.7643 → 0.7526 (calib scrambled: 0.7619). So a
   dev read and a holdout read of this setup are not two independent confirmations.
2. `idb2.py` and `idpipe.py` were edited after the products were written (the pipeline was being extended during
   the audit) and are untracked in git; the verdicts rest on recomputation, not on the code on disk.
3. The margin over 0.75 is 1.4 SE (0.7643 ± 0.0102); per-draw scores run 0.734–0.787.
4. Read 3 is the third dev read of a sequence, and the tail anchor was designed after read 2 (on calib CE,
   cross-fitted). Selection bias is small, not zero.
5. Dev labels reach (α, β, c) indirectly through `stack_dev2calib.npz` (the stack fitted on dev, applied to calib).
6. `b2_xdev_evid_dev.txt` is the log of the first parameters; the rewrite with the anchor has no log (label-free
   numbers: 1.04 weighted sides per question, 0.47 above 0.5).
Not audited: that `best.pth` was trained on `train_gids.npy` only (Kaggle run), rank-020's parameters, the legacy B.

## 12. Two encoders, refits, and what else was tried on calib (14:30–15:30)

- `src/idpipe.py` now takes several encoders per config (`IDPIPE_RUNS`, scores averaged), a file tag (`IDPIPE_TAG`)
  and a fitted-parameter set (`IDPIPE_FIT`), and has the three fit stages of rank-020 for the validation-gallery
  config: `fit_beta` and `fit_idc` (identity only, the encoders' held-out games) and `fit_a` (calib CE). Written by a
  forked worker with a regression: with run1 alone the stages reproduce rank-020's β to 6e-14, the identity model
  to 2e-9, (a, c0) = (1.0, 2.0) and `LL_calib` to 9e-7; with no environment variable set `val check` / `all check`
  still pass.
- Fit `e2` (run1 + `sid_val_s7_crop`; `fit_e2.json`): β 0.04316; identity on the held-out half of the players:
  top-1 0.419 → 0.431, share with top p > 0.5 0.305 → 0.319; (a, c0) = (1.0, 2.0) again;
  calib CE of stack × A 0.8889 → 0.8805.
- B2 variants, calib CE of stack × A(run1) × B2 (each with its own α, β, c):

| prototypes | CE |
|---|---|
| run1 | 0.8367 |
| run1 + 0.25 × NB opening profile (γ from the b1 benchmark) | 0.8294 |
| run1 and `sid_val_s7_crop` averaged | **0.8271** |
| two encoders + 0.25 × NB | 0.8298 |

  Rule (set before the numbers): the lowest calib CE goes on. Two encoders without NB.
- **F1** = A from fit `e2`, B2 on two-encoder prototypes, refitted with that A (`b2a_F1_params.json`: α 6.19,
  β −12.71, c 0.773). Calib (in-sample for the 3 + 2 numbers): **0.7735** expscore, balanced 0.7787, CE 0.8204;
  rank-020's pipeline on the same draws 0.7520 (paired +0.0215 ± 0.0043). Dev: read 4.
- Tried and dropped (identity or calib only):
  - more terms in the B2 weight (labelled-mass scale, rank of the side, question size; `e4_calib_b2_terms.txt`):
    CE 0.8367 → 0.8353–0.8361, and worse when cross-fitted.
  - a per-class tail anchor in direction A's identity model (`a2_classnorm.py`): log p of the truth −2.0287 →
    −2.019, top-1 and the confident share unchanged. The class tail is the class size again (r = 0.93).
  - a linear map from black-game to white-game prototypes (`b7_crosscolour.py`): no better than the unmapped
    prototype. But it showed that other-colour sides are matchable when they are normalised among themselves:
    recall 0.122 / 0.034 at 1e-3 / 1e-4 (same colour 0.38 / 0.14). A separate other-colour list is being fitted.

- The separate other-colour list (`IDB2_OTHER=1`, fitted on calib on top of F1): the fit puts its weight at zero
  (CE 0.8204 unchanged). Dropped.
- Self-training probe (Kaggle `r24-run2` v3; `sid_val_s7crop_st` = seed 7 + crop + 85,993 opponent sides that the
  first-round recogniser gave to a class with p > 0.6, i.e. +12.8% games): held-out top-1 0.390 → 0.397,
  NLL 3.554 → 3.491. +0.7 points for one more encoder per config (3.6 GPU-h for the three other configs).
  **Not taken further**: the gain is the size of the noise and it would add a second training round to every config.
- "Players who win more are labelled higher than they play" (scratch `w1.py`; proxy = share of games in which the
  player made the last move; test 0.534, dev 0.502, calib 0.488): slope of (label − expected level) on the share
  +0.15 ± 0.11 (calib) and +0.08 ± 0.13 (dev) levels per unit share. Not distinguishable from zero, and worth
  0.004 levels on test if real. Dropped.
- FPP (section 3): parked. Its final few-shot and identification measurements were not run: the PC throttles the
  CPU to about 10% while its GPU works, which stalls every other step, and sections 5–6 showed where the gain is.

## 13. Holdout: pre-registration of the second (and last) read (written 15:52, before any holdout product of
this trial is scored; `data/oppid/xho/` holds label-free files only)

- Holdout was scored once in rank-020 (S013 pipeline: 0.7698 expscore). It is read once more here, for F1 only.
- **Pipeline (frozen = F1 of section 12):** stack `final_l1_ord_tau_full_20261110.npz` (its holdout predictions
  `data/oppid/stack_holdout_l1.npz`, written label-free by the rank-020 run); direction A with fit `e2`; B2 with
  `b2a_F1_params.json`; gallery = every labelled player except the holdout players (encoders `xho_s2026`,
  `sid_xho_s7crop`); expected-score decoding without balance. Nothing is fitted or chosen on holdout.
- Commands: `HOLDOUT_FINAL=1 idpipe.py xho evid`, `HOLDOUT_FINAL=1 idb2.py xho evid holdout`,
  `HOLDOUT_FINAL=1 s1_score.py xho/LL_holdout_e2.npz+xho/LLb2_e2_holdout.npz set=holdout stack=stack_holdout_l1.npz`.
- Reported whatever it says: stack alone, stack × A, stack × A × B2 on draws 0–7, both decoders, by question size.
- Reading: the goal's local half holds if stack × A × B2 ≥ 0.75. dev − holdout > 0.03 is flagged as overfitting
  to dev. No change to the pipeline after the read on the strength of its result.
- What it is not: an independent confirmation of the dev read. The dev players' labels are in this gallery and the
  holdout players' labels were in the dev gallery (audit, section 11, finding 1).
- The test candidate of F1 is written and its SHA recorded before the read.

## 14. Test candidate C2 and THE holdout read (15:59–16:01)

- **C2 = `candidates/candidate_20261114_F1_e2_b2a.csv`** (800 rows, sample order, sha256 23e3412080f0931d), written
  15:59:28, before the holdout read (16:00:05–16:00:26). All-players gallery, encoders `final1` + `sid_all_s7crop` (held-out top-1 0.397),
  fit `e2`, B2 with `b2a_F1_params.json`, the frozen L1 stack, expected-score decoding without balance.
  Differs from S014 on 35 public / 51 private questions (78 by one level, 8 by more) and from C1 on 15 / 26.
  Answers per level 81 / 91 / 98 / 99 / 68 / 68 / 74 / 80 / 68 / 73.
- Label-free comparison of the three settings (same parameters):

| | calib (validation gallery) | dev (leave-dev-out) | holdout (leave-holdout-out) | test (all players) |
|---|---|---|---|---|
| A: opponent sides with top p > 0.5 (evidence softmax) | | 0.148 | 0.147 | 0.139 |
| B2: sides per question with weight > 0.5 / expected weight | 0.68 / 1.20 | 0.60 / 1.12 | 0.89 / 1.48 | 0.69 / 1.20 |

  Test sits between dev and holdout for B2 and 6% below them for A.

**The holdout read** (once; pre-registration in section 13; logs `holdout_F1_evid_A.txt`, `holdout_F1_evid_B.txt`,
`holdout_F1_result.txt`; nothing fitted, nothing changed afterwards):

| 492 holdout players, 460 questions per draw, draws 0–7 | expscore | balanced | CE | n = 5 / 10 / 15 / 20 |
|---|---|---|---|---|
| frozen stack | 0.6930 ± 0.0115 | 0.6940 | 1.0712 | 0.628 / 0.691 / 0.717 / 0.736 |
| stack × A | 0.7752 ± 0.0105 | 0.7710 | 0.8462 | 0.708 / 0.770 / 0.806 / 0.813 |
| **stack × A × B2 (F1)** | **0.7976 ± 0.0101** | **0.7948** | 0.8299 | 0.740 / 0.797 / 0.821 / 0.829 |
| A alone / B2 alone | 0.7350 / 0.6229 | | | |

- Against the pre-registration: 0.7976 ≥ 0.75; dev − holdout = 0.7705 − 0.7976 = −0.027, so no overfitting flag
  (holdout was also the higher one in rank-020: 0.7698 against 0.7488).
- rank-020's pipeline on the same holdout draws scored 0.7698 (its own gallery). F1 is +0.028 above it.
- Holdout is spent for this trial as well. It must not be used to choose anything.

## 15. Where things stand (16:10)

| setup | dev | holdout | public |
|---|---|---|---|
| S013: rank-020 pipeline, validation gallery | 0.7488 | 0.7698 | 0.7041 |
| S014: the same with every labelled player in the gallery | 0.7537 (leave-dev-out mirror, read 1) | not read | 0.7403 |
| C1: S014 + B2 | 0.7643 (read 3) | not read | not uploaded |
| **C2 = F1: two encoders + B2** | **0.7705 ± 0.0097** (read 4) | **0.7976 ± 0.0101** | not uploaded |

- The local half of the goal holds for C2 on both sets. The public half needs the user's upload.
- What to expect on public: S014 lost 0.013 from its dev mirror, S013 lost 0.045. With either offset C2 lands
  between 0.725 and 0.757; 35 changed public answers add ±0.02 of their own. **≥ 0.75 on public is roughly an
  even bet for C2, not a safe margin.**
- Kaggle GPU used today: about 10.7 h (two failed 7-minute starts, five 1.5–1.8 h sessions); `r24-run3` v2
  (pushed 16:02) adds about 3.6 h: a capacity probe on the validation gallery (`sid_val_w192` = 192 channels,
  `sid_val_d20` = 20 blocks; seed 7, crop, same held-out games).

- A third encoder per config, calib only (16:10–16:23; fit `e3` = run1 + `sid_val_s7_crop` + `sid_val_s7`): identity
  top-1 on the held-out half 0.431 → 0.437; calib CE of stack × A 0.8805 → 0.8737; of stack × A × B2 0.8204 →
  0.8147. One third of the step from one to two encoders. Not trained for the other configs (3.4 GPU-h for about
  +0.002); the slot is kept for the capacity probe's result.

## 16. Independent audit of F1: dev read 4, the holdout read and C2 (fresh agent, own scripts, 16:05–16:30)

**Verdict: no label leak found; every claimed number reproduces.** Scripts in the session scratchpad `ver2/`.

| criterion | result |
|---|---|
| W1 six encoders | PASS: leave-dev-out pair 7,349 classes, 0 dev, 0 dev-owned games; leave-holdout-out pair 7,361 classes, 0 holdout; validation pair 6,452 gallery classes; each pair has identical classes and game lists; Kaggle logs show no self-training |
| W2 `_e2` candidate files | PASS: query rows = the question games; 0 candidates from the scored part; pools exactly 894,359 / 909,840 / 726,607 games; encoder scores and the identity model's top 12 recomputed (8e-6, 5e-7) |
| W3 B2 kept sides | PASS: 194,560 (dev) and 235,520 (holdout) kept sides, none owned by the scored part, colours right; z recomputed for 40 questions per file: identical rows, 4e-6 |
| W4 evidence with scrambled levels | PASS: scored part's levels scrambled → LLa and LLb2 unchanged to 1e-13 on dev, holdout and calib |
| W5 fits | PASS: β, (a, c0) and (α, β, c) refitted, identical; all written before the dev and holdout evidence. The identity model's weights were checked by reading only |
| W6 scores | PASS: dev 0.7705 (labels permuted 0.177), calib 0.7735, holdout 0.7976 (that one number only) |
| W7 holdout read once | PASS on what disk shows: one file with a holdout score, written 58 s after the candidate |
| W8 C2 | PASS: 800 rows, sample order, sha 23e34120; 800 / 800 answers recomputed |
| W9 duplicates | PASS: no exact or symmetric duplicate between question games and their pool, or between test and train |

Its findings, all accepted:
1. Dev margin: its player-bootstrap SE is 0.0102 (0.0097 here), so 0.7705 is 2.0 SE above 0.75; draws run
   0.744–0.789; dev has been read four times in this trial.
2. Dev and holdout are not independent confirmations (each is in the other's gallery; the holdout stack is fitted on
   dev + calib).
3. **Work went on after the holdout read** (the three-encoder calib check, section 12). Anything chosen from here
   on is chosen knowing 0.7976, and holdout cannot vouch for it.
4. The clock times in sections 13–15 were written from memory and were wrong when it read them (candidate 15:59:28,
   read 16:00:26 on disk). Corrected from the file times at 16:10. The order (candidate before read) held.
5. `xho/nbq_q_holdout.npz` (rank-020-style file, 10:21) carries the holdout draws' `label` array; F1 never reads it.
   "Label-free files only" in section 13 was not literally true.
6. `src/idb2.py` was edited between the dev and the holdout products (the other-colour option); both pipeline files
   are untracked in git. The verdict rests on its recomputation.
7. Calib numbers are in-sample for the fitted numbers.
Cannot be proven from disk: that no unlogged holdout scoring ran, that the pre-registration predates the read.

## 17. S015 on the leaderboard (2026-11-14 17:42:33): public 0.7335, 29/136 — the dev gain did not carry over

- **S015 = C2** (`submissions/2026-11-14_1742_rank_loo-e2-b2a.csv`): **public 0.7335**. S014 was 0.7403.
- Against S014: −0.007 on 35 differing public questions; dev (read 4 vs read 1) predicted +0.017. With about
  0.55 points of spread per changed answer that is 2.8 SE of the paired difference below the prediction and 0.8 SE
  below zero. **Both halves of the goal are not met by one setup: dev 0.7705 / holdout 0.7976, public 0.7335.**
- Which part failed (label-free, scratch `t1.py`–`t5.py`, run after the result):

| set | corr(level implied by B2, level implied by stack × A), questions with strong B2 evidence | sd of the difference | differ by > 2.5 levels |
|---|---|---|---|
| calib (validation gallery) | 0.932 | 0.90 | 1.4% |
| dev (leave-dev-out) | 0.947 | 0.87 | 1.3% |
| holdout (leave-holdout-out) | 0.938 | | |
| **test (all players)** | **0.745** (public 0.83, private 0.68) | **1.70** | **13.0%** |

  - Direction A agrees with the stack on test as on dev (correlation 0.952 against 0.962). **Direction B2 does
    not**: on test its matched games point somewhere else for a large share of the questions.
  - The scores themselves look the same on test (same number of sides above every weight threshold, same tail
    statistics), so nothing in the matcher's own numbers warns of it. The matched sides on test are more often
    sides that a labelled player also explains (labelled mass of the best side: median 0.65, against 0.31–0.39).
  - Test players are not labelled players under another id (own sides against the class rows: games of one
    question sharing a top class 0.188, the never-seen null 0.172, seen players 0.47–0.53).
  - Reading: a dev / holdout / calib player is a TRAINING player, so his other games sit in other training players'
    files, and B2 finds them. **A test player's other games mostly are not in the training files**; what B2 finds
    for him are look-alikes. rank-020 had seen the first sign (its B found a third fewer matches on test) and I
    read the equal B2 match counts of section 14 as "it carries over". That was wrong: the counts are equal, the
    matches are not.
  - **So the leave-out gallery mirrors test for direction A, and not for direction B.** Every local number that
    includes B2 (dev reads 2–4, the holdout read) overstates what test gets. The numbers without B2 are the ones
    that describe the test setup: stack × A with two encoders: dev 0.7558, holdout 0.7752.
- Two label-free ways of letting the test set tell how much to trust B2 were tried and do not work: the marginal
  likelihood of the matched owners' levels given stack × A rises monotonically with the B2 weight on every set
  (dev too, where the true cross-entropy has its minimum at the fitted weight), and a per-question "real or noise"
  mixture gives π = 1.00 on dev and 0.96 on test, because look-alikes sit at similar levels and so mostly agree.
- C2's changes on public are B2's: C3 below differs from S014 on 9 public answers, C2 from C3 on 38.

**Candidate C3 = `candidates/candidate_20261114_e2_legacyB.csv`** (sha256 1c08a173993b304a): S014's method with the
two-encoder direction A, rank-020's weak B, no B2. Dev (read 5, 17:48): 0.7578 ± 0.0098 (paired to read 1:
+0.0041 ± 0.0028). Differs from S014 on 9 public / 16 private questions, all by one level. Public expectation:
S014's 0.7403 ± 0.005.

| # | time | what | result |
|---|---|---|---|
| dev read 5 | 17:48 | stack × A (two encoders) × rank-020 B, leave-dev-out gallery | 0.7578 ± 0.0098 (balanced 0.7626); stack × A 0.7558 |

## 18. S016 on the leaderboard (2026-11-14 18:02:58): C3, public 0.7419, 24/136

- **S016 = C3** (`submissions/2026-11-14_1802_rank_loo-e2.csv`, sha 1c08a173): **public 0.7419**, the best so far.
- Against S014: +0.0016 on 9 differing public questions (dev: +0.004). Against S015 (the same plus B2): +0.0084 on 38
  differing public questions. So B2 took about 3.4 points away on public where dev promised +5: section 17's
  reading holds on the one comparison the leaderboard offers.
- The user (18:00): the private score is the one that matters. Consequence: candidates are chosen by the local
  score of the parts that transfer to test (stack and direction A), not by the public number.
- Kaggle `r24-run2` v4 (pushed 18:04): third encoder members `sid_xdev_s11crop` and `sid_all_s11crop` (seed 11,
  crop), to go with `sid_val_s7` in the validation gallery (section 12: fit `e3`).

- rank-020's weak B on test (label-free, scratch `t6.py`): it is noisy everywhere (strong-B questions: correlation
  with stack × A 0.80 on dev, 0.73 on test; more than 2.5 levels apart 13% on dev, 25% on test) and moves 3.1% of
  the dev answers and 2.2% of the test answers (18 questions). Worth +0.002 on dev. The next candidate leaves
  direction B out altogether: its local mirror does not hold on test.
- Pairing table ρ refitted from the two-encoder recogniser's soft identifications (scratch `r1.py`, calib only):
  calib CE of stack × A 0.8805 → 0.8855 (all sides), 0.896–0.908 (confident sides only). rank-020's ρ stays.

## 19. Bigger encoders and exemplar scores: direction A only (2026-11-14 19:20–20:35)

Everything here is fitted and compared on the validation gallery (calib outside it). No dev read, no holdout read.

- **Capacity probe** (Kaggle `r24-run3` v2, finished 19:08; same held-out games, seed 7, crop 0.5):

  | encoder | held-out top-1 | held-out NLL | T4 time |
  |---|---|---|---|
  | `sid_val_s7_crop` 10 blocks × 128 | 0.390 | 3.554 | 1.6 h |
  | `sid_val_w192` 10 × 192 | 0.399 | 3.509 | 2.9 h |
  | `sid_val_d20` 20 × 128 | 0.401 | 3.468 | 2.3 h |

- **Calib, stack × A (no direction B), every composition fitted the same way** (fit files `fit_<tag>.json`, logs
  `<tag>_val_*.txt`, comparison `e2d_calib_compare.txt`, `singles_calib_compare.txt`):

  | tag | members | identity top-1 (held-out half) | calib CE | calib score |
  |---|---|---|---|---|
  | r1 | run1 | 0.4193 | 0.8889 | – |
  | r_s7c | s7_crop | 0.4167 | 0.8836 | 0.7468 |
  | e2 (= S016's direction A) | run1 + s7_crop | 0.4310 | 0.8805 | 0.7513 |
  | e3 | run1 + s7_crop + s7 | 0.4367 | 0.8737 | 0.7543 |
  | r_d20 | d20 | 0.4275 | 0.8704 | 0.7545 |
  | r_w192 | w192 | 0.4266 | 0.8649 | 0.7556 |
  | e4 | run1 + s7_crop + d20 + w192 | 0.4473 | 0.8658 | 0.7568 |
  | e5 | the five | 0.4470 | 0.8644 | 0.7572 |
  | e3x | s7_crop + d20 + w192 | 0.4428 | 0.8651 | 0.7579 |
  | **e2d** | **d20 + w192** | 0.4398 | **0.8593** | **0.7589** |

  One bigger encoder beats the two small ones together, and the small ones dilute the big ones in an equal-weight
  mean. **Composition chosen on calib: e2d** (the two big encoders alone). The third 10 × 128 member (seed 11) is
  dropped.
- **Exemplar scores** (`k1_exemplar.py`, logs `k1_e2d_val.txt`, `k1_e2d_calib.txt`): a candidate is scored not only
  against his classifier row but against his individual training games (max cosine, and log mean exp(16 (cos − 1))),
  as extra features of the identity-calibration model. Identity only, fitted on one half of the players of the
  encoders' held-out games, reported on the other half: top-1 0.4398 → 0.4515, mean log p(truth) −1.999 → −1.947.
  Calib: CE 0.8593 → **0.8515**, score 0.7589 → **0.7647** (paired +0.005 ± 0.003 on the with-B line). The gain of
  one more encoder, without GPU. Same-colour exemplars only (`k2_exemplar_colour.py`): nothing more.
  Built into `src/idpipe.py` as stage `ex` and `IDPIPE_EX=1` for `fit_idc` (fit `e2dx`; the patched pipeline without
  exemplars reproduces `idc_lab_calib_e2d.npz` exactly; with them it reproduces k1's numbers).
- Tried and dropped, calib only:
  - `n1_nobody.py`: use the unrecognised share. A level probe on the style embedding reads the opponent's level from
    one side (top-1 0.25, within one level 0.59, also for never-seen players), and the pairing table turns that into
    evidence for the 0.7 of the mass that is "nobody". Stack × that evidence alone: CE 1.0853 → 1.0772 at best;
    added to direction A it is worse at every weight (0.8593 → 0.8717 at the smallest). The stack already has the
    opponent's strength (`permove_opp`).
  - More candidates per side (scratch `m1_topm.py`): top-3 … top-50 give CE 0.850–0.853. Stays 12.
  - Is the opponent side harder to recognise than an own side (scratch `p1_inshare.py`, label-free)? The top
    identity logit of calib / dev opponent sides is fitted as a mixture of "own side, true player in the gallery" and
    "own side, true player removed": share 0.74 / 0.71, misfit 0.03, against 0.66 expected. No domain gap to close.
- Kaggle: `r24-run2` v4 (the seed-11 members) sat in the queue for 100 minutes, held one of the two session slots
  and never started; the CLI has no cancel, the kernel was deleted (its earlier outputs are in `data/sid/`).
  Running: `r24-run` v3 (`sid_xdev_d20`, `sid_all_d20`, pushed 19:34), `r24-run3` v3 (`sid_xdev_w192`,
  `sid_all_w192`, pushed 19:50, queued behind it: the second session does not start while the first runs).
  Quota (API, `kaggle/r24/quota.py`): 10.2 h used before these two; the week started today 08:00 local.
- **Pre-registration of the next dev read (read 6) and candidate C4**: stack × A with fit `e2dx` (d20 + w192 +
  exemplar features), no direction B at all; gallery = everyone except dev for the read, everyone for the file.
  Calib says +0.013 over e2's stack × A; dev read 5's stack × A was 0.7558. C4 is written whatever read 6 says,
  unless read 6 is below 0.7558.

## 20. Personal pairing profiles: whom a recognised opponent actually plays (2026-11-14 20:35–20:55)

- Identity-model features that add nothing (validation gallery, identity only): game length (`k3_length.py`: top-1 0.442
  under 150 moves, 0.457 over 250; who plays shows early) and a second opening matcher over 20 / 30 own moves
  (`k4_nb_long.py`: +0.2 pt top-1).
- **Idea** (`l1_personal.py`, `l2_personal2.py`). Direction A uses a recognised opponent G through his LEVEL only:
  rho[c, t, level_G]. But the gallery files show whom G actually meets. N_G[c, m] = labelled players of level m that G
  is known to have played, counted from pool-B opponent sides recognised with top p >= 0.8 (in G's own file: the
  recognised player's level; in another gallery file where G is the recognised one: the owner's level). Then
  e[t] = p_none + sum_G p_G rho[c, t, level_G] (N_G[c', t] + kappa pi0[c', level_G, t]) / ((n_G[c'] + kappa) pi0[c', level_G, t]),
  pi0 = the average profile of G's level under the same counts; kappa -> infinity is the old formula.
  - Players of one level differ in whom they meet: mean level of the known opponents, personal minus level average:
    sd 0.37 levels where counting noise alone gives 0.18 (players with >= 20 known opponents).
  - First try was wrong and is kept in l1 as a warning: with rank-020's level table as the reference the "personal
    offset" was mostly a per-level bias of the table against these counts (CE 0.85 -> 1.20). Reference = level averages
    of the same counts fixes it.
  - **The direction-B trap** (section 17) is the thing to rule out: with ALL soft recognitions the counts could contain
    the target's own sides in G's file (recognised as look-alikes of similar level). So only confident recognitions
    count: on held-out own sides top p >= 0.8 is right 97.4% of the time, and a side of a player OUTSIDE the gallery
    passes 0.7% of the time (the audit of section 21 measures 1.4-1.75% on real dev sides). Soft counts, own file only: calib CE 0.8515 -> 0.8219; confident, own file only: 0.8327;
    confident, both directions: 0.8191. Threshold 0.5 instead of 0.8: 0.8165 (not taken: lower precision).
  - A one-number version (shift of the mean, empirical-Bayes shrinkage, exponential tilt) gains in CE (0.832) and not
    in score; the histogram is kept.
- Built into `src/idpipe.py`: `pp_tables`, `game_evidence_pp`, stage `fit_pp` (kappa by calib CE; grid 100/50/30/20/10),
  applied by `evid` when the fit file has "pp". Without "pp" the patched `evid` reproduces `LL_calib_e2dx.npz` exactly.
- **Calib, stack x A, no direction B:**

  | fit | what | CE | score |
  |---|---|---|---|
  | e2 | two small encoders (S016's direction A) | 0.8805 | 0.7513 |
  | e2p | e2 + personal profiles (kappa 30) | 0.8488 | 0.7617 |
  | e2d | d20 + w192 | 0.8593 | 0.7589 |
  | e2dx | e2d + exemplar scores | 0.8515 | 0.7647 |
  | e2dp | e2dx + personal profiles (kappa 30) | 0.8191 | 0.7733 |

- Label-free parity dev vs test for the profiles (scratch `t7_pp_transfer.py`, log `t7_pp_transfer_e2p.txt`): the
  profiles move 53% of the dev questions and 52% of the test questions by more than 0.5 nat; agreement of direction A
  with the stack (an independent view) changes the same way on both: correlation 0.966 -> 0.967 dev, 0.958 -> 0.957
  test; mean level gap 0.595 -> 0.583 dev, 0.684 -> 0.676 test. B2 had failed this kind of check (0.947 vs 0.745).
- **Dev read 6** (20:50, pre-registered in the log file's first line): stack x A with fit `e2p`, leave-dev-out gallery,
  no direction B: **0.7686 +- 0.0096**, CE 0.8883 (without profiles: 0.7558, CE 0.9161; paired +0.0128 +- 0.0038).
  Calib had said +0.010.
- **Candidate C4 = `candidates/candidate_20261114_e2p_A.csv`** (sha256 40b3995a06dbded2): frozen stack x direction A
  (two small encoders, all-players gallery) with personal profiles, no direction B. Differs from C3 (S016) on 32
  public / 25 private questions, all by one level; from the same without profiles on 27 / 26.
- Independent audit of the profiles started 20:50 (fresh agent; leak hygiene, the direction-B trap with the
  all-players oracle, reproduction, the test file).

| # | time | what | result |
|---|---|---|---|
| dev read 6 | 20:50 | stack x A (two small encoders) + personal profiles, no B, leave-dev-out gallery | 0.7686 +- 0.0096 (paired to the same without profiles: +0.0128 +- 0.0038) |

## 21. Independent audit of the personal profiles, dev read 6 and C4 (fresh agent, own code, 20:50–21:05)

**Verdict: no label leak, the numbers reproduce, the direction-B trap is closed.** Scripts and logs in the session
scratchpad `ver3/` (`audc.py` rebuilds the tables and the evidence without importing `idpipe`).

| check | result |
|---|---|
| Label hygiene | PASS. Own rebuild reproduces `LLa` to 1e-14 in val / xdev / all. Of the 98,794 counted sides in xdev none has a dev owner or a dev recognised player; scrambling the dev players' levels changes `LL_dev_e2p` by exactly 0. |
| Direction-B trap | PASS. 8.9% of the xdev pool-B sides are dev players' own sides; they pass the 0.8 filter 1.4–1.75% of the time (my 0.7% on held-out own sides was too low), i.e. 0.3–1.6% of the counts. Removing them per target (all-players oracle top-12 or the direction-B matcher): dev gain +0.0124 instead of +0.0128. Share of the gain that depends on the target's own sides: 3%, upper bound 14%. |
| Reproduction | PASS. Calib 0.7617 / CE 0.8488 (without 0.7513 / 0.8805); dev 0.7686 ± 0.0099 (without 0.7558), paired +0.0128 ± 0.0038, positive on each of the 8 draws. Profiles shuffled between players of one level: −0.0007 on dev, −0.0024 on calib: the gain is personal information, not the formula. |
| Fitting | PASS. kappa is the only fitted number (calib, flat between 20 and 50). The design was iterated on calib (reference, histogram vs offset, directions, threshold), so calib's +0.010 is mildly selected; the dev read is the clean one. |
| C4 | PASS. 800 rows, sample order, sha 40b3995a…; 800 / 800 answers recomputed. |
| Dev as a preview | PASS for the gain. My parity check t7 has NO power (shuffled profiles give the same correlations). Sharper label-free statistic, gain in agreement with the stack against the shuffled null: calib +0.0113, dev +0.0168, test +0.0167 (public +0.0137, private +0.0197); nulls around 0. |

Caveats the auditor ranks first: only 26 private answers change, so the private gain is about +0.010 with sd 0.0075
(roughly a 10% chance of a negative difference even if everything transfers); the dev LEVEL is not the preview (the
same direction A read 0.7578 on dev and 0.7419 on public); private recognises slightly fewer opponents (top p > 0.5:
0.129 against 0.150 public, 0.148 dev). Not checked by the auditor: the Kaggle training itself, that the dev stack
is out-of-fold, the draws.

## 22. S017 on the leaderboard (2026-11-14 21:16:06): C4, public 0.7609, 12/136; holdout read 2

- **S017 = C4** (`submissions/2026-11-14_2116_rank_loo-e2-profiles.csv`, sha 40b3995a): **public 0.7609**, +0.0190 over
  S016 on 32 differing public questions (dev had said +0.013, calib +0.010; 32 questions carry about +-0.012 of noise).
- **Holdout read 2** (21:17, pre-registered in the first line of `holdout_e2p_result.txt`; S017 was already uploaded,
  nothing is chosen from it): the setup of S017 exactly, leave-holdout-out gallery (`xho_s2026` + `sid_xho_s7crop`):
  **0.7772 +- 0.0108**, CE 0.8342. Without the profiles (read 1's stack x A): 0.7752, CE 0.8462; paired
  +0.0020 +- 0.0034. The profiles improve the cross-entropy on holdout as elsewhere, but the score gain there is
  small: dev +0.0128, calib +0.0104, holdout +0.0020. An honest size for the term is about +0.005 to +0.010.
- **The goal's numbers for one setup (S017's): dev 0.7686, holdout 0.7772, public 0.7609.**
  The local numbers come from siblings of the uploaded model with the scored players left out of the gallery.
- Holdout has now been read twice in this trial (F1 with B2, which did not transfer; S017's setup).

| # | time | what | result |
|---|---|---|---|
| holdout read 2 | 21:17 | S017's setup, leave-holdout-out gallery | 0.7772 +- 0.0108 (paired to the same without profiles: +0.0020 +- 0.0034) |

## 23. Final setup e2dp: bigger encoders + exemplars + profiles (pre-registration written 23:32, before any read)

- **Setup, frozen on calib** (`fit_e2dp.json`): frozen stack x direction A, members d20 + w192, exemplar scores in the
  identity model, personal profiles (thr 0.8, kappa 30), (a, c0) = (1.0, 2.0), NO direction B. Calib: 0.7733 / CE 0.8191
  against S017's setup 0.7617 / 0.8488.
- **Dev read 7 (planned):** `run_chain.sh e2dp sid_xdev_d20,sid_xdev_w192 sid_all_d20,sid_all_w192 7 20261115_e2dp_A`,
  one read, compared paired to dev read 6's setup. Expectation from calib: about +0.010. The candidate C5 is written
  whatever the read says; if dev is BELOW S017's setup by more than its paired error, I say so and recommend S017 stays.
- **Holdout read 3 (planned):** the same setup with `sid_xho_d20` + `sid_xho_w192`, one read, after C5 exists; nothing
  is chosen from it.
- Kaggle: the xdev / all d20 members took 3.02 h / 3.47 h (not the 2.3 h of the val member: bigger galleries, 14.8 min
  per epoch); held-out top-1 0.407 / 0.404. `r24-run3` (w192 members) queued since 19:50 behind them; `r24-run` v4
  (xho members) pushed 23:27.

- **w192 members** (xdev / all) landed 04:25 (3.20 h / 4.30 h; held-out top-1 0.400 / 0.401).
- **Dev read 7** (04:26–04:51, `dev_read_7_xdev_e2dp_A.txt`, `dev_read_7_xdev_e2dp_A_vs_e2p.txt`; one file, scored
  against two references): **0.7754 +- 0.0095**, CE 0.8745, n=5/10/15/20: 0.701 / 0.777 / 0.809 / 0.818.
  Paired to S017's setup (read 6, 0.7686): **+0.0068 +- 0.0033**, better on 4.3% of the questions, worse on 3.2%.
  Paired to stack x A with two small encoders and no profiles (0.7558): +0.0196 +- 0.0048.
  Calib had said +0.0116 over S017's setup; dev gives a bit more than half of it, about two standard errors.
- **C5** = `candidates/candidate_20261115_e2dp_A.csv` (sha256 8cd6393b931a6544), all-players gallery
  (`sid_all_d20` + `sid_all_w192`), 800 rows in sample order. Differs from C4 (S017) on 53 answers, all by one level:
  30 public, 23 private. On 30 public answers the leaderboard difference carries about +-0.007 of noise, the same
  size as the expected gain: the public number alone cannot confirm or refute the step.
- Label-free parity (evid logs): share of opponent sides with top p > 0.5: dev 0.157, test 0.146 (S017's setup:
  0.148 / 0.139); mean P(nobody) 0.709 / 0.720. Confident pool-B sides for the profiles: 102,834 (xdev), 127,260 (all).
- All guards passed (xdev 32 lines, all 26 lines, no failure).

| # | time | what | result |
|---|---|---|---|
| dev read 7 | 04:51 | final setup e2dp (d20 + w192, exemplars, profiles), no B, leave-dev-out gallery | 0.7754 +- 0.0095 (paired to S017's setup: +0.0068 +- 0.0033) |

## 24. Holdout read 3 for the final setup (2026-11-15 07:32)

- xho members landed 07:18 (`sid_xho_d20` 2.81 h, `sid_xho_w192` 3.84 h). Chain `enc ex ens idc evid` with
  `HOLDOUT_FINAL=1`, tag `_e2dp`, fit `e2dp`; all guards passed (32 lines).
- **Holdout read 3** (`holdout_e2dp_result.txt`, pre-registered in section 23; C5 existed already, nothing is chosen
  from it): **0.7855 +- 0.0101**, CE 0.8129, n=5/10/15/20: 0.721 / 0.793 / 0.803 / 0.822. Paired to S017's setup
  (read 2, 0.7772): **+0.0083 +- 0.0035**, better on 4.5% of the questions, worse on 3.0%.
- The step from S017's setup to the final one: calib +0.0116 (fitted there), dev +0.0068 +- 0.0033, holdout
  +0.0083 +- 0.0035. Dev and holdout agree; they are not independent of each other's galleries (section 11), but
  neither was used to choose anything in this step.
- **Final setup e2dp: dev 0.7754, holdout 0.7855; public pending (C5 not uploaded yet).**
- Label-free: share of opponent sides with top p > 0.5: holdout 0.161, dev 0.157, test 0.146.
- Holdout has now been read three times in this trial (F1 with B2; S017's setup; the final setup).

| # | time | what | result |
|---|---|---|---|
| holdout read 3 | 07:32 | final setup e2dp, leave-holdout-out gallery | 0.7855 +- 0.0101 (paired to S017's setup: +0.0083 +- 0.0035) |

## 25. S018 on the leaderboard (2026-11-15 07:47:25): C5, public 0.7640, 8/136

- **S018 = C5** (`submissions/2026-11-15_0747_rank_loo-e2dp.csv`, sha 8cd6393b): **public 0.7640**, +0.0032 over S017
  on 30 differing public questions. Dev had said +0.0068 +- 0.0033, holdout +0.0083 +- 0.0035; 30 answers carry about
  +-0.007 of noise, so the public step is consistent with both and confirms neither.
- **The goal's numbers for one setup (the final one, S018's): dev 0.7754, holdout 0.7855, public 0.7640.**
- Local minus public: 0.011 (dev) and 0.021 (holdout); for S017's setup 0.008 and 0.016. The local sets stay a
  little easier than public (more opponents recognised: top p > 0.5 on 0.157 / 0.161 of the sides against 0.146).
- Kaggle GPU used after this trial's training: 22.45 h (week resets 2026-11-21).

(continued below as results arrive)
