# rank-017: question-level stacker (hand features + all per-game sources)

- **Date:** 2026-11-09. **Owner:** stacker (team member, rank-011 protocol binding, Amendments A1/A2).
- **Track:** rank (競賽二). CPU only. Python: `ai-cup-go\.venv\Scripts\python.exe -X utf8` (numpy, scipy, torch CPU
  for autograd; no sklearn), run from `Task2_Project/`.
- **Code:** `src/handfeat.py` (per-game hand features, cached in `data/stack/hand_*.npz`), `src/stacker.py`
  (per-question features, fits, CV, test writer). Scoring only through `src/evalkit.py`.
- **Inputs fixed by others:** players_v2.csv SHA-256 `d700699b…eb867`; pools_v2.csv (A1) `ad83752b…d594d`;
  calib players `logs/trials/rank-015-permove/calib_players.csv` `53c1852d…411c`;
  **canonical calib pool** `data/humansl/calib_pool.csv` (leader's decision 10:3x; 400 players, 11,490 games,
  <=30 same-colour HD<=1 games each) SHA-256 `e4bf4c366b29af5795e9e50669ceea54af4442484b1145b120e1d69e3affb1f6`.
  Superset files (cnn_v2_calib, permove_calib) must contain every gid of it; a missing gid is reported to the owner.

## Pre-registration (written 2026-11-09 10:40, before any stacker fit or stacker score)

### Per-game hand features (`handfeat.py`; target colour's own moves only, rank-010 §6 code `preprocess._game_stats`)
`line1`, `line2` (share of own moves on the 1st / 2nd line), `dist` (mean Chebyshev distance of an own move to the
opponent's previous move), `far` (share of those >= 5 away), `n_moves`, `last` (target made the last move),
`hd1` (HD == 1; training HD from `data/train_hd.csv`, never the `hd` column of train_games.csv, which is -1; test HD
from `test_games.csv`). Computed for all games of the dev, holdout and calib players and all 10,000 test games.

### Per-question features (question q with games G_q, n = |G_q|)
- **Each logp source s** (cnn_v2: `logp`, 8-sym TTA; permove: `logp` = its pre-registered "both" output):
  `lp_s` = mean over G_q of per-game logp, centred across the 10 classes (10); `sd_s` = std (ddof 0) over G_q of the
  per-game expected level sum_c c * softmax(logp)_c (1; 0 when n = 1).
- **humanSL:** for each `mlp_<profile>` and `top1_<profile>` column (12), the n_scored-weighted mean over G_q.
- **hand:** per-question mean of the 7 per-game hand features (7).
- **n:** ln(n) (1).
- All features standardised with mean/SD fitted on the fitting rows only (inside each fold).

### Model variants (exactly three)
- **V1 (primary) "lr_tau":** multinomial LR, z_qc = (n_q/12.5)^alpha * (x_q W)_c + b_c. alpha is learned (not
  penalised): alpha = 1 is sum-of-evidence (n-scaled confidence), alpha = 0 is the plain mean form.
  Loss = mean question CE + (lambda/2) ||W||^2.
- **V2 "lr_plain":** V1 with alpha fixed at 0 (the brief's literal form).
- **V3 "ord_tau":** cumulative-logit (proportional odds): s_q = (n_q/12.5)^alpha * x_q w,
  P(y <= k) = sigmoid(theta_k - s_q), k = 0..8, theta ordered (theta_0 + cumsum exp). Same loss/penalty on w.
- Fitted by scipy L-BFGS-B on float64 with autograd gradients (torch CPU, 2 threads).

### L2 strength (never tuned on the outer score)
lambda in {1e-4, 1e-3, 1e-2, 1e-1}, chosen **inside each fitting set** by 3-fold player-grouped, level-stratified CV of
the fitting players (seed 1), inner fits on every 4th draw (r % 4 == 0), criterion = inner out-of-fold mean question
CE. Then refit on all fitting rows with the chosen lambda.

### Fitting sets
- **(a) dev-CV:** `evalkit.player_folds('dev', 5, seed=0)`. Fold f's model is fitted on the rows of all 200 dev draws
  (core pool, A1/A2: 38 per level) whose player is not in fold f, and predicts fold f's rows in all 200 draws and in
  the fixed-n curve draws (n = 5/10/15/20). The out-of-fold array [200, 380, 10] is scored once with
  `evaluate_questions`. `assert_no_leak(fit_pids, 'dev', allow_dev=True, eval_ids=fold_pids)` per fold.
- **(b) calib->dev:** calib draws = `evalkit.draws_for_players(400 calib players, canonical pool, R=200, seed=0)`
  (40 per level). Fit on all calib rows (lambda by inner CV over calib players), predict all 200 dev draws.
- **(c) final:** fit on the 200 dev draws + the 200 calib draws (lambda by inner CV over dev + calib players).
  Frozen to `data/stack/final_<config>.npz`; used for test and for the leader's single holdout run
  (`stacker.py holdout ... --final`, leader only; I never run it).

### Selection rule and ablations (only these)
- **Final config** = the variant (V1/V2/V3) with the highest dev-CV primary (balanced) on all sources of the final
  stage. All three are reported, plus calib->dev for each.
- **Ablations** (run with V1; the A1 "minus HD" one is also run with the selected variant if it is not V1):
  each source alone (its block + ln n; hand alone = hand block + ln n), all sources, all minus `hd1`,
  all minus hand (the 7 hand features, `hd1` included).
- **Diagnostic, not selection:** each source-alone stacker vs that source's direct evalkit score (cnn meanlogp,
  permove sumlogp). Clearly below means the feature form loses information.
- **Stages:** P (pilot, framework test): cnn_v2 pilot + permove pilot + hand, dev-CV only (neither pilot has a
  canonical calib file). F (final): cnn_v2 full + permove full + humanSL + hand, dev-CV and calib->dev, then (c).
  Pilot numbers are framework reads; they cannot change this design.

### Reported for each config
Primary balanced ± player-bootstrap SE, secondary expscore ± SE, argmax, per-level (balanced), and the games-per-
question curve (n = 5/10/15/20) for the final config. Every dev evaluation is appended to `dev_evals.tsv` and to the
table below.

### Test writer
800 test questions from `data/test_games.csv` (grouped by `question_id`, n = `num_games`, asserted = game count),
features from the `_test.npz` sources, predicted by the frozen (c) model, then `evalkit.decode_balanced(per_level=40)`
**separately** for `public` and `private` (S003). Written to `candidate_<config>.csv` in the order of
`Go_Dataset/task2_tests/sample_submission_rank.csv`; asserts 800 rows and the same question_id order. No upload, nothing
written to `logs/submissions/`.

### Known caveats (logged before results)
- permove's calibrator (12 params) is fitted on the calib players, so in (b) and (c) its logp is in-sample on calib.
  Dev-CV is unaffected.
- Hand features are shifted on test (rank-010 §9: `last` 0.528 vs 0.500 train; HD1 share 22.8% vs ~18%). The balanced
  decoder absorbs a global shift; the "minus hd1" ablation is reported as A1 asks.

## Amendment S1 (2026-11-09 ~11:15; approved by the leader; made after pilot-only results, before any full-model result)

- **Trigger:** the pre-registered source-alone diagnostic fired. Stacker V1 on permove-pilot alone 0.4636 balanced,
  per-question CE 1.6167, against permove-pilot direct (sumlogp) 0.4784 and CE 1.6104. The 3-source pilot stack has
  CE 1.6148, worse than permove alone. Reading: ~412 correlated players can't support a free 10×10 map per source;
  permove's own 12-parameter diagonal calibrator does better.
- **V2 lr_plain retired.** V1's learned alpha (0.25–0.43) already covers it. Its pilot result stays in the log,
  marked retired.
- **New V2 "pool_tau":** z_qc = (n_q/12.5)^alpha * (sum_s beta_s * lp_s,c + (x_q W)_c) + b_c.
  - lp_s = source s's raw centred mean logp (not standardised).
  - beta_s (init 1), alpha and b are unpenalised. W is L2-penalised over all standardised features.
  - Large lambda gives the log-linear pool of the calibrated sources; small lambda gives V1.
  - lambda grid for pool_tau: {1e-3, 1e-2, 1e-1, 1, 10}, by the same inner player-CV on CE. A boundary hit is
    printed and logged. beta and alpha are logged per fold.
- **Selftest addition:** with W = 0, beta = 1, alpha = 0, b = 0, pool_tau must equal evalkit's meanlogp aggregate
  exactly (offset-path check; no fit, no score).
- **Leader's addition, a reference rather than a candidate: the "no-fit pool".**
  - Definition: sum over the logp sources of each source's own calibrated question logp, log-softmax
    renormalised, with nothing fitted. Per source the owner's aggregation is used: cnn meanlogp, permove sumlogp.
  - It is always reported, and it is the bar any fitted stack must beat.
  - **Rule:** if the selected fitted config does not beat the no-fit pool by more than ~1 SE on calib->dev, the final
    pipeline uses the no-fit pool. SE here = the fitted config's player-bootstrap SE; a paired SE is reported as
    information.
- **Unchanged:** the selection rule among V1 / V2 (pool_tau) / V3, and the ablation list (run with V1, plus the
  selected variant for "minus hd1").
- **Known property of dev-CV with the balanced decoder:** each draw mixes the 5 fold models' calibrations. That costs
  the balanced score a little even when per-question CE improves (cnn-pilot alone: CE 1.781 stacker vs 2.12 direct,
  yet balanced 0.3974 vs 0.4026). The single-model calib->dev number carries more weight on close calls.
- `stacker.py` was edited while the pilot ablation loop ran: pool_tau code, lambda grid and logging. V1/V3 code paths
  are unchanged; each run is a fresh process; no Traceback in `pilot_runs.log` (checked at ALLDONE).

## Pilot-stage reading (stage P: cnn_v2 pilot + permove pilot + hand; dev-CV only; framework reads)

All numbers are in the table at the end. The main points:
- **V3 ord_tau is clearly best: 0.4955 ± 0.0096 balanced / 0.4962 expscore.** V1 lr_tau 0.4732, V2 pool_tau
  0.4767, no-fit pool (cnn+permove) 0.4798, permove direct 0.4784.
- **Paired against the no-fit pool** (`stacker.py paired`, evalkit `_boot_se` on per-question differences):
  - ord_tau: **+0.0157 ± 0.0074** balanced, +0.0233 ± 0.0074 expscore. Part of this is the hand block, which the
    pool doesn't have.
  - pool_tau: −0.0031 ± 0.0021 balanced, +0.0044 ± 0.0036 expscore.
- **pool_tau collapses onto the pool:** lambda = 10 (grid top, boundary) in 4/5 folds; beta_cnn 0.07–0.48,
  beta_permove 13–14 with alpha 0.44. Read: the penalised free remap W adds nothing over the calibrated pool.
- **Parsimony wins.** ord_tau has F + 10 parameters (one scalar score per question, monotone in level). V1 has
  10F + 11. ord_tau's lambda sits at the grid minimum 1e-4 in all folds (boundary, logged). With ~40 parameters the
  penalty is negligible there, so this is not a sign of under-regularisation.
- **Source-alone diagnostic after S1:** permove alone, pool_tau 0.4754 vs direct 0.4784 (gap −0.003, was −0.015 with
  V1). cnn alone V1 0.3974 vs direct 0.4026.
- **Hand features help:** V1 all-minus-hand 0.4578 vs all 0.4732 (+0.015). Minus hd1 0.4690 (+0.004 from hd1).
- **Curve** (V1, all pilot sources): n = 5/10/15/20 → 0.424 / 0.471 / 0.489 / 0.505. Not flat.
- Pilot + humanSL (stage PH): humanSL alone V1 0.5402 ± 0.0100. ord_tau on cnn_pilot+permove_pilot+humanSL+hand
  0.5800 ± 0.0097. The pool_tau and lr_tau runs of that stage were stopped unfinished when cnn full landed; they were
  not logged and not used.

## Stage F1: cnn_v2 full + humanSL + hand (14:00–; leader's run order; A3 frozen 15:25 after eval #17)

| # | fit | config | balanced ± SE | expscore ± SE | per level (balanced) D C B A 1D 2D 3D 4D 5D 6D | note |
|---|---|---|---|---|---|---|
| 17 | dev-CV | ord_tau cnn+humansl+hand | **0.6191 ± 0.0100** | 0.6176 ± 0.0101 | .808 .631 .627 .564 .503 .478 .517 .578 .672 .813 | λ 1e-3 ×4, 1e-4 ×1 (boundary); α ≈ 0.05; curve n = 5/10/15/20: 0.568 / 0.620 / 0.640 / 0.650 |
| 18 | calib→dev | ord_tau cnn+humansl+hand | **0.6231 ± 0.0096** | 0.6189 ± 0.0101 | .826 .652 .631 .572 .508 .486 .526 .561 .664 .806 | λ 1e-4 (boundary), α 0.04. Calib players' games were in cnn's ival (epoch choice only, never fitted) |
| 19 | no-fit | cnn alone (= cnn direct) | 0.5943 ± 0.0107 | 0.5816 ± 0.0116 | | CE 1.6621; S1 reference |
| 20 | dev-CV | ord_tau cnn+humansl+hand, minus hd1 (A1) | 0.6184 ± 0.0099 | 0.6172 ± 0.0100 | .809 .630 .628 .565 .501 .478 .516 .577 .671 .810 | hd1 adds only +0.0007, so the shifted HD feature carries ~nothing here |
| 21 | dev-CV | A3 (i) progress read: ord_tau cnn+humansl+**engine**+hand | **0.6479 ± 0.0096** | 0.6482 ± 0.0097 | .817 .655 .653 .594 .540 .496 .574 .614 .694 .841 | F = 51 (engine own 10 + opp 10); λ 1e-4/1e-3/1e-2/1e-3/1e-3; α ≈ 0.045; +0.029 over #17 |
| 22 | dev-CV | A3 (i) progress read: ord_tau cnn+humansl+engine+**permove**+hand | 0.6490 ± 0.0098 | 0.6481 ± 0.0101 | .819 .658 .656 .602 .544 .501 .575 .604 .692 .840 | permove = A3 average of the Kaggle + PC members; F = 62; +0.001 over #21 |
| 23 | dev-CV | **A5 progress read** (planned as stage-F V3 too; per A6 a progress read only): ord_tau on six sources | **0.6726 ± 0.0091** | 0.6735 ± 0.0091 | .828 .671 .695 .615 .570 .543 .607 .647 .706 .845 | + permove_opp (rank-019 only); F = 73; λ 1e-4 ×4 (boundary), 1e-3 ×1; α ≈ 0.045; curve n = 5/10/15/20: 0.605 / 0.672 / 0.700 / 0.717 |
| 24 | dev-CV | V1 lr_tau on the same six sources (started as stage-F V1; per A6 a progress read only) | 0.6219 ± 0.0099 | 0.6235 ± 0.0099 | .799 .641 .634 .590 .515 .454 .551 .566 .660 .809 | λ 1e-2 ×5; α 0.14; far below V3 |
| 25 | dev-CV | A6 lever-2 progress read: ord_tau, permove_opp = 2-member average (rank-019 + rank-015 on opponent moves) | **0.6772 ± 0.0090** | 0.6750 ± 0.0091 | .824 .664 .693 .618 .584 .538 .620 .661 .715 .854 | F = 73; λ 1e-3 ×3, 1e-4 ×2; α 0.04; +0.005 over #23 |
| 26 | dev-CV | A8 progress read: #25 sources + **spread** (26) | 0.6758 ± 0.0089 | 0.6744 ± 0.0090 | .825 .670 .690 .622 .582 .548 .606 .657 .706 .851 | F = 99; λ 1e-2/1e-4/1e-2/1e-4/1e-3; α ≈ 0.05; −0.001 vs #25 (no gain; included unconditionally per A8) |
| 27 | dev-CV | **A4 cnn_v2b progress read (A10 step 1): full list**, cnn = cnn_v2 + cnn_v2b (2-member average) | **0.6769 ± 0.0088** | 0.6755 ± 0.0090 | .830 .672 .694 .620 .588 .544 .606 .655 .709 .852 | F = 99; λ 1e-2/1e-4/1e-3/1e-4/1e-3; α 0.04; +0.001 vs #26. This is the full list of tonight's pipeline |
| 28 | dev-CV | **A12 L1 engine8 progress read**: #27 list with engine → engine8 and spread → spread8 (8-visit engine) | 0.6762 ± 0.0089 | 0.6747 ± 0.0092 | .830 .672 .688 .619 .582 .552 .609 .655 .705 .850 | F = 99; λ 1e-3/1e-4/1e-2/1e-4/1e-3; α ≈ 0.04; **paired vs #27: −0.0007 ± 0.0022 balanced, −0.0008 ± 0.0021 expscore**. Run in 3 chunks (folds 0–2, folds 3–4, combine), each under 9 min |

- The stack adds about +0.025 over cnn alone, on both dev-CV and calib→dev.
- The two fits agree, so the dev-CV fold-mixing artifact is small here.
- **A3 (15:25)** limits further dev evaluations to (i) one ord_tau progress read per arriving source and (ii) the
  pre-registered stage-F set. The old queue was cut after #18: no minus-hand, no lr_tau / pool_tau, no loose-tolerance
  score check on this stage. The minus-hd1 ablation of #17 (A1) runs as #20.
- **A3 code (no dev scoring):**
  - `cnn` / `permove` are now multi-member logp sources: the per-game members' logp are averaged on common gids, then
    renormalised. Members are added with `--member name=template`.
  - The frozen model stores the members and per-member SHA-256 for dev / calib / test (holdout if present).
    `verify_files` refuses a changed or different member set.
  - `engine` enters as 2 n_scored-weighted blocks (own_ 9 values + opp_ 9 values; weights `own_n_scored`,
    `opp_n_scored`). A question with zero total weight in a block raises, because real engine games always have
    scored moves.
  - Equivalence check: cnn (dev, calib), humanSL and cnn_pilot game tables are byte-identical before and after the
    patch.
  - **Contract test** (`scratchpad/contract_a3.py`; synthetic second cnn member = real logp + noise, shuffled order;
    synthetic engine files with the rank-018 layout, NaN values on zero-weight games; nothing scored):
    - 2-member average == manual renormalised mean (max abs error 0).
    - Features build on dev (76000×49), calib (80000×49) and test (800×49); 18 engine columns.
    - Engine own-block weighted mean == manual for test question 0.
    - An unfitted ord_tau model is frozen with both members, the members are restored on load, and the writer gives
      800 rows in sample order, 40 per level per split.
    - A changed member file is refused.
    - Result: `A3 CONTRACT TEST PASSED`. The real engine `feat_names` are re-checked when its files land.
  - **Engine files landed (15:52–16:05) and pass the contract:**
    - `feat_names` are exactly own_{loss_mean … top1_rate, n_scored} and opp_{same}.
    - Dev / calib / test have 14,091 / 11,490 / 10,000 games. All values are finite, there are no duplicate gids,
      and own/opp n_scored are ≥ 20.
    - Coverage is full for dev core, the canonical calib pool and test.
  - **Engine form per the frozen A3 text, "own 10 + opp 10" (16:18, before any engine fit):** each block's n_scored
    also enters as an n_scored-weighted mean (Σw²/Σw), giving 20 engine features. The contract test above used 18.
    humanSL is unchanged (12 features, n_scored as the weight only).

## Stage F plan (A4, leader 17:00; written before any stage-F number)

- **Start:** when permove's Kaggle run (`permove_{split}.npz`) and rank-019 (`permove_pc_{split}.npz`) have each landed
  (contract-checked: canonical calib coverage, dev core, test) or definitively failed.
- **Sources:** cnn (cnn_v2), humanSL, engine (own 10 + opp 10), permove (A3 average of both members, via
  `--member permove=data/preds/permove/permove_pc_{split}.npz`), hand.
- **Order (leader):**
  1. V3 ord_tau dev-CV, with the curve.
  2. V1 lr_tau dev-CV.
  3. V2 pool_tau dev-CV.
  4. calib->dev for each.
  5. No-fit pool (cnn + permove), the S1 reference.
  6. Ablations of the **chosen** variant: each source alone, all minus hd1, all minus hand.
- **Deviation from my pre-registration, logged:** it said ablations run with V1. The leader (A4) directs that they
  run with the chosen variant instead.
- **Selection:** the highest dev-CV primary among V1/V2/V3. Then the S1 rule: if the chosen config does not beat the
  no-fit pool by more than ~1 SE on calib->dev, the final pipeline is the no-fit pool.
- **Then:**
  - cnn_v2b joins unconditionally as the A3 cnn average: one logged dev-CV eval. The bug check is cnn_v2b's own
    direct dev balanced ≥ 0.573.
  - Then the final fit (c) on dev + calib, the freeze and the test candidate.
  - The leader runs holdout once (`stacker.py holdout --model data/stack/final_<cfg>.npz --final`).
- **Speed option (not used unless the leader OKs it):** `--workers k` fits the outer folds in parallel spawn
  processes. Predictions are identical (hand-only ord_tau test: max |Δ logp| 0, same lambdas), but the gain is only
  1.35× with 3 workers (375 → 277 s), because the throttle is a package power cap.
- **A5 (18:55): permove_opp** is the rank-019 model scored on the opponent's moves
  (`permove_pc_opp_{split}.npz`).
  - It is a separate logp source (centred mean + sd, 11 features), not averaged into permove, and is included
    unconditionally.
  - It is excluded from the no-fit pool (leader agreed): its logp is the opponent's level under the own-move
    calibrator, not a calibrated posterior of the target's level.
  - It waits until 21:30 at most; after that it is dropped for good.
  - **Landed 19:29 and passes the contract:**
    - dev / calib / test / holdout = 14,091 / 11,490 / 10,000 / 13,471 games, equal to their pools.
    - logp is normalised and finite, with no duplicates.
    - It is in stage F.
    - permove reports it alone (sumlogp) at 0.590 ± 0.011 dev balanced, against 0.552 for rank-019's own moves.
- **Progress-read mapping (leader approved 19:0x):**
  1. When the permove Kaggle files pass the contract: the A3 (i) progress read, ord_tau dev-CV on cnn + humanSL +
     engine + permove (2-member average) + hand.
  2. The A5 progress read and stage-F step 1 (V3 dev-CV on all six sources) are the same config. It is run once and
     logged once, with both labels.
- **rank-019 (permove_pc) contract (18:40):**
  - dev 52,748 / calib 43,337 / test 10,000 / holdout 44,062 games.
  - logp is normalised (|lse| < 1e-7), finite, with no duplicates.
  - It covers dev core, the canonical calib pool and test.
  - Its leak guard (rank-019 notes): 698,408 training games of 6,559 players; train∩dev, train∩holdout, train∩calib
    and calib∩(dev∪holdout) all 0.
- **permove Kaggle (rank-015 full) contract (19:55):**
  - dev 52,748 / calib 43,337 / test 10,000 / holdout 44,062 games.
  - logp is normalised, finite, with no duplicates.
  - It covers dev core, the canonical calib pool, test and holdout core.
  - Leak guard: rank-015 notes (train.py guard at every start).
- **Stage-F runs before A6:**
  - #22 (A3 permove progress read) and #23 (A5 progress read = V3 dev-CV on six sources).
  - The V1 dev-CV started at 20:10 (#24), logged as a progress read only per A6.
  - The queue was paused at 20:15 (leader). V2, calib->dev ×3, no-fit and the ablations were not run.

## A6 (20:30, leader): opponent-move levers; stage F runs once on the final list

- **Lever 1, `humansl_opp`** (`data/humansl/humansl_opp_{split}.npz`): the humanSL recipe on up to 20 opponent moves
  per game. It is a separate source in the humanSL form (12 columns, n_scored-weighted). Code is in; synthetic check
  passed (12 columns, finite).
- **Lever 2:** rank-015 on opponent moves (`data/preds/permove/permove_opp_{split}.npz`). It is the second member of
  `permove_opp`, A3-averaged with `permove_pc_opp` (added with `--member permove_opp=...`). Synthetic check passed:
  the 2-member average is normalised.
- **Inclusion:** each lever is included unconditionally, with one logged ord_tau dev-CV progress read when it lands.
  A lever not contract-checked by 01:30 (or by cnn_v2b's landing, if later) is dropped for good.
- **Stage F:** once, on the final list.
  - V3 / V1 / V2 dev-CV.
  - calib->dev ×3.
  - The no-fit pool (cnn + permove).
  - Ablations of the chosen variant.
  - Then cnn_v2b (A4) and fit (c). The λ grid is unchanged.

## A7 (21:45): today's 5 public-LB candidates (test only; no dev eval, no holdout)

- Code: `build_preview.py`, then `build_t5.py`. Logs: `candidates_build.log`, `candidates_2026-11-09_build.log`.
- **Upload set:** `candidates_2026-11-09/` (t1..t5 plus `manifest.csv`). Upload order is t1 → t5; the LB keeps the
  last upload.

| tag | sources | fit (c): λ / α | dev-CV | SHA-256 |
|---|---|---|---|---|
| t1_cnn | cnn_v2 | none (meanlogp) | 0.5943 (#19) | 7c17c310e6ca1d34… |
| t2_cnn_hsl_hand | cnn + humanSL + hand | 1e-4 / 0.047 | 0.6191 (#17) | cd3972cd2b676260… |
| t3_noopp | + engine + permove (2 members) | 1e-3 / 0.041 | 0.6490 (#22) | f4535c087cd23f90… |
| t4_full_nohand | t5 minus hand | 1e-4 / 0.041 | none yet (stage-F minus-hand ablation) | 138c954fcf158021… |
| t5_full | #25 sources (permove_opp 2 members) | 1e-4 / 0.040 | 0.6772 (#25) | c3371ac1c18d958d… |

- t2–t5: ord_tau fit (c) on 156,000 rows (200 dev draws + 200 calib draws) of 909 players, with balanced 40/level
  decoding per split.
- Models are frozen as `data/stack/final_preview-20261109_*.npz` with per-member SHA-256s.
- t1/t3/t5 reuse the preview fits C1/C2/C3 (`candidates/`, built first on an earlier request) and are byte-identical
  to them. `candidates/` is not an upload set.
- Checks on every file: 800 rows, the sample header and order, the 10 labels only, no NaN, 40 per level in public
  and in private.
- Agreement between rungs: t1/t2 .608, t2/t3 .671, t3/t4 .735, t4/t5 .910; t1/t5 .500.
- Test-vs-dev feature shift: only engine own/opp n_scored reach |z| ≥ 0.2 (−0.21 / −0.20 dev SD).
- These are previews. The final pipeline is stage F → cnn_v2b → fit (c), frozen separately.

## A8 (22:10): source `spread` (`src/spreadfeat.py`; CPU only, from existing arrays)

- **26 question-level features**, pooled over the question's games:
  - humanSL own moves: median logP, best-profile share and share below ln 0.01, per profile (18);
  - engine: pooled p75 and p90 of point loss (clipped at 0, rank-018's definition), own and opp (4);
  - engine: SD over games of the per-game mean point loss, own and opp (2; 0 when n = 1);
  - cnn_v2 per-game expected level: min and max (2).
- **Wiring:** it enters as one source, standardised inside folds. Its input files (humansl, engine moves, cnn_v2) are
  its members, so a frozen model records their SHA-256.
- **Self-test:** two synthetic games with hand-computed answers; 20 values match, including SD = 0 for n = 1.
- **Contract (`spreadfeat.py contract`, PASS):**
  - dev core / calib pool / test / holdout core: all gids present in the 3 inputs.
  - 0 games without scored own or opp engine moves.
  - Per-game mean clipped point loss == rank-018 own/opp_loss_mean (max abs diff ≤ 3.4e-6).
  - Features finite on dev draws (76000×26), calib draws (80000×26) and test (800×26).
  - Holdout: files and coverage only, not featurised.
- Progress read #26 (#25 sources + spread): 0.6758 ± 0.0089, −0.001 vs #25. Included unconditionally.

## Final stage-F source list (leader, ~23:2x)

- **humansl_opp is dropped under A6.** It never started, and its retry loop was reaped for low memory.
- My file waiters were stopped by Claude Code at ~22:15 (low system memory) and are not re-armed, by the leader's
  instruction.
- **Final list:** cnn (+ cnn_v2b as a per-game logp member only if it passes the A4 bar, direct dev ≥ 0.573),
  humanSL, engine, permove (Kaggle + PC members), permove_opp (rank-019 + rank-015 members), hand, spread.
- **Go signal:** the leader's message on cnn_v2b's pass or fail (kernel ETA 01:00–01:40). Then stage F runs once:
  V3 / V1 / V2 dev-CV, calib->dev ×3, no-fit pool (cnn + permove), ablations of the chosen variant, then fit (c),
  freeze and the test candidate. Nothing runs before that signal. **Superseded by A10, below.**

## A9 / A10 (23:24 / 23:26, leader): execution locks; holdout deferred to a fixed trigger

- **A9 locks:**
  - Foreground only, one Python process at a time.
  - Append each result to dev_evals.tsv as soon as it finishes.
  - Ablations are descriptive only: fit (c) uses the full list.
- **A10, tonight only, after cnn_v2b's A4 check:** the cnn agent tells me whether it passed; then I wait for the
  leader's go message, and run only:
  1. One V3 ord_tau dev-CV progress read on the full list (cnn [+ cnn_v2b if it passed], humanSL, engine,
     permove ×2, permove_opp ×2, hand, spread).
  2. V3 fit (c) on dev + calib, same list.
  3. Freeze `data/stack/final_<cfg>.npz` with per-member SHAs, write the test candidate (800 rows, 40 per level per
     split), post both SHA-256s on the board, and message the leader.
- **Not tonight:** V1/V2 dev-CV, calib->dev, no-fit pool, ablations. That selection set runs once, on the final list,
  just before the holdout trigger. The trigger is the earlier of 24 h after lever L1 (engine with more visits) lands
  or is dropped, or 2026-11-20 23:59. No holdout of any kind before then.

## A10 tonight: done (leader GO 01:4x, after cnn_v2b passed A4)

- **cnn_v2b contract (my check):** dev 52,748 / calib 43,337 / test 10,000 games; logp normalised and finite, no
  duplicates; covers dev core, the canonical calib pool and test. Its holdout file exists (not opened).
  - cnn's caveat (A13.3): the best epoch, 18, is not the last evaluation (18.38). The epoch pick used ival, which
    contains the calib players, so calib is in-sample for that selection (ΔNLL 0.0005).
  - cnn_v2 and cnn_v2b are two seeds of one recipe on the same data, so they are one family and not independent.
- **Step 1, #27 (A4 cnn_v2b progress read):** V3 ord_tau dev-CV on the full list — cnn (v2 + v2b), humanSL, engine,
  permove ×2, permove_opp ×2, hand, spread — **0.6769 ± 0.0088 balanced / 0.6755 ± 0.0090 expscore**.
- **Step 2, V3 fit (c)** on 156,000 rows of 909 dev + calib players: λ 1e-4 (grid boundary), α 0.035, F = 99.
  `build_final_a10.py` → `build_final_a10.log`.
- **Step 3, freeze** with the A13.2 rules: all 7 sources have records on dev / calib / test / holdout, members
  included (cnn 2, permove 2, permove_opp 2, spread 3, hand cache 1).
  - `data/stack/final_a10_v3_full_20261110.npz`, SHA-256 `82a5b017984f7087c3fa564f7b925bca4a3122b6bd5bd62cf551c6216c3c126f`.
  - Test candidate `candidates_final/candidate_a10_v3_full_20261110.csv`, SHA-256
    `e5ab230285e67060017e25d539a8230d22ebaf6869da4f769b57c0ec42aa9604`.
  - `verify_candidates.py`: ALL OK (800 rows, sample header and order, valid labels, no NaN, 40 per level per split).
    Agreement with t5_full is 0.914.
  - Test-vs-dev shift: only engine own/opp n_scored (−0.21 / −0.20 dev SD).
  - **Uploaded by the user 2026-11-10 23:29:18 as S010:** public 0.6436153, 44/115 (public − dev #27 = −0.033).
    Byte-exact copy `logs/submissions/2026-11-10_2329_rank_a10-v3-full.csv`. vs S009 (frozen L1 file) +0.012 on 34
    differing public questions; vs S008 +0.002 on 37 differing. Both inside noise.
- **Not run tonight (A10):** V1/V2 dev-CV, calib->dev, the no-fit pool, ablations, and any holdout. The stage-F
  selection set runs once, on the final list, just before the holdout trigger.

## A12 L1: engine8 progress read (#28, 2026-11-10 ~05:00; leader's order, the single pre-registered L1 read)

- **New sources, existing ones untouched:**
  - `engine8` is `engine` with files `data/engine8/engine8_{split}.npz`.
  - `spread8` is `spread` with the engine member set to `data/engine8/engine8_{split}_moves.npz`.
  - The spread table cache is now keyed by (source, split).
- **Checks before the read:**
  - engine8 `feat_names` == the 1-visit names (own_/opp_ blocks of 10, n_scored included).
  - Moves keys are identical (gid, row, move, own, ploss, wrloss, logp, top1).
  - dev gid sets are equal; no non-finite values.
  - `spreadfeat.Tables` loads dev (14,091) and calib (11,490) with the engine8 moves.
  - `final_a10_v3_full_20261110.npz` still passes `verify_files` on dev / calib / test.
  - 1-visit spread test features are identical before and after the patch.
  - engine8 test/holdout files do not exist yet (kernel B), which is fine for a dev-CV read.
- **Chunked devcv** (#27 took 566 s, over the 9-minute cap):
  - `--folds 0,1,2` (385 s), then `--folds 3,4` (332 s), store the out-of-fold predictions plus a features SHA.
  - `--combine` (147 s) recomputes the features, checks the SHA (3ee8098acb85), and scores and logs once.
  - The result is identical to a single run: same fits, nothing scored per chunk.
- **Result #28:** 0.6762 ± 0.0089 balanced, 0.6747 ± 0.0092 expscore.
  - Paired vs #27 (`stacker.py paired` on the two OOF arrays): −0.0007 ± 0.0022 balanced, −0.0008 ± 0.0021
    expscore. No measurable gain from 8 visits.
- **Not run (leader):** calib->dev, final, holdout, ablations, extra variants. A13.1 (the dev-vs-holdout SMD check)
  still gates any engine8 fit (c), freeze or holdout use.

## STAGE F (2026-11-10, after A13.1 PASS): the rank-017 selection set, run once on the final list

- **Final list (= the #28 list):** cnn (v2 + v2b), humanSL, engine8, permove ×2, permove_opp ×2, hand, spread8.
- **Execution:** foreground, one Python process at a time, each command under 9 min. Logged in `stageF_runs.log`.
  - Question features are cached on disk (`data/stack/featcache/`): key = sources + split + question gids + each
    input file's size/mtime. A check showed cached == fresh exactly, and the features SHA (3ee8098acb85) equals #28's.
  - Long dev-CVs ran in `--folds` chunks plus `--combine`.

### Selection set (A13.4: side by side)

| variant | dev-CV balanced ± SE | dev-CV expscore | calib→dev balanced ± SE | calib→dev expscore | λ (dev-CV folds / calib) | α |
|---|---|---|---|---|---|---|
| **V3 ord_tau** | **0.6762 ± 0.0089** | 0.6747 | **0.6752 ± 0.0088** | 0.6746 | 1e-3,1e-4,1e-2,1e-4,1e-3 / 1e-2 | 0.04 / 0.03 |
| V1 lr_tau | 0.6289 ± 0.0096 | 0.6309 | 0.6408 ± 0.0097 | 0.6386 | 1e-2 ×5 / 1e-2 | 0.15 / 0.18 |
| V2 pool_tau | 0.6285 ± 0.0102 | 0.6298 | 0.6439 ± 0.0094 | 0.6404 | 1 ×5 / 0.1 | 0.37 / 0.33 |
| no-fit pool (cnn + permove) | 0.5934 ± 0.0120 | 0.5906 | = dev (nothing fitted) | | – | – |

- V3 dev-CV with the curve: n = 5/10/15/20 → 0.6115 / 0.6759 / 0.7019 / 0.7156 (expscore 0.610 / 0.675 / 0.701 /
  0.714).
- The stage-F V3 dev-CV is identical to #28 (deterministic re-run for the curve, same features SHA).
- Calib→dev caveats:
  - The calib players were in cnn's ival (epoch choice only). cnn_v2b's best epoch is not its last (A13.3).
  - The permove / permove_opp calibrators were fitted on calib questions.
- **Oddity, reported and not re-run:** V2's calib→dev β = cnn 3.24, permove **−3.49**, permove_opp 11.45. The
  negative weight on a calibrated source suggests collinearity between permove and permove_opp (same models, own vs
  opponent moves).
- **Oddity:** the no-fit pool (0.5934) is below cnn_v2b alone (0.6055 direct, cnn's number). permove's sumlogp form
  is much sharper than cnn's meanlogp, so it dominates the unweighted sum.

### Decision (written before step 7)

- **Rule (rank-017 pre-registration):** the highest dev-CV primary among V1/V2/V3 → **V3 ord_tau (0.6762)**, ahead
  of V1 0.6289 and V2 0.6285.
- **S1 check:** V3 calib→dev 0.6752 ± 0.0088 against the no-fit pool 0.5934 is +0.082, far above 1 SE (0.0088).
  The paired dev-CV difference V3 − no-fit is +0.0828 ± 0.0111 balanced (+0.0841 ± 0.0111 expscore). **V3 stays the
  final pipeline.**
- Next: step 7 (ablations of V3, descriptive only), then step 8 (fit (c) with V3 on the full list).

### Ablations of V3 (descriptive only, A9: fit (c) uses the full list whatever they show)

| config (V3 ord_tau dev-CV) | balanced ± SE | expscore | vs full 0.6762 |
|---|---|---|---|
| full list (stage-F V3) | 0.6762 ± 0.0089 | 0.6747 | – |
| cnn alone (v2 + v2b) | 0.6029 ± 0.0102 | 0.6028 | −0.073 |
| humanSL alone | 0.5512 ± 0.0098 | 0.5515 | −0.125 |
| engine8 alone | 0.5401 ± 0.0088 | 0.5395 | −0.136 |
| permove alone (2 members) | 0.5684 ± 0.0113 | 0.5690 | −0.108 |
| **permove_opp alone** (2 members) | **0.6170 ± 0.0096** | 0.6163 | −0.059 |
| hand alone | 0.3145 ± 0.0096 | 0.3112 | −0.362 |
| spread8 alone | 0.5989 ± 0.0093 | 0.5980 | −0.077 |
| all minus hd1 (A1) | **0.6788 ± 0.0088** | 0.6777 | +0.003 |
| all minus hand | 0.6772 ± 0.0087 | 0.6777 | +0.001 |

- **Observations (reported, nothing re-run or changed):**
  - The best single source is permove_opp, at 0.617 alone (above cnn alone, 0.603).
  - Removing hd1 or the whole hand block does not hurt (+0.003 / +0.001, within paired noise). The HD feature, with
    its known test shift, carries nothing in the full stack. Per A9 it stays in fit (c).
  - **Oddity:** permove alone (2-member average) gives 0.568, below the Kaggle member's direct 0.593 (permove's
    number). Either the weaker PC member (0.552) pulls the average down, or the V3 form costs on this source. The
    A3 form is fixed, so this is reported only.

### Step 8: fit (c), freeze and test candidate

- **V3 ord_tau fit (c)** on 156,000 rows (200 dev + 200 calib draws) of 909 players, full list: λ 1e-4 (grid
  boundary), α 0.035, F = 99. `build_final_l1.py` → `build_final_l1.log`, 4.5 min.
- **Frozen** `data/stack/final_l1_ord_tau_full_20261110.npz`, SHA-256
  `b46107af7f8e6d984dd41222f5401c09e54431a9259f287b4a228200c34dcffd`.
  - A13.2 freeze passed: all 7 sources are recorded on dev / calib / test / holdout.
  - Members: cnn 2, permove 2, permove_opp 2, spread8 3, plus the hand cache. engine8_holdout.npz and
    engine8_holdout_moves.npz are included.
- **Test candidate** `candidates_final/candidate_l1_ord_tau_full_20261110.csv`, SHA-256
  `65b856ec0a61d9784bec8ddfde506fafb311616558e6e64579dc685c64fcb851`.
  - `verify_candidates.py` with candidate_a10_v3_full_20261110.csv: both OK, ALL OK, agreement 0.917.
  - Test-vs-dev shift: only engine8 own/opp n_scored (−0.21 / −0.20 dev SD).
- **Dev reads logged:** dev_evals.tsv has 44 rows. Stage F is rows #29–#44:
  - #29 V3 dev-CV is identical to #28, re-run deterministically for the curve;
  - #30–#31 V1 and V2 dev-CV;
  - #32–#34 calib->dev for V3 / V1 / V2;
  - #35 no-fit pool;
  - #36–#44 ablations.
- **Holdout:** not run. The leader runs `stacker.py holdout --model data/stack/final_l1_ord_tau_full_20261110.npz
  --final` once.

## A13.2 (2026-11-10 01:2x, leader): freeze and --final must RAISE on a missing or changed holdout file

- **Code change in `src/stacker.py`** (no data, fit or dev eval touched):
  - `freeze_files` now refuses, with `FileNotFoundError "A13.2 freeze refused"`, unless every file of every source
    exists on dev, calib, test **and holdout**. All four are recorded with SHA-256.
  - Hand features are now included: `source_files('hand', split)` returns the cache `data/stack/hand_<split>.npz`.
  - `verify_files`, called at the start of `write_candidate` (test) and `holdout_run` (`--final`, before any holdout
    draw), now raises `AssertionError "A13.2 refused"` if:
    - a source has no record for the split;
    - its current file list differs from the frozen one;
    - any file is missing;
    - any SHA-256 differs.
  - The old "WARNING … not present at freeze time" path is gone.
  - Consequence: the preview models (`final_preview-20261109_*`) carry no hand / holdout record for every source,
    so they would now be refused for a rewrite. They are frozen previews only.
- **Targeted test** (`scratchpad/a13_test.py`):
  - Synthetic temp files only (50-game random logp per split); the real holdout files are never used.
  - `evalkit.make_draws` / `evaluate_questions` are stubbed to raise, so no holdout metric can be computed.
  - Output:
    ```
    ok 1: freeze refused -> A13.2 freeze refused: source permove_opp, holdout file(s) missing: [...syn_holdout.npz]
    ok 2: happy path - holdout files verified (SHA match), stopped at the stubbed scoring call
    ok 3: changed byte refused -> A13.2 refused: ...syn_holdout.npz changed since the model was frozen (...)
    ok 4: missing holdout file refused -> A13.2 refused: ...syn_holdout.npz is missing (frozen sha ...)
    A13.2 TEST PASSED (4 checks; synthetic temp files only, scoring stubbed, no holdout metric computed)
    ```
- **Existence check (no hashing, no reading):** every file of the final list (cnn, humanSL, engine, permove ×2,
  permove_opp ×2, hand cache, spread inputs) exists on dev / calib / test / holdout. If cnn_v2b joins, its holdout
  file must exist too, or the freeze refuses.

## Leakage checklist (outputs pasted below as they are run)

**Built into the code (raise on failure):**
- devcv: per fold, `assert_no_leak(fit players, 'dev', allow_dev=True, eval_ids=fold players)` plus an explicit
  disjointness assert.
- calib2dev: `assert_no_leak(calib players and calib gids, 'dev')`; calib ∩ dev players = ∅.
- final: `assert_no_leak(dev+calib players and gids, 'holdout', allow_dev=True)`.
- Standardisation (mean/SD) and lambda are fitted on the fitting rows only, inside each fold. Hand features are
  per-game deterministic functions, so nothing is fitted there.
- A missing gid in any source raises (`_lookup`). Canonical calib coverage is checked before any calib use.

**`stacker.py leakcheck` (2026-11-09 10:5x):**
```
calib pool sha256 e4bf4c366b29af5795e9e50669ceea54af4442484b1145b120e1d69e3affb1f6 (canonical: True)
calib players 400, splits {'train_v2': 400}; pool players == calib_players.csv: True
evalkit.assert_no_leak(calib players / calib gids, dev and holdout): OK
cnn pilot train_gids: 38498 games, calib-player games inside: 2194, calib players inside: 17, dev/holdout players: 0
cnn full train_gids: data/preds/cnn_v2/full/train_gids.npy not present yet
data/preds/cnn_v2/pilot/ival_players.txt: 350 players, calib inside: 27, dev/holdout inside: 0
dev folds: 515 players, each in one fold: True
```
- The cnn **pilot** was trained before the calib set existed, so it saw 17 calib players. It is used for dev-CV only,
  never with calib. The full cnn run excludes the calib players (leader, 10:24); re-checked when its list lands.

**`stacker.py leakcheck` re-run with the cnn full-run lists (14:20):**
```
cnn full train_gids: 665715 games, calib-player games inside: 0, calib players inside: 0, dev/holdout players: 0
data/preds/cnn_v2/run/ival_players.txt: 723 players, calib inside: 400, dev/holdout inside: 0
```
- **Caveat on every calib->dev number with cnn:** the calib players were in cnn's ival sample. ival chose the
  epoch only and was never fitted on (cnn, rank-013).
- Calib coverage: `humansl_calib.npz` has 11,490 games, equal to the canonical pool, finite, n_scored 20.
  `cnn_v2_calib.npz` (43,337 games) contains every canonical gid.

**Optimiser tolerance (14:15, numerical only; leader OK):** L-BFGS-B ftol 1e-11 / gtol 1e-7 / maxiter 2000 was
changed to 1e-9 / 1e-5 / 500, because the CPU is throttled (Processor Performance 8.6%; a 19000×31×10 matmul takes
25 ms).
- Check (`scratchpad toltest.py`, one inner-size fit on cnn+humansl+hand, folds 1–4 every 4th draw, predictions on
  fold 0):
  - ord_tau: loss 1.2314726 both, max |Δp| 5.8e-4, argmax agreement 1.0000, 211 s → 43 s.
  - lr_tau: loss 1.1266113 vs 1.1266115, max |Δp| 9.0e-4, agreement 0.9997.
- A score-level check (pilot ord_tau re-run with the loose tolerance vs 0.4955) is queued last.
- Runs before 14:15 used the tight tolerance; runs after it use the loose one.

**Self-test (`stacker.py selftest`):** lp block == centred `evalkit.aggregate_questions(..., 'meanlogp')`, max abs
error 1.55e-15 (question order and aggregation aligned); direct evalkit cnn pilot 0.4026 (= rank-013); all three
variants fit planted LR data (train CE 1.44 vs uniform 2.30).
`handfeat.py check`: 204 games (incl. shortest/longest, train and test) vs a plain loop, 0 mismatches.
Cached means, test: line1 .092, dist 3.136, last **0.528**, hd1 **0.228** (rank-010 §9 / rank-016 values reproduced).

## Dev evaluations (every one logged; config -> score)

| # | time | stage | fit | config | sources | balanced ± SE | expscore ± SE | argmax | lambda / alpha | note |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 11-09 10:46 | P | devcv | lr_tau | cnn_pilot+permove_pilot+hand | 0.4732 ± 0.0108 | 0.4771 ± 0.0109 | 0.4618 | 0.01,0.01,0.01,0.01,0.01 / 0.27,0.29,0.28,0.26,0.27 | pilot framework test; curve n5=0.4242/0.4252 n10=0.4706/0.4740 n15=0.4890/0.4942 n20=0.5051/0.5102 |
| 2 | 11-09 10:51 | P | devcv | lr_tau | permove_pilot | 0.4636 ± 0.0100 | 0.4669 ± 0.0100 | 0.4538 | 0.001,0.01,0.01,0.01,0.01 / 0.39,0.27,0.25,0.24,0.25 | pilot |
| 3 | 11-09 10:54 | P | devcv | lr_tau | cnn_pilot | 0.3974 ± 0.0098 | 0.4060 ± 0.0097 | 0.3937 | 0.01,0.01,0.01,0.01,0.01 / 0.41,0.43,0.40,0.39,0.40 | pilot |
| 4 | 11-09 10:56 | P | devcv | lr_tau | hand | 0.3010 ± 0.0103 | 0.3023 ± 0.0101 | 0.3038 | 0.01,0.01,0.01,0.01,0.01 / 0.38,0.38,0.38,0.36,0.35 | pilot |
| 5 | 11-09 11:01 | P | devcv | lr_plain | cnn_pilot+permove_pilot+hand | 0.4740 ± 0.0109 | 0.4792 ± 0.0109 | 0.4619 | 0.01,0.01,0.01,0.01,0.01 / 0.00,0.00,0.00,0.00,0.00 | pilot; retired by S1 |
| 6 | 11-09 11:09 | P | devcv | ord_tau | cnn_pilot+permove_pilot+hand | 0.4955 ± 0.0096 | 0.4962 ± 0.0098 | 0.4939 | 0.0001,0.0001,0.0001,0.0001,0.0001 / 0.11,0.10,0.10,0.09,0.11 | pilot |
| 7 | 11-09 11:15 | P | devcv | lr_tau -hand:hd1 | cnn_pilot+permove_pilot+hand | 0.4690 ± 0.0108 | 0.4728 ± 0.0108 | 0.4599 | 0.01,0.01,0.01,0.01,0.01 / 0.29,0.31,0.30,0.28,0.29 | pilot |
| 8 | 11-09 11:12 | P | direct | direct_sumlogp | permove_pilot | 0.4784 ± 0.0100 | 0.4769 ± 0.0105 | 0.4769 | - / - | evalkit score (diagnostic); CE 1.6104 |
| 9 | 11-09 11:12 | P | direct | direct_meanlogp | permove_pilot | 0.4762 ± 0.0100 | 0.4540 ± 0.0099 | 0.4769 | - / - | evalkit score (diagnostic); CE 2.0912 |
| 10 | 11-09 09:45 | P | direct | direct_meanlogp | cnn_pilot | 0.4026 ± 0.0105 | 0.3330 ± 0.0090 | 0.3538 | - / - | by cnn (rank-013), not re-run; CE 2.1225 |
| 11 | 11-09 11:19 | P | devcv | lr_tau -hand | cnn_pilot+permove_pilot+hand | 0.4578 ± 0.0100 | 0.4611 ± 0.0101 | 0.4463 | 0.01,0.01,0.01,0.01,0.01 / 0.29,0.30,0.29,0.27,0.28 | pilot |
| 12 | 11-09 11:19 | P | nofit | nofit_pool | cnn_pilot+permove_pilot | 0.4798 ± 0.0102 | 0.4729 ± 0.0098 | 0.4600 | - / - | S1 reference CE 1.6150 |
| 13 | 11-09 11:49 | P | devcv | pool_tau | cnn_pilot+permove_pilot+hand | 0.4767 ± 0.0102 | 0.4773 ± 0.0101 | 0.4733 | 10,1,10,10,10 / 0.44,0.44,0.44,0.43,0.43 | pilot S1 |
| 14 | 11-09 12:11 | P | devcv | pool_tau | permove_pilot | 0.4754 ± 0.0100 | 0.4753 ± 0.0101 | 0.4727 | 1,1,10,1,1 / 0.44,0.45,0.44,0.44,0.43 | pilot S1 |
| 15 | 11-09 12:37 | PH | devcv | lr_tau | humansl | 0.5402 ± 0.0100 | 0.5399 ± 0.0100 | 0.5251 | 0.001,0.001,0.001,0.001,0.001 / 0.44,0.43,0.42,0.44,0.45 | pilots+humanSL |
| 16 | 11-09 13:19 | PH | devcv | ord_tau | cnn_pilot+permove_pilot+humansl+hand | 0.5800 ± 0.0097 | 0.5797 ± 0.0100 | 0.5804 | 0.001,0.01,0.01,0.01,0.01 / 0.07,0.06,0.07,0.06,0.07 | pilots+humanSL |
| 17 | 11-09 15:06 | F1 | devcv | ord_tau | cnn+humansl+hand | 0.6191 ± 0.0100 | 0.6176 ± 0.0101 | 0.6179 | 0.001,0.001,0.001,0.001,0.0001 / 0.05,0.05,0.05,0.04,0.06 | cnn_full+humanSL+hand; loose tol; curve n5=0.5678/0.5665 n10=0.6202/0.6183 n15=0.6398/0.6381 n20=0.6503/0.6502 |
| 18 | 11-09 15:31 | F1 | calib2dev | ord_tau | cnn+humansl+hand | 0.6231 ± 0.0096 | 0.6189 ± 0.0101 | 0.6214 | 0.0001 / 0.04 | calib games were in cnn ival (epoch choice only); permove n/a |
| 19 | 11-09 15:33 | F1 | nofit | nofit_pool | cnn | 0.5943 ± 0.0107 | 0.5816 ± 0.0116 | 0.5855 | - / - | S1 reference CE 1.6621 |
| 20 | 11-09 16:20 | F1 | devcv | ord_tau -hand:hd1 | cnn+humansl+hand | 0.6184 ± 0.0099 | 0.6172 ± 0.0100 | 0.6173 | 0.0001,0.0001,0.001,0.001,0.0001 / 0.05,0.05,0.05,0.04,0.06 | A1 ablation of eval #17 |
| 21 | 11-09 17:01 | A3i | devcv | ord_tau | cnn+humansl+engine+hand | 0.6479 ± 0.0096 | 0.6482 ± 0.0097 | 0.6481 | 0.0001,0.001,0.01,0.001,0.001 / 0.05,0.04,0.04,0.04,0.05 | A3 progress read: +engine |
| 22 | 11-09 20:00 | A3i | devcv | ord_tau | cnn+humansl+engine+permove+hand | 0.6490 ± 0.0098 | 0.6481 ± 0.0101 | 0.6483 | 0.001,0.001,0.01,0.01,0.01 / 0.05,0.04,0.04,0.03,0.04 | A3 progress read: +permove (2-member avg) |
| 23 | 11-09 20:09 | A5/A6pr | devcv | ord_tau | cnn+humansl+engine+permove+permove_opp+hand | 0.6726 ± 0.0091 | 0.6735 ± 0.0091 | 0.6739 | 0.0001,0.0001,0.0001,0.0001,0.001 / 0.05,0.04,0.05,0.04,0.05 | A5 progress read (was also to be stage-F V3; per A6 a progress read only); curve n5=0.6048/0.6042 n10=0.6718/0.6713 n15=0.6995/0.6998 n20=0.7167/0.7197 |
| 24 | 11-09 20:16 | A6pr | devcv | lr_tau | cnn+humansl+engine+permove+permove_opp+hand | 0.6219 ± 0.0099 | 0.6235 ± 0.0099 | 0.6093 | 0.01,0.01,0.01,0.01,0.01 / 0.14,0.14,0.14,0.13,0.13 | started as stage-F V1; per A6 a progress read only (queue paused 20:15) |
| 25 | 11-09 21:22 | A6i | devcv | ord_tau | cnn+humansl+engine+permove+permove_opp+hand | 0.6772 ± 0.0090 | 0.6750 ± 0.0091 | 0.6747 | 0.001,0.0001,0.001,0.0001,0.001 / 0.04,0.04,0.04,0.04,0.04 | A6 progress read: permove_opp = 2-member avg (rank-019 + rank-015 on opp moves) |
| 26 | 11-09 22:12 | A8i | devcv | ord_tau | cnn+humansl+engine+permove+permove_opp+hand+spread | 0.6758 ± 0.0089 | 0.6744 ± 0.0090 | 0.6742 | 0.01,0.0001,0.01,0.0001,0.001 / 0.05,0.05,0.04,0.05,0.05 | A8 progress read: #25 sources + spread (26) |
| 27 | 11-10 01:44 | A4v2b | devcv | ord_tau | cnn+humansl+engine+permove+permove_opp+hand+spread | 0.6769 ± 0.0088 | 0.6755 ± 0.0090 | 0.6752 | 0.01,0.0001,0.001,0.0001,0.001 / 0.04,0.04,0.04,0.04,0.04 | A4 cnn_v2b progress read (A10 step 1): full list, cnn = cnn_v2 + cnn_v2b |
| 28 | 11-10 05:03 | A12L1 | devcv | ord_tau | cnn+humansl+engine8+permove+permove_opp+hand+spread8 | 0.6762 ± 0.0089 | 0.6747 ± 0.0092 | 0.6746 | 0.001,0.0001,0.01,0.0001,0.001 / 0.05,0.04,0.04,0.04,0.04 | A12 L1 engine8 progress read |
| 29 | 11-10 08:44 | F | devcv | ord_tau | cnn+humansl+engine8+permove+permove_opp+hand+spread8 | 0.6762 ± 0.0089 | 0.6747 ± 0.0092 | 0.6746 | 0.001,0.0001,0.01,0.0001,0.001 / 0.05,0.04,0.04,0.04,0.04 | stage-F V3 dev-CV + curve (same config as #28; deterministic re-run for the curve); curve n5=0.6115/0.6102 n10=0.6759/0.6745 n15=0.7019/0.7008 n20=0.7156/0.7140 |
| 30 | 11-10 08:50 | F | devcv | lr_tau | cnn+humansl+engine8+permove+permove_opp+hand+spread8 | 0.6289 ± 0.0096 | 0.6309 ± 0.0097 | 0.6173 | 0.01,0.01,0.01,0.01,0.01 / 0.15,0.16,0.15,0.14,0.15 | stage-F V1 dev-CV |
| 31 | 11-10 09:03 | F | devcv | pool_tau | cnn+humansl+engine8+permove+permove_opp+hand+spread8 | 0.6285 ± 0.0102 | 0.6298 ± 0.0104 | 0.6258 | 1,1,1,1,1 / 0.37,0.38,0.36,0.35,0.37 | stage-F V2 dev-CV |
| 32 | 11-10 09:05 | F | calib2dev | ord_tau | cnn+humansl+engine8+permove+permove_opp+hand+spread8 | 0.6752 ± 0.0088 | 0.6746 ± 0.0091 | 0.6746 | 0.01 / 0.03 | stage-F calib->dev V3; caveats: calib in cnn ival (epoch choice; v2b best epoch not last), permove calibrators fitted on calib |
| 33 | 11-10 09:08 | F | calib2dev | lr_tau | cnn+humansl+engine8+permove+permove_opp+hand+spread8 | 0.6408 ± 0.0097 | 0.6386 ± 0.0101 | 0.6281 | 0.01 / 0.18 | stage-F calib->dev V1; same caveats |
| 34 | 11-10 09:12 | F | calib2dev | pool_tau | cnn+humansl+engine8+permove+permove_opp+hand+spread8 | 0.6439 ± 0.0094 | 0.6404 ± 0.0096 | 0.6356 | 0.1 / 0.33 | stage-F calib->dev V2; same caveats |
| 35 | 11-10 09:12 | F | nofit | nofit_pool | cnn+permove | 0.5934 ± 0.0120 | 0.5906 ± 0.0122 | 0.5893 | - / - | stage-F S1 reference (no fit: dev-CV = calib->dev) CE 1.3262 |
| 36 | 11-10 09:16 | F | devcv | ord_tau | cnn | 0.6029 ± 0.0102 | 0.6028 ± 0.0104 | 0.6018 | 0.0001,0.0001,0.0001,0.0001,0.0001 / 0.06,0.05,0.05,0.05,0.06 | stage-F ablation (descriptive): cnn alone |
| 37 | 11-10 09:18 | F | devcv | ord_tau | humansl | 0.5512 ± 0.0098 | 0.5515 ± 0.0100 | 0.5507 | 0.001,0.001,0.001,0.0001,0.001 / 0.11,0.10,0.11,0.09,0.11 | stage-F ablation (descriptive): humansl alone |
| 38 | 11-10 09:20 | F | devcv | ord_tau | engine8 | 0.5401 ± 0.0088 | 0.5395 ± 0.0092 | 0.5389 | 0.001,0.001,0.001,0.001,0.001 / 0.14,0.14,0.12,0.13,0.14 | stage-F ablation (descriptive): engine8 alone |
| 39 | 11-10 09:23 | F | devcv | ord_tau | permove | 0.5684 ± 0.0113 | 0.5690 ± 0.0115 | 0.5685 | 0.01,0.01,0.01,0.01,0.01 / 0.04,0.03,0.04,0.03,0.04 | stage-F ablation (descriptive): permove alone |
| 40 | 11-10 09:25 | F | devcv | ord_tau | permove_opp | 0.6170 ± 0.0096 | 0.6163 ± 0.0097 | 0.6155 | 0.0001,0.0001,0.0001,0.0001,0.0001 / 0.05,0.04,0.04,0.04,0.05 | stage-F ablation (descriptive): permove_opp alone |
| 41 | 11-10 09:27 | F | devcv | ord_tau | hand | 0.3145 ± 0.0096 | 0.3112 ± 0.0095 | 0.3148 | 0.001,0.001,0.0001,0.001,0.001 / 0.37,0.30,0.34,0.37,0.35 | stage-F ablation (descriptive): hand alone |
| 42 | 11-10 09:30 | F | devcv | ord_tau | spread8 | 0.5989 ± 0.0093 | 0.5980 ± 0.0095 | 0.5979 | 0.01,0.01,0.01,0.01,0.01 / 0.10,0.09,0.10,0.09,0.11 | stage-F ablation (descriptive): spread8 alone |
| 43 | 11-10 09:38 | F | devcv | ord_tau -hand:hd1 | cnn+humansl+engine8+permove+permove_opp+hand+spread8 | 0.6788 ± 0.0088 | 0.6777 ± 0.0091 | 0.6775 | 0.001,0.0001,0.001,0.0001,0.001 / 0.05,0.04,0.04,0.04,0.04 | stage-F ablation (descriptive): all minus hd1 (A1) |
| 44 | 11-10 09:46 | F | devcv | ord_tau -hand | cnn+humansl+engine8+permove+permove_opp+hand+spread8 | 0.6772 ± 0.0087 | 0.6777 ± 0.0090 | 0.6763 | 0.001,0.0001,0.001,0.0001,0.01 / 0.05,0.04,0.04,0.04,0.04 | stage-F ablation (descriptive): all minus hand |
