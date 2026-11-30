# rank-011: team protocol (pre-registered 2026-11-09, before any new training)

- **Date:** 2026-11-09
- **Owner:** the leader (main Claude session). Agents may append to "Amendments" only with the leader's approval.
- **User's goal (2026-11-09):** "achieve local validation score at least 70.00, but don't overfit and must
  prevent data leakage". Multi-agent team, PC GPU (GTX 1660 Ti 6 GB) and Kaggle GPU (T4, account
  haoping6028) are both allowed.
- **This file is fixed before any result of the new work exists.** Changing a rule later goes into
  "Amendments" with a date and a reason, never by editing the rules in place.

## 1. Metric

- Per question: 1 if the predicted level is exact, 1/e (0.3679) if it is one step away in the order
  D < C < B < A < 1D < 2D < 3D < 4D < 5D < 6D, else 0. The score is the mean over questions.
- **"70.00" means 0.7000 on this 0–1 scale.** No other metric (exact accuracy, a per-level mean, a
  subset, the best of several decoders) may stand in for it.

## 2. Splits (by player; every level has disjoint players already, rank-010)

| split | who | use |
|---|---|---|
| `dev` | rank-010's `val`: 515 players, unchanged | model selection, stacker fit by player-grouped CV |
| `holdout` | the next **50 players per level** in rank-007 `order`, right after the dev players (500 players) | **one final evaluation only** |
| `train_v2` | all other players | fitting every model |

- Built by `src/split_v2.py` into `data/players_v2.csv` before anything trains. Its SHA-256 goes in
  `logs/trials/rank-012-split-v2-evalkit/notes.md`.
- Every split must keep: no player in two splits, no identical move sequence across splits (rank-010
  asserts).

## 3. What may be fitted on what

- **Per-game / per-move models, calibrators, temperature, class priors:** fitted on `train_v2` players only.
- **Stacker (question-level combiner):** fitted on `dev` only through player-grouped K-fold CV, or on
  `train_v2` out-of-fold predictions. The dev score of a stacker is always its out-of-fold score.
- **Holdout:** never used to fit or to choose anything. It is scored once, by the frozen pipeline,
  at the end ("final run"). A second run is allowed only if the first exposed a bug; both are recorded.
- **`best_model.pth` (rank-001) and anything derived from it** are never scored on dev or holdout: it
  trained on those players.
- **Test set:** unlabeled; inference only. The balanced decoder uses the assumption "40 questions per
  level per split" (S003).
- **External models (KataGo humanSL `b18c384nbt-humanv0`):** allowed by the rules; must be cited in the
  report. They never saw AI CUP labels.
- **Every dev evaluation is logged** (config, score) in the trial's notes, so selection bias stays
  visible. Dev is for comparing a handful of pre-planned variants, not for sweeping.

## 4. Test-like evaluation sets

- One question per player per draw, single colour, game count drawn from the test set's `num_games`
  distribution, games sampled from that player's same-colour games (as rank-007).
- **Balanced sets:** 40 players per level, drawn without replacement from the split's players
  (dev has 40–97 per level, holdout 50). R = 200 draws (players and games re-drawn each time);
  report the mean over draws, and an SE from a player-level bootstrap.
- **Canonical draw:** rank-007's own question for each player, used where a feature exists only for
  those games (rank-008 humanSL).

## 5. Decoding (fixed now)

- **Primary: balanced assignment** — maximize the summed expected score subject to exactly 40 answers
  per level (`scipy.optimize.linear_sum_assignment`), on the balanced 40-per-level sets. This is the rule
  the submission uses (S003).
- **Secondary, always reported next to it: expected-score argmax** (no balance assumption).
- Never report whichever of the two is higher as "the" score.

## 6. Success and stop rules

- **Success:** the primary holdout score from the final run is ≥ 0.7000, with the dev score next to it.
  A dev − holdout gap above 0.03 is flagged as overfitting in the report.
- **Ceiling probe:** with the first new model, plot score vs games per question (5, 10, 15, 20). A flat
  curve means the limit is the spread between players, not the number of moves.
- **Stop rule:** if, after the main levers (new colour-aware CNN, per-move model, humanSL stack), dev
  primary is below 0.65 and no remaining lever is producing more than +0.01, the leader reports the
  ceiling to the user with the numbers. Loosening this protocol to reach 0.70 is the overfitting the user
  ruled out.

## 7. Team rules (bind every agent)

- New trials are numbered from rank-012 upward, failed ones included (`logs/README.md` rules).
- Don't modify the existing rank-004 … rank-010 folders, or the already-modified tracked files
  (`README.md`, `logs/README.md`, `logs/submissions.csv`, `src/rank_aggregate.py`, `requirements*.txt`,
  `.gitignore`) unless the leader asks.
- No git commit or push without the user's OK; never to `main`.
- No memory writes. No leaderboard uploads (the user uploads).
- **PC GPU:** one user at a time, through `logs/team/gpu.lock` (see `logs/team/board.md`).
- **PC RAM:** about 8 GB free. No two heavy Python jobs at once. Check power/throttle state
  (`Get-CimInstance Win32_Battery`, `% Processor Performance`) before long runs (rank-008 lost hours to it).
- **Kaggle:** CLI is `uvx --with six kaggle`. Pilot on the PC before any Kaggle run longer than 1 h.
  T4 only (`machine_shape: NvidiaTeslaT4`). Weekly quota is about 30 GPU-hours — tell the leader before
  each push, with the expected hours.
- Python: `C:\Users\ttsh1\code\ai-cup\ai-cup-go\.venv\Scripts\python.exe -X utf8` (torch 2.6.0+cu124),
  run from `Task2_Project/`. Add `-I` when the script doesn't import from `src/` by path.

## Amendments

- **A1 (2026-11-09 ~09:30, before any model result).** **Fact (rank-016):** training v1.1 is identical to v1.0 except for `HD[n]`.
  - Per level, training has 65–87% HD0, 9–32% HD1 and 1–8% HD≥2.
  - HD≥2 games carry no handicap stones in the record; black simply moves first.
  - **Test has no HD≥2 game:** 7,720 HD0 and 2,280 HD1.

  **Change:** to keep §4 test-like, dev/holdout pools and draws exclude HD≥2 games.
  - New `core`/`full` = the old ones minus HD≥2 gids. They are subsets, so features already computed on the old pools stay valid.
  - Dev draw 0 = the rank-008 questions minus their HD≥2 games.

  **Not changed:** models may still train on HD≥2 games or drop them, and HD (0/1) is a legal input or stacker feature (it is known for test games).

  **Watch:** test's HD1 share (22.8%) is above the training share among HD≤1 games (about 18%). So an HD-share feature can be shifted on test. The balanced decoder absorbs a global shift, but report the stacker with and without HD features.
- **A2 (2026-11-09 ~10:00, before any full-model result; one pilot dev number existed).** The A1 pools leave some players with fewer than 5 eligible games, and dev 1D drops to 38 usable players. So §4's "40 per level" becomes "as many per level as the scarcest level allows":
  - dev: **38 per level** (380 questions); holdout: **46 per level** (460 questions);
  - only players with at least 5 core games are used.

  The balanced decoder still assigns exactly n/10 per level, which simulates the test's 40-per-level condition at a different n. Pools SHA-256 after A1: `ad83752b…d594d`.
- **A3 (2026-11-09 ~15:25; frozen after stacker dev eval #17 = cnn_v2 full + humanSL + hand, ord_tau dev-CV 0.6191 ± 0.0100, and BEFORE any result of permove full, rank-019 permove PC, engine or cnn run 2).** Purpose: stop the 0.70 chase from turning into dev tuning. Extends rank-017's pre-registration (its V1/V2/V3 selection rule and ablation list stay exactly as written).
  - **Sources of stage F and how each enters (no per-source variants on dev):**
    - cnn = cnn_v2, plus cnn_v2b if it lands. Per-game logp of the two runs is averaged, then renormalised: logsumexp over classes = 0.
    - permove = Kaggle full run, plus rank-019 PC if it lands. Same per-game average of each model's pre-registered `logp` output.
    - humanSL `feat` (as now).
    - engine `feat` (own 10 + opp 10), as an n_scored-weighted question mean, the same way humanSL enters.
    - hand (as now).
  - **Dev evaluations still allowed (each logged):**
    - (i) one progress read per arriving source: ord_tau dev-CV with that source added. It is never used to drop or re-form a source.
    - (ii) the stage-F set already pre-registered in rank-017: V1/V2/V3 dev-CV and calib->dev, plus its ablations.
    - Nothing else.
    - A source is left out only for a contract or bug failure, documented in its notes. Never for its dev score.
  - **Stage-F start:** when every source above has landed or definitively failed. The leader writes the cut-off on board.md before any stage-F number exists.
  - **Final fit, holdout and test:** the final fit is (c) dev + calib, per rank-017. The leader runs holdout once with `--final`, then writes the test candidate CSV. No upload.
  - **Stop rule, made concrete:**
    - The "main levers" of §6 are exactly the sources above.
    - Stage-F primary dev-CV < 0.65: the holdout run still happens once, then the leader reports the ceiling to the user with the per-level table and the games-per-question curve.
    - 0.65 ≤ dev < 0.70: reported as below target.
    - In both cases, a further lever needs a written pre-registration with an expected gain > +0.01, and costs exactly one dev eval.
  - **Kaggle quota (open risk, 15:25):** the CLI cannot read the real quota, and the agents count 2xT4 sessions differently (per session vs per GPU). cnn run 2's push is on hold until the remaining quota is known. Priority if quota is short: permove, then engine, then cnn run 2.
- **A4 (2026-11-09 ~17:00; stage-F cut-off, written before any stage-F number and before any permove-full, rank-019 or cnn_v2b result).** State at writing:
  - The best progress read is #21: cnn + humanSL + engine + hand, ord_tau dev-CV 0.6479 ± 0.0096.
  - cnn run 2 (cnn_v2b) is on hold because of the quota risk. It will be pushed when permove's Kaggle kernel ends, or earlier if the user confirms the quota.
  - **Stage F starts** when permove's Kaggle full run and rank-019 have each landed (contract-checked) or definitively failed. It runs the rank-017 set on {cnn_v2, humanSL, engine, permove (A3 average), hand}, with the variant chosen by rank-017's rule.
  - **cnn_v2b:** if it lands, it joins the chosen variant as cnn = A3 average of cnn_v2 and cnn_v2b, unconditionally. One dev-CV eval of that pipeline is logged as information.
    - The only exclusion is a bug check: cnn_v2b's own direct dev balanced must be ≥ 0.573 (cnn_v2 minus 2 SE).
    - If it fails or never lands, the pipeline stays without it.
  - **Order:** the final fit (c) and the leader's single holdout run happen after cnn_v2b has landed or definitively failed. No holdout run before that.
- **A5 (2026-11-09 ~18:55; before any stage-F number and before the permove Kaggle result).** New stage-F source, using the PC GPU while it is idle:
  - **Source: permove_opp** = the rank-019 model (frozen weights), run over the **opponent's** moves (the non-target colour) of every game in dev core, holdout core, the canonical calib pool and test.
  - **Rationale:** KGS pairs players of similar rank, so the opponent's moves are legitimate evidence present in every test record. engine already carries an opp block; humanSL and permove do not.
  - **Form:** per-game logp [N,10] from the same pre-registered "both" pipeline. The opponent's moves are scored as if made by the target, with no new calibrator. It enters the stacker as an extra logp source in the A3 logp form (centred mean + sd), with no variants.
  - **Inclusion:** unconditional, like every A3 source. One logged progress read (ord_tau dev-CV, stage-F sources + permove_opp) is information only.
  - **Timing:** stage F waits for it, at most until 21:30. If it is not contract-checked by then, stage F runs without it, and it is dropped for good.
- **A6 (2026-11-09 ~20:30; after stage-F V3 dev eval #23, which had 6 sources including permove_opp: 0.6726 ± 0.0091, and before any V1/V2/calib->dev stage-F result was read).** This is the A3 "further lever" path, used because dev sits in 0.65–0.70.
  - **Gate first, label-free transfer check** (`transfer_check.py` in this folder):
    - Spearman of question-level expected level, cnn_v2 own-move view vs permove_pc_opp: dev 0.973 (1,900 questions) vs test 0.970 (800 real test questions).
    - Mean/SD of E: cnn 4.48/1.77 dev vs 4.39/1.78 test; opp 4.45/0.94 vs 4.37/0.95.
    - The opponent signal relates to the own-move signal the same way on test as on dev, so it is not a dev-pool artefact. Gate PASSED.
  - **Lever 1, humansl_opp.** The humanSL recipe exactly (6 profiles, KataGo humanSL net, 1 visit, komi 7.5 / 0 for HD1), applied to up to 20 of the **opponent's** non-pass moves per game (per-gid seed, salted differently from the own-move draw). Same coverage: dev core, holdout core, canonical calib pool, test.
    - Enters as a separate source in the humanSL form (12 columns, n_scored-weighted question mean).
    - Expected gain > +0.01. humanSL was the best non-CNN contributor (+0.025 over cnn alone), and permove's opponent view added +0.024 over its own-move view. humanSL's opponent view is the one still missing.
    - Runs on Kaggle, in the slot cnn run 2 does not use.
  - **Lever 2, rank-015 (Kaggle 10×128) on opponent moves.** Frozen weights and the unchanged "both" calibrator, as in A5. It becomes a second member of permove_opp, combined with rank-019 by the A3 member average.
    - Expected gain about +0.01. rank-015's own-move model beats rank-019's by +0.041 alone, and rank-019's opponent view alone is 0.590.
    - Runs on the PC GPU (no quota).
  - **Not added:** an engine third window. Its games-per-question curve is unknown, so a gain > +0.01 cannot be argued.
  - **Inclusion:** unconditional, plus one logged progress read each. A lever that is not contract-checked by 01:30 (or by cnn_v2b's landing, whichever is later) is dropped for good.
  - **Stage F:** the rank-017 selection set (V1/V2/V3 dev-CV, calib->dev ×3, no-fit pool, ablations of the chosen variant) runs **once**, on the final source list. #23 and the V1 run already started are logged as progress reads only. The λ grid is unchanged.
  - **Success is unchanged:** holdout primary ≥ 0.70. A dev of 0.68–0.69 is to be read as "holdout likely below 0.70".
  - **A6 gate re-run with rank-015's opponent view (21:20; a fact, not a rule change).** Spearman(cnn E, opp E), first per dev draw (380 questions each), then test (800):
    - rank-019 opp: dev 0.970–0.977, test 0.970.
    - rank-015 opp: dev 0.976–0.980, test **0.973**, just below the dev range.
    - permove own (control): dev 0.978–0.983, test 0.981.
    - E mean/SD of rank-015 opp: 4.45/1.18 on dev, 4.33/1.18 on test.
    - **Reading:** the own-move view transfers exactly. The opponent views agree with cnn about 0.003–0.005 less on test than on dev.
    - That is small and not conclusive: the dev draws reuse the same 380 players, so their range understates the variation between populations.
    - It is consistent with the opponent evidence being slightly less informative on test, for example if dev/holdout opponents are more often train_v2 players whose style the models saw.
    - **Holdout cannot detect this** (same dataset as dev), so the final report must flag it as a test-transfer risk for the opponent sources.
- **A7 (2026-11-09 21:45; the user asked for today's 5 leaderboard submissions; written before any of them exists).**
  - **The five:** an ablation ladder of configs already scored on dev. All use ord_tau, fit (c) dev + calib, balanced decoding.
    1. cnn alone (no fit);
    2. cnn + humanSL + hand;
    3. + engine + permove (no opponent sources);
    4. full minus hand;
    5. full (#25 sources).
  - **Upload order:** #5 goes last, because the leaderboard keeps the last upload.
  - **Use of public scores:** recorded in `logs/submissions.csv`. They are a test-transfer diagnostic only, for the two flagged risks: the opponent sources (A6 gate) and the hand shift (rank-010 §9).
  - **Public scores change nothing in the pre-registered pipeline (A3–A6).** With 400 public questions, SE is about 0.02 per score, so rung-to-rung differences of about 0.03 are not decisive.
  - **Exception:** if a block's public rung is lower than the previous rung by more than 0.04 (about 2 SE), the leader reports it to the user as a possible transfer failure. The user decides about the final upload.
  - **Not touched:** holdout. The local-validation claim stays dev + the single holdout run.
- **A8 (2026-11-09 ~22:10; after the related-work scan the user asked for; before any result of it).**
  - **Scan, two read-only scouts:**
    - Closest prior art: Kuboki et al. 2025 (arXiv 2505.00279). KataGo humanSL at 10 levels plus loss features, then LightGBM. On Fox Go, with all sampled games from one player, it reports 58 / 61 / 63% exact accuracy at 5 / 10 / 15 games, which suggests we are near the known single-player ceiling.
    - Chen, Shih & Wu (ICLR 2025, Sinica): a Bradley-Terry strength score per (state, move). It overlaps our rank head; skipped.
    - Kaggle Finding Elo, 2nd place: tail and spread statistics of engine loss plus stacking.
    - Regan intrinsic ratings: needs evaluations of all candidate moves. Too costly; skipped.
    - Nothing public was found for AI CUP Go tasks.
  - **Rejected with reasons:**
    - More humanSL profiles: rank-008 found 12 profiles = 6.
    - Own-minus-opponent differences: a no-op for a linear stacker.
    - A GBM stacker: the parsimony pattern says V3 beats V1 by 0.05, so it is not worth a new selection degree of freedom.
  - **Lever adopted, source `spread`.** Question-level robust/tail statistics, computed only from per-move arrays that already exist (no GPU, no new model):
    - humanSL own moves (`logp_move` [N,20,6]), pooled over every scored move of the question:
      - median logP per profile (6);
      - share of moves best explained by each profile, i.e. argmax over the 6 profiles (6);
      - share of moves with logP < ln 0.01 per profile (6).
    - engine moves table (`engine_*_moves.npz`):
      - pooled p75 and p90 of point loss, own and opp separately (4);
      - SD across the question's games of per-game mean point loss, own and opp (2).
    - cnn_v2 per-game expected level: min and max over the question's games (2).
    - 26 features in all, standardised inside folds, entered as one source.
  - **Expected gain about +0.005 to +0.01.** Finding Elo's spread features were worth "a point or two". The middle levels plausibly differ more in blunder rate than in mean quality; that is an inference.
  - **Inclusion and deadline:** unconditional, with one progress read. Must be contract-checked before stage F starts, otherwise dropped.

## A9 — stage-F execution locks (2026-11-09 23:24, before stage F and before cnn_v2b lands)
- Final source list as in final_report.md §2. humansl_opp is dropped under A6: it never started, and the retry loop was reaped for low memory at ~23:20.
- **Ablations are descriptive only.** Fit (c) uses the full list even if a source (spread included) ablates negative. Selection among V1/V2/V3 follows rank-017's pre-registered rule on dev-CV only.
- **Memory.** Every stage-F step runs in the foreground, one Python process at a time, and each result is appended to dev_evals.tsv as soon as it finishes. Background shells are reaped when memory is low.
- **Order.** Freeze data/stack/final_<cfg>.npz, write the test candidate, and record both SHA-256s on the board before the leader runs `stacker.py holdout --model ... --final` once. Holdout output never touches the test candidate.
- After holdout: no lever. If holdout < 0.70, the report says "below target". A dev − holdout gap > 0.03 is flagged as overfitting.

## A10 — holdout deferred to a fixed trigger (2026-11-09 23:26, before cnn_v2b lands; no holdout seen)
- **Why.** Holdout is single-use and the competition runs until 2026-11-24 23:59 (uploads close). Scoring it tonight on a pipeline that is still planned to change would close the 0.70 goal for good. After that, every later change could be measured only on dev, which has already been read 34 times. Tomorrow's test file comes from fit (c), not from holdout, so deferring costs nothing.
- **Trigger (independent of any dev score).** The leader runs `stacker.py holdout --model ... --final` once, on whatever pipeline exists at the earlier of:
  - (a) within 24 h of the last named lever landing or being dropped;
  - (b) 2026-11-20 23:59.
  - It is scored once, pass or fail. "Score holdout when dev reaches 0.70" is explicitly NOT a trigger.
- **Named levers (the complete list; only the user can add to it):**
  - **L1 — engine analysis with more visits** (Kaggle). It runs only after a written pre-registration with a case for an expected gain > +0.01, fixed visits and positions, and one progress read. If it has not started by 2026-11-12 23:59, it is dropped.
  - **L2 — a model of the target's level trained on the opponent's moves: NOT named.** No case for new information was made: the stacker already maps the opponent's level to the target's, and engine own/opp losses already describe the game's trajectory.
- **Tonight (replaces the stage-F timing in A4/A9; A9's other locks stay).** After cnn_v2b's A4 check:
  1. One V3 ord_tau dev-CV progress read on the full list. A3 allows one per source; cnn_v2b is the new source.
  2. V3 fit (c) on dev + calib.
  3. Freeze it, write the test candidate, and put both SHA-256s on the board.
  - V3 is not a new choice: it won every head-to-head.
  - The stage-F selection set (V1/V2/V3 dev-CV, calib→dev, no-fit pool, ablations) runs once on the final list, just before the holdout trigger.
- **Unchanged.** No lever after holdout. Holdout < 0.70 means "below target", and a dev − holdout gap > 0.03 is flagged. The user can reverse A10 with one word, in which case holdout is scored tonight under A9.

## A11 — L1 gate: a calib-only visits pilot (2026-11-09 23:32, before any 8-visit number exists)
- **Why a pilot.** A10 requires a written case for an expected gain > +0.01 before L1 spends Kaggle quota (about 16 GPU-h at 8 visits over the current 4.0M positions). A leader check on existing calib numbers (calib is the stacker's training split, never dev or holdout) gives game-level Spearman with level as follows:
  - own_logprior_mean +0.531: the raw policy, which is unchanged by visits.
  - own_frac_gt3 −0.379, own_loss_median −0.372, own_loss_mean −0.355: the value-based losses, which search can sharpen.
  - own_wrloss_mean −0.082: 1-visit winrates saturate.
- **Pilot.** Calib games only, stratified by level (equal games per level, fixed seed 0, chosen before running). The same net, windows and turns as rank-018. maxVisits = 8. Each game is scored at 1 visit (the existing run) and at 8 visits, on identical moves.
  - Size: n_games = min(300, the number that fits 30 min at the throughput measured on the first 20 games). Fixed before any 8-visit correlation is computed.
  - PC GPU (GTX 1660 Ti) under the gpu.lock. Foreground commands under 9 min each, one process at a time.
- **Metric.** The mean, over own_loss_mean, own_loss_median and own_frac_gt3, of |Spearman(level, feature)| at 8 visits minus the same at 1 visit, per game. Paired bootstrap over players, 2000 resamples.
- **Rule (one shot; no other visit count, feature or subset).**
  - The case is MADE iff Δ ≥ +0.05 and the bootstrap 5th percentile ≥ +0.02.
  - Otherwise L1 is DROPPED, and the A10(a) trigger runs holdout within 24 h. The stage-F selection set runs once before it.
- **If the case is made,** L1 still needs the user's OK on Kaggle quota before any push. Its full pre-registration (visits, windows, sources, one progress read) is written then.

## A12 — L1 pre-registration (2026-11-10 00:04, after the A11 pilot and before any 8-visit dev/holdout/test number)
- **A11 outcome.** The case is MADE: Δ +0.0757, p5 +0.0273, on 300 calib games.
  - The leader reran analyze.py independently and got identical numbers.
  - All pilot gids are in calib_pool (0 overlap with dev or holdout), and the turns are identical to the 1-visit run.
  - It is one draw of 300 games; the stacker gain is unknown.
- **L1 run.** The rank-018 engine kernel with maxVisits = 8 as the only change: same net (SHA-checked), the same windows()/turns, komi, rules and all four splits (dev, holdout, calib, test, about 4.0M positions). Outputs go to data/engine8/engine8_{split}.npz with rank-018's feature schema.
  - Window shrinking is disabled; the speed guard aborts instead of shrinking.
  - The work is split into two kernels (calib+dev, holdout+test), about 4 h wall each on 2×T4, about 16 GPU-h in total. They run in parallel if both slots are free, otherwise one after the other.
- **Contract check before use.**
  - Coverage of every needed gid, finite features, the rank-018 gate signs, and test/dev/calib mean-loss agreement as in rank-018.
  - On the 300 pilot games, the Kaggle 8-visit features match the PC pilot within search noise (loss-mean correlation ≥ 0.95).
- **Entry.** engine8 REPLACES engine (no double counting), in the same form (question mean of feat[20]). Inclusion is unconditional once it is contract-checked. One V3 dev-CV progress read.
- **Gate.** Push only after the user's OK on Kaggle quota, as promised to the user in A11. If Kaggle refuses for quota or L1 has not started by 2026-11-12 23:59, L1 is dropped.
- **After L1 lands or is dropped (A10a, within 24 h).** The stage-F selection set runs once on the final list, then fit (c), freeze, the test candidate with its SHAs, and holdout once.
- **A12 gate revised (2026-11-10 00:10).** The user's standing grant ("freely use GPU on this PC and Kaggle GPU") covers L1. The quota OK that the leader asked for is replaced by a hard stop: Kaggle enforces the quota, and the kernels save progressive shards.
  - The dataset is uploaded now, as a private Kaggle dataset like every earlier one.
  - Kernel A is pushed when a batch slot frees (after cnn_v2b), and kernel B when the second slot frees.
  - If Kaggle refuses for quota, or a kernel is killed, L1 uses only complete splits or is dropped. A partial split is never used.
  - The user can stop L1 at any time.
- **A12 addendum (2026-11-10 00:52, before any engine8 output exists).** "engine8 REPLACES engine" also covers the spread source's engine member. spread is computed from engine8_{split}_moves.npz instead of the 1-visit moves file, so no 1-visit engine signal remains in the L1 pipeline. The engine agent produces engine8_{split}_moves.npz in rank-018's schema.

## A13 — audit follow-ups (2026-11-10 01:21, after leak_audit.md and before any engine8 or cnn_v2b output)
Source: an independent read-only audit (leak_audit.md). It found no leak that inflates dev or holdout. One minor FAIL: holdout 6D player 29170afa shares 40–79-move openings with two train_v2 6D players (no whole game is shared; estimated effect ≤ 0.002). This is reported as a caveat; holdout membership is NOT changed.

Added before the holdout run:
1. **engine8 cross-kernel check.** Dev comes from kernel A, holdout and test from kernel B. Before freezing, the checker computes a label-free per-feature standardised mean difference between dev and holdout for every engine8 feature, and the same for the 1-visit engine.
   - FAIL if any engine8 feature's |SMD| exceeds the 1-visit value for that feature by more than 0.05.
   - FAIL if any split's visits ≠ 8; visit counts are never mixed across splits.
   - On FAIL, L1 is dropped and the 1-visit engine stays.
2. **Freeze after holdout files exist.** Freeze only once every holdout source file exists. stacker.py's verify_files must RAISE, not warn, on a missing or changed holdout file at freeze or at --final. This is a code fix to make before the freeze.
3. **cnn_v2b epoch.** Report whether cnn_v2b's best epoch is its last. Its ival includes the calib players, and a non-last pick is noted as a calib in-sample caveat. It does not change the A4 bar.
4. **Stage-F reporting.** The stage-F selection set reports V1/V2/V3 dev-CV and calib→dev side by side with the chosen variant. The report gives about 37 dev reads in total, with the after-the-fact choices listed (audit item 7).

## A13.1 scope addendum (2026-11-10 05:2x, before any kernel B output exists)
- spread8 also reads kernel-B engine moves on holdout, so cross-kernel drift could enter through spread8's engine-derived columns as well as through engine8_{split}.npz. The A13.1 rule therefore also covers the moves file.
  - Per game, compute the means of ploss, wrloss, logp and top1 from engine8_{split}_moves.npz, separately for own and opp moves (8 per-game features).
  - Compute the same 8 from the 1-visit engine_{split}_moves.npz.
  - Compute |SMD| between dev and holdout for each feature, at 8 visits and at 1 visit. Label-free; pools only.
  - FAIL if any engine8 |SMD| exceeds the 1-visit value for the same feature by more than 0.05. This is the same threshold as A13.1.
- On FAIL (feat or moves), L1 is dropped as a whole. The 1-visit engine and 1-visit spread stay, and the final list is final_a10's.
- The one A12 progress read (#28) is done. No further engine8 dev read is run; the next dev reads are the stage-F selection set (once).
