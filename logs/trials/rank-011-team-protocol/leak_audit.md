# rank-011: independent leak and overfitting audit (2026-11-10)

- **Auditor:** a separate agent that did not build the pipeline. Read-only: this file is the only one written. No Kaggle, git or network.
- **State audited:** as of board line 00:52. engine8 kernel A is running; cnn_v2b and engine8 have not landed; holdout has not been run.
- **Method:**
  - Code read: `src/evalkit.py`, `src/stacker.py`, `src/split_v2.py`, `src/cnn_v2/train.py`, `src/permove/{data,train,calib}.py` and the four feature modules.
  - Logs and notes.
  - Four independent read-only scripts on the data, `audit1.py`–`audit4.py` in the session scratchpad (`C:\Users\ttsh1\AppData\Local\Temp\claude\fa0709005029ac2c\a45cc350-5d65-4f3b-a869-f0f5f455e505\scratchpad\`). Their outputs are quoted below.

## Verdicts

| # | Check | Verdict | Key evidence |
|---|---|---|---|
| 1 | Player disjointness: train_v2 / calib / dev / holdout (by ID; see 8a) | **PASS** | 8,007 unique ids: 6,992 / 515 / 500; calib's 400 are all train_v2; dev = rank-010 val exactly |
| 2 | Game disjointness, test included | **PASS** | 0 whole games shared across splits or with test (exact); 0 vs train_v2 under all 8 board symmetries |
| 3a | cnn_v2 training set | **PASS** | saved `train_gids.npy` = my recomputed set (665,715 games, 6,239 players); 0 calib, dev or holdout |
| 3b | rank-015 / rank-019 training sets | **PASS (indirect)** | no gid list saved, but recomputed counts equal the logged guard exactly |
| 3c | cnn_v2b | **CANNOT VERIFY** | not landed. Push asserts run-1's gid set (SHA 736c0a46 = run-1 `train_gids.npy`), no warm start |
| 4a | Feature code is label-free | **PASS** | no level/label read in humansl_feats, engine_feats, handfeat, spreadfeat |
| 4b | "External humanSL net never saw these games' ranks" | **CANNOT VERIFY** | its corpus is external; any effect would hit all splits equally |
| 5 | Stacker CV hygiene | **PASS** (one pre-registered caveat) | player folds asserted; standardiser and λ inner CV nested in the outer fold; calib→dev fits calib only; no per-split centring |
| 6 | Holdout untouched | **PASS** after the split; pre-split caveat | no holdout metric anywhere in logs/ or data/stack; only coverage checks and label-free means |
| 7 | Overfitting to dev | **PASS** (caveat: adaptive reuse, not blocking) | ~37 dev reads; 3 after-the-fact moves, none marginal |
| 8a | Duplicate entity across split | **FAIL** (minor, ≤ 0.002) | holdout 29170afa ≈ train_v2 388a7baa + 3a78f39b (shared openings, incl. rotated and reflected) |
| 8b | Count assumption in the balanced decoder | **CANNOT VERIFY** (test only) | test README states no 40-per-level balance |
| 8c | Opponent views (opponents may be train players) | **CANNOT VERIFY** (test only) | no opponent ids in the data |
| 8d | engine8 split across kernels | **CANNOT VERIFY** (not landed; open risk) | A = calib + dev, B = holdout + test |

## Evidence

**1. Players** (`audit1.py`)
- SHA-256 values match the notes: players_v2 `d700699b…eb867`, pools_v2 `ad83752b…d594d`, calib_pool `e4bf4c36…ffb1f6`, calib_players `53c1852d…411c`.
- `player_id` is unique, each player is in one split, and no player has games in two levels.
- rank-010 split × v2 split: val→dev 515, train→holdout 500, train→train_v2 6,992. Levels are identical in both files.
- Calib pool: 400 players, all train_v2, 40 per level. Its player set equals `calib_players.csv`.
- Pool ownership: every dev and holdout pool gid (52,748 / 44,062 full) is owned by its row's player. The same holds for every calib-pool gid.
- Code guard: `evalkit.assert_no_leak` (evalkit.py:170), keyed by player id.

**2. Games** (`audit1.py`, `audit4.py`)
- Full sequence, both h64 and my own blake2b hash: 0 duplicates among the 1M training games, 0 cross-split, 0 test games equal to a training game, 0 duplicates inside test.
- Symmetry check, added because cnn trains with 8-symmetry augmentation. Each other split is compared against train_v2, the only set any model trains on game by game. Method: hash the first 40 moves under each of the 8 board transforms, then confirm every hit by exact comparison.
  - 0 whole games are shared between train_v2 and calib, dev, holdout or test under any symmetry.
  - Test has 0 prefix hits at all.
  - Shared openings of ≥ 40 moves (different games): calib 8, dev 4, holdout 65 (see 8).
- Not checked: near-duplicates other than shared prefixes, such as the same game with a few moves changed.

**3. Base models**
- **cnn_v2 run 1**
  - Training set: `data/preds/cnn_v2/run/train_gids.npy` = 665,715 unique gids, all train_v2 non-calib. It equals my recomputed set {train_v2, HD ≤ 1, not ival}.
  - ival: 723 players, including all 400 calib players and 0 dev or holdout players.
  - Guards: `cnn_v2/train.py:38–57` checks player and h64 overlap against dev + holdout. Lines 112–136 assert the calib players are absent. The logged lines (`full_train.log:3–8`) match.
  - The guard trusts the players_v2.csv inside the Kaggle dataset; the saved gid set confirms it here. Its h64 test sees exact orientation only, which my symmetry check covers.
  - ival (which contains calib) picks the checkpoint, but best = last (epoch 12, `full_train.log:189–190`), so there is no selection effect.
- **rank-015 and rank-019**
  - Training set: `permove/data.py:85–99` builds train = train_v2 ∧ HD ≤ 1 ∧ not calib. The guard `permove/train.py:39–62` intersects it with the dev, holdout and calib players.
  - No gid list was saved. My recomputation gives exactly the logged counts: 698,408 games / 6,559 players, and calib 76,047 / 400 (`kaggle_train.log:4`, rank-019 `train.log:4`).
  - Checkpoint rule (calib rank CE): it chose the final model both times (`choice.json`), so there is no selection effect. Neither model was warm-started.
- **permove "both" calibrator.** It has 12 parameters (a, c, b[10]) fitted on calib labels (`permove/calib.py:1–15`, `permove_calibration.json`), and it is reused unchanged for the opponent views. This was pre-registered as a caveat in the rank-017 notes.
- **best_model.pth** (rank-001) is referenced only in `preprocess.py check` and `rank_logits.py`. No stacker source is derived from it.

**4. Features**
- humanSL `load_jobs` reads only gid, colour and HD.
- engine `windows()` is seeded by (gid, source), and komi comes from HD.
- hand and spread are computed from moves and from per-move arrays that already exist.
- The engine net (kata1-b18) is trained on self-play only. The humanSL net (b18c384nbt-humanv0) learned from human games with ranks, and its corpus cannot be checked here.

**5. Stacker** (`src/stacker.py`)
- Outer folds: `evalkit.player_folds` (evalkit.py:194), with a per-fold `assert_no_leak` and a disjointness assert (stacker.py:531).
- Each fold job fits on its training rows only (500–503). `fit_full` (454–464) calls `choose_lambda` (433–452), an inner player-grouped 3-fold CV on those rows only. The standardiser is fitted on inner- and outer-training rows. So λ and the normalisation are nested inside the outer fold.
- `calib2dev` fits on calib only and asserts calib ∩ dev = ∅ (606–616). `final` asserts no holdout player (652).
- Holdout is reachable only through `holdout_run` with `--final` (755–758) or evalkit with `final=True` (392–396).
- Transductive use is all label-free, so it is unlabelled-statistics use, not a label leak. There is no per-split centring (lp is centred per question across classes). The test-vs-dev z-shift (749) is print-only. The test decoder is a joint assignment over each split's 400 questions with an assumed 40 per level (739). The A6 gate used test feature distributions only.
- In (b) calib→dev and (c) dev + calib, the calib rows' permove and permove_opp features are in-sample for the 12-parameter calibrator. Dev-CV is unaffected, and holdout will measure the effect.

**6. Holdout**
- A grep of logs/ and data/stack for holdout next to acc / nll / ce / rho / spearman / bal / exp / score finds only "written, not scored" and coverage lines.
- `dev_evals.tsv` has 26 rows, all on dev. data/stack holds no holdout file.
- The engine gate printed holdout mean point loss (2.47 / 2.46), which is label-free.
- **Pre-split caveat.** Before the split existed, some pipeline choices were made on data that contained holdout players:
  - rank-010 §6 ran a 5-fold CV of the hand features on all 5,141 rank-007 questions, which include all 500 holdout players.
  - rank-003, rank-005 and rank-009 chose the aggregation, history and TTA on 2,000 questions from rank-001's game-split val, which very likely included holdout players' games.
  - The pipeline inherits those choices: meanlogp, TTA, and the hand features. This is a mild selection effect, with no fitted parameter.

**7. Dev reuse**
- **Counts.**
  - `dev_evals.tsv`: 26 rows, including 3 "direct" rows that repeat the cnn and permove pilot reads.
  - Model reads: cnn 4, plus curves; permove 5 rows × 3 variants (gen / disc / both, with "both" pre-registered); humanSL 2.
  - final_report §5's "34" equals 26 + 4 + 5 + 2 = 37 minus those 3 repeated rows. The report doesn't show the arithmetic.
  - Not counted there: `transfer_check.py` prints rho(label, ·) on dev, and `check_outputs` prints per-level per-game dev accuracy.

| time (11-09) | event |
|---|---|
| 10:40 | rank-017 pre-registration: V1 lr_tau primary; choose among V1 / V2 / V3 by dev-CV at the final stage |
| 11:09 | #6 pilot: V3 0.4955 vs V1 0.4732 (#1). The pre-registered V1 ablations and pool_tau still ran (#7, #11, #13–#15); from #16 on, V3 is the only fitted variant except #24 |
| 15:06 / 15:25 | #17 0.6191, then A3 freezes the source list (#18 calib→dev comes at 15:31, after A3) |
| 18:51 / 20:00 | A5 (permove_opp) registered before #22 |
| 20:09 | #23, the planned stage-F V3: 0.6726 (< 0.70) |
| 20:14 board / "~20:30" protocol | A6 relabels #23 and V1 as progress reads and adds 2 opponent levers |
| 20:16 | #24 V1 0.6219 |
| ~22:05 / 22:07 / 22:09–22:12 | A8 on the board, `spreadfeat.py` saved, #26 run: no spread number before A8 |
| 23:26 | A10 locks V3 for fit (c) ("won every head-to-head") and defers holdout |
| 23:32 / 23:33–00:03 / 00:04 | A11, the calib pilot, A12 |

- **After-the-fact moves:**
  - (i) V3 was adopted from pilot reads and locked by A10 before the pre-registered selection set ran.
  - (ii) #23 and #24 were relabelled after #23 came in below 0.70. A6 says "before any V1 result was read". The protocol dates it ~20:30, after #24 (20:16), but the board's contemporaneous entry at 20:14 comes before #24 and supports the claim.
  - (iii) The lever direction (more opponent views) was chosen after #23's gain.
- **Why this doesn't block:** no choice was marginal (V3 − V1 ≈ +0.05); every source went in unconditionally (spread kept at −0.001); A3 allows a pre-registered lever while 0.65 ≤ dev < 0.70. Likely optimism ≤ 0.01, inside the 0.03 flag.
- **Limit of this check:** the timestamps are self-reported. Without git I can't prove the amendment texts weren't edited later.
- **A11.** The labels of 300 calib games decided whether engine8 replaces engine, which is a label-free source. No parameter was fitted. Dev-CV, calib→dev (scored on dev) and holdout all score other players, and fit (c) fits on calib labels anyway. This is a mild selection effect, not a leak into calib-based fits. The leader's earlier look at calib Spearman values is the same kind of effect.

**8. Other**
- **Duplicate entity across holdout and train (8a).** The holdout 6D player `29170afa…` has 61 prefix matches (holdout game × orientation) of 40–79 identical moves with the train_v2 6D players `388a7baa…` (39) and `3a78f39b…` (22). 44 of them match only after rotation or reflection, and no whole game is shared. Most likely one bot or person behind several IDs. The base models trained on its twins.
  - Impact: at most 1 of the 46 6D questions per holdout draw, about 0.002.
  - Also found, small: calib `f44d09` (4D) shares a 60-move opening with train `674b51` (5D).
- **Count assumption in balanced decoding.** Dev and holdout draws hold exactly n/10 per level, and the decoder is told those counts, which are derived from the labels.
  - The test README states no balance, and S003's +0.011 public gain was within noise.
  - On dev, knowing the counts is worth balanced − expscore = +0.0127 for cnn alone (#19) and +0.0022 for the full stack (#25).
  - If a test split is unbalanced, forcing balance can cost more than that. This is a test-only risk.
- **Opponent views.** Opponent identities are unknown. rank-004 showed that test players are not training players, but it says nothing about opponents. Dev and holdout come from one population, so holdout can't show a dev→test difference here (A6 gate, rank-015 opp: test 0.973 vs dev 0.976–0.980).
- **engine8 is split across kernels.** A = calib + dev and B = holdout + test (`kaggle/engine8/build.py:137`).
  - A difference in B's run would land only on holdout and test, out of dev-CV's sight.
  - `engine8_check.py:109` only requires the cross-split mean loss to agree within 6%. For scale, the 1-visit dev vs holdout means differ by about 1%.
  - `freeze_files` records holdout SHAs only if the file exists at freeze. `verify_files` then only warns (stacker.py:721).

## Top 3 risks to the holdout score

Holdout is drawn iid with dev, so these are ranked by what can move holdout relative to dev.
1. **Adaptive dev reuse.** About 37 reads, on 380 questions per draw from the same 515 players. V3 and the lever direction were chosen after dev results.
   - Expected effect: holdout about 0.005–0.01 below dev-CV. Fit (c), with about twice the players, may offset part of it.
   - Keep the 0.03 flag. Run the stage-F selection set once, and report V1 / V2 / V3 next to the chosen variant.
2. **Unfrozen pipeline, and engine8 split by kernel.** cnn_v2b and engine8 each enter on one progress read, and engine8's holdout and test come from a different kernel than dev.
   - A failure in kernel B (abort, partial shard, speed path) would make a spurious dev − holdout gap.
   - Before holdout:
     - per-feature dev-vs-holdout standardised mean differences on every engine8 feature, label-free;
     - equal 1-vs-8-visit correlation for dev and holdout;
     - never mix visit counts across splits;
     - freeze only after the holdout files exist, and make `verify_files` raise for holdout instead of warning.
3. **Calib labels inside fit (c)'s training rows.** The calib permove and permove_opp features are in-sample for the 12-parameter calibrator. cnn_v2b's 20-epoch run picks its epoch on an ival that holds all 400 calib players.
   - The stacker may overweight the permove sources in a way dev-CV can't see.
   - Expected to be small. Report calib→dev next to dev-CV, and check that cnn_v2b's best epoch is its last.
- Minor: the duplicate entity 29170afa, at most 0.002.

## Risks holdout cannot detect (test transfer only)
- The 40-per-level-per-split assumption on test is unverified.
- Opponent-view sources: opponent overlap with train_v2 may differ on test.
- The public − dev offset is −0.035 from t2 on (−0.052 for cnn alone) and is unexplained.
- The humanSL net's corpus is unknown.
