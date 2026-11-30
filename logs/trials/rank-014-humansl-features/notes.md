# rank-014: KataGo humanSL per-game features for the stacker

- **Date:** 2026-11-09. **Owner:** humansl. Nothing trained, nothing uploaded to a leaderboard.
- **Goal:** per-game humanSL features, one recipe, for test (10,000 games), dev core and holdout core pools, and the calib pool.
- **Pools:** `data/pools_v2.csv` SHA-256 `ad83752b9318bb95c76b4026f756b3da6ef014244e48341c26ca2bb7d8dd594d` (A1, HD>=2 dropped). `data/humansl/calib_pool.csv` SHA-256 `e4bf4c366b29af5795e9e50669ceea54af4442484b1145b120e1d69e3affb1f6`.

## Recipe (identical for every split)

- Code: `src/humansl_feats.py` (generalised from rank-008 `humansl_logp.py`). Config: `ext/katago/humansl_analysis_v2.cfg` (PC) or the equivalent CUDA config inside `kaggle/humansl_run/run.py`.
- KataGo v1.18.1, humanSL net `b18c384nbt-humanv0.bin.gz` as the only model, 1 visit = one raw evaluation, `ignorePreRootHistory = false`, `rootNumSymmetriesToSample = 1`, `nnRandomize = true`.
- **Profiles (6):** `rank_15k, rank_8k, rank_2k, rank_2d, rank_4d, rank_6d` = rank-008's "every other profile" set of the 12 (rank-008: 6 profiles scored 0.514 vs 0.508 for 12).
- **Moves:** up to 20 non-pass moves of the target colour per game, sampled without replacement with `default_rng([seed 0, source id, gid, role])`, so reruns and shards give identical turns. Games with fewer than 20 own moves use all of them (none of the scored games did: n_scored = 20 everywhere).
- **Opponent moves:** not scored. The ablation was skipped (no spare GPU budget under the throttling; `--role opp` exists in the code if wanted later).
- **Rules:** chinese. **Komi by HD tag:** 7.5 for HD[0]; **0.0 for HD[1]** (assumption: HD[1] is a no-komi game; datav11 found HD[1] games colour-balanced, black first, no stones, but the data never states komi). HD>=2 (train only, no handicap stones in the SGF, wrong position) get komi 0.0 and are flagged by the saved `hd` array; the A1 pools already drop them. Test has only HD 0 (7,720) and HD 1 (2,280).
- Coordinates as in rank-008 (policy index = y*19+x, GTP columns skip I); played move is the top move 50-57% of the time, so the mapping is right.
- **Output per split** `data/humansl/humansl_<split>.npz`: `gid` int64 [N], `feat` float32 [N,14], `feat_names`, `profiles`, `hd` int16 [N], and the raw per-move arrays `logp_move` [N,20,6], `top1` [N,20,6], `turns` [N,20] (-1 = unused slot).
  - **feat (F = 14):** 0-5 mean log P(played move) per profile; 6-11 top-move match rate per profile; 12 `n_scored` (moves scored); 13 `n_own_total` (the player's non-pass moves in that game).
  - **No `logp` [N,10]:** KGS-scale presets don't map to the 10 AI CUP levels in a principled way (rank-008: best-fitting profile is 3-5 ranks below the label). The stacker uses `feat`.
- Safety features kept/added: KataGo restart every chunk, resumable partial files, interleaved (random fixed) order, reader-thread exception and a 300 s stall timeout that fail the run instead of hanging.

## Timeline

1. **PC attempt, 08:23-08:49.** Test run on the PC GPU under the lock: chunk 1 ran 230 evals/s, then 57-68 evals/s. Cause: the PC was power-throttled again (CPU `% Processor Performance` 31%, battery "discharging", same as rank-008). Stopped after 4 of 40 chunks (6,000 of 60,000 queries) and reported to the leader.
   - Throttle checks before the run: performance 167% (fine); during: 31%. Not fixed by me (user must check the charger).
2. **Kaggle probe** `aicup2026-go-humansl-probe` (dataset `aicup2026-go-humansl-data`), about 0.05 GPU-h. The Kaggle VM has **two T4s**. KataGo v1.18.1 `cuda12.8-cudnn9.8.0-linux-x64` works against the pip-wheel CUDA/cuDNN libs (`LD_LIBRARY_PATH` set to `site-packages/nvidia/*/lib`), net SHA-256 `637746e4...`.
   - Speed per T4: 469 / 532 / 554 evals/s for (64 threads, batch 64, 1 NN thread) / (96, 48, 2) / (128, 64, 2). Chosen: 128 threads, batch 64, 2 NN server threads, `cudaUseFP16`, `cudaUseNHWC`.
   - Agreement with the PC outputs on the same 1,000 (game, profile) queries (20,000 evals, taken from the PC partial file): mean log P ours -1.6482 vs PC -1.6479, mean |dlogp| 0.104, p95 0.40, top-move-flag agreement 97.1%. The spread is random symmetry plus FP16, not a bias.
3. **Full run** `aicup2026-go-humansl-run` (dataset `aicup2026-go-humansl-rundata`): 2 shards (every 2nd game) on the 2 T4s, each doing test, dev core, holdout core in turn. Two failed pushes before it (v1: `GameStore` used the wrong data dir, 2 min; v2: NaN `core` lists in the new pools, failed at dataset build) cost almost no GPU. Version 3 ran **80 min wall = 2.7 GPU-h**, about 525 evals/s per T4 (about 1,050 combined), 0 errors, 0 warnings, 0 non-finite values. The 10% of test the PC had scored was recomputed, so one backend covers everything.
   - Merged by `kaggle/humansl/merge_shards.py` into `data/humansl/humansl_{test,dev,holdout}.npz`.

## Results

| split | games | gids covered | notes |
|---|---|---|---|
| test | 10,000 | all of `test_games.csv` | HD 0/1 = 7,720 / 2,280 |
| dev core | 14,091 | all `core` gids of the 515 dev players (A1 pools) | HD 0/1 = 11,497 / 2,594 |
| holdout core | 13,471 | all `core` gids of the 500 holdout players | HD 0/1 = 10,864 / 2,607. **Not scored by me** (protocol §3). |

- Sanity (test): top-move match per profile 52.4 / 54.1 / 56.9 / 55.0 / 52.3 / 50.5% (15k, 8k, 2k, 2d, 4d, 6d), mean log P -1.685 / -1.600 / -1.475 / -1.583 / -1.758 / -1.901. Dev and holdout agree within 0.01. No NaN. Matches rank-008's 47-57% and its profile ordering (best at 2k).
- Evals: test 1.2M, dev core 1.69M, holdout core 1.62M (total 4.5M).

## Dev signal check (the only dev scoring I did)

- **Setup:** `dev_cv.py`. Questions from evalkit's cached dev draws (pool core, pools SHA `ad83752b9318`, draws seed 0; the first R=50 of 200 draws, 380 questions each = 38 per level, mean 12.4 games). Question features = mean of the games' `feat[:12]`. Standardised multinomial LR, **player-grouped 5-fold CV** (`ek.player_folds('dev', 5, 0)`): fitted on questions of the other folds' players (all 50 draws), predicted the held-out fold, then `ek.evaluate_questions`. Primary = balanced decoder.
- **Config 1 (C = 1.0):** balanced **0.5478 +/- 0.0104** (draw 0: 0.5428); expscore 0.5472; argmax 0.5387; exact 0.393.
  - Per level (balanced): D 0.769, C 0.598, B 0.499, A 0.475, 1D 0.457, 2D 0.419, 3D 0.456, 4D 0.480, 5D 0.571, 6D 0.755.
- **Config 2 (C = 0.1):** balanced 0.5425 +/- 0.0104 (draw 0: 0.5624); expscore 0.5436; argmax 0.5296.
- No tuning beyond these two logged runs. Config 1 is the headline.
- **Comparison with rank-008 (0.508):** not the same set. rank-008 scored 400 questions with 12 profiles at 9.9-12.5 games (40 per level, 5-fold CV over 400 questions, argmax decoder), while this uses 380 questions per draw, pool of up to 30 same-colour games, 50 draws, and the balanced decoder. The balanced-vs-argmax gap here is 0.009, so the +0.04 is not a decoder artefact, but the training set per fold is also larger (many draws of ~300 players' questions) which rank-008's learning-curve diagnostic says matters little. Read it as "humanSL alone is about 0.54-0.55 on the team's dev draws", still far from 0.70.
- The weak spot is the middle (B to 4D at 0.42-0.50), the squeezed dan scale seen in rank-008.

## Not done / open

- Opponent-move ablation: skipped.
- **Calib run** (`data/humansl/humansl_calib.npz`, 11,490 games of 400 players, about 1.4M evals, about 0.3 h on 2 T4s): the pool is built and frozen (`calib_pool.csv`); dataset `aicup2026-go-humansl-calibdata` and kernel dir `kaggle/humansl_calib/` are ready. Kaggle allows 2 concurrent GPU sessions (cnn until about 14:15, permove ~9 h), so `push_calib_retry.sh` retries the push every 5 min. Merge with `merge_shards.py <dir> calib`.
- The Kaggle usage of this trial: probe about 0.05 GPU-h, full run 2.7 GPU-h, plus failed starts of 2 min each.

## Files

- `src/humansl_feats.py`, `ext/katago/humansl_analysis_v2.cfg`, `kaggle/humansl/{probe.py,push.py,build_calib.py,merge_shards.py}`, `kaggle/humansl_run/`, `kaggle/humansl_calib/`.
- `logs/trials/rank-014-humansl-features/`: `dev_cv.py`, `drive.sh` + `wait_then_drive.sh` (PC session driver, stopped), `push_calib_retry.sh`.
- `data/humansl/`: the npz files above, `calib_pool.csv`, `probe_ref.npz`, `humansl_test.partial.npz` (the abandoned PC run, superseded).

## Calib run (done 2026-11-09 14:01)

- Kernel `aicup2026-go-humansl-calib` pushed 13:32 (Kaggle slot freed), finished 14:01: about 29 min wall = 0.5 GPU-h on 2 T4s, about 500 evals/s per T4, 0 errors. 11,490 games / 400 players, all covered, no NaN. `data/humansl/humansl_calib.npz` has the same keys and recipe as the other splits; `calib_pool.csv` (SHA-256 e4bf4c36...fb1f6) is unchanged.
- Total Kaggle use of rank-014: probe about 0.05 GPU-h + full run 2.7 + calib 0.5 = about 3.3 GPU-h.

## Lever 1: opponent-move run (A6), 2026-11-09 evening

- Recipe: identical to the own-move run (`src/humansl_feats.py --role opp`): 6 profiles, up to 20 non-pass moves of the NON-target colour, per-gid seed `default_rng([0, source id, gid, 1])` (own moves use salt 0 in the last slot), komi 7.5 / 0.0 for HD1. Offline check on 300 test and 300 dev games: every opp turn has the opposite parity from the target colour, no passes, zero overlap with the own-move turns. `feat` layout is unchanged; column 13 `n_own_total` is then the opponent's non-pass move count. Outputs `data/humansl/humansl_opp_{dev,holdout,test,calib}.npz` (merge with `merge_shards.py <dir> dev_opp holdout_opp calib_opp test_opp`).
- Kernel `aicup2026-go-humansl-opp` (dir `kaggle/humansl_opp/`), order dev, holdout, calib, test; about 5.9M evals = about 1.6 h on 2 T4s.
- **Bug (mine):** the metadata of the first push was made with a text replace of `humansl-run` -> `humansl-opp`, which also rewrote the dataset id `aicup2026-go-humansl-rundata` into `...-humansl-oppdata`. Kaggle dropped the invalid source with a warning, and the pushed v1 had only calibdata. The v1 has been QUEUED since 20:15 and holds a GPU-session slot, so the corrected re-push is refused ("Maximum batch GPU session count of 2"). Lesson: compare the pushed `dataset_sources` against the intended list after every push (the warning "not valid dataset sources" is printed by the CLI).
- **Guard added** at the top of the kernel script: it lists the files under `/kaggle/input` and fails fast (`GUARD FAILED`) if `pools_v2.csv`, `test_games.csv`, `test_moves.npy`, `train_moves.npy`, `train_games.csv`, `train_hd.csv`, `humansl_feats.py`, `go_data.py` or `calib_pool.csv` is missing; otherwise it prints `GUARD OK`.

### Final state of lever 1 (opponent moves), closed 2026-11-09 23:3x

- **Dropped for good under A6** (the fixed run had to start by 23:30 to be contract-checked by 01:30; it never started). No opp features exist; `humansl_opp_*.npz` were never produced.
- Kernel `aicup2026-go-humansl-opp`: only v1 was ever pushed. It is **broken (no rundata dataset) and still QUEUED**, and **no GPU time was used**. If v1 ever leaves the queue it will fail within seconds on the missing inputs and burn a little quota; the user has been asked to cancel it in the Kaggle web UI (the CLI has no cancel).
- The fixed `kaggle/humansl_opp/run.py` (correct `dataset_sources`, startup guard that fails fast on missing input files) is on disk and **was never pushed**. The merge script already supports the `_opp` file names.
- The push-retry loop was reaped by Claude Code at about 23:20 because the system was low on memory. It was not restarted, and nothing else will be pushed.
