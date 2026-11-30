# rank-018: engine move-quality features (point loss, winrate loss, policy prior)

- **Date:** 2026-11-09. **Owner:** engine. **Files:** `src/engine_feats.py`, `kaggle/engine/`, `data/engine/`.
- **Idea:** a strong KataGo net judges every move in a few windows of contiguous positions. The signal is independent of anything fitted on the AI CUP labels.

## Net
- `kata1-b18c384nbt-s9996604416-d4316597426.bin.gz` (newest b18c384nbt on katagotraining.org), 97,898,094 bytes,
  SHA-256 `9d7a6afed8ff5b74894727e156f04f0cd36060a24824892008fbb6e0cba51f1d` (equals the site's `model_file_sha256`).
- Newer kata1 nets are b28c512nbt (about 3x the cost) and tf3 (transformer, probably not supported by KataGo 1.18.1); not used.
- KataGo v1.18.1 CUDA 12.8 Linux, raw network, `maxVisits=1`, no humanSL model, chinese rules, komi 7.5 (HD0) / 0 (HD1),
  `nnRandomize=false` (fixed symmetry, so the output is deterministic), FP16, `reportAnalysisWinratesAs=BLACK`.
- The net is shipped inside the Kaggle dataset; the kernel asserts its SHA-256.

## Design
- Windows: 2 windows of 40 moves (41 positions each). Start of window 1 uniform in [20, 40], window 2 in [100, 130]
  (seeded per (seed, source, gid)), no overlap, clipped to the game (min game = 100 moves). About 82 evals per game.
- Move t is scored when positions t and t+1 are both evaluated. Both colours are scored. Passes are skipped.
- Pools: dev core, holdout core (pools_v2 after A1), calib (`data/humansl/calib_pool.csv`, SHA e4bf4c36...), all 10,000 test games.
  About 49,050 games, about 4.0M evals; at the assumed 2 x 554 evals/s that is about 1 h.
- Why 2 windows and not more: the budget is 1.5 h wall including setup; a third window would add 50% cost for a
  measurement already averaged over about 40 moves per colour.

## Features (`feat` float32 [N, 20], names in `feat_names`)
Block `own_` (target colour) = columns 0-9, block `opp_` (other colour) = columns 10-19. Per block:
0 loss_mean, 1 loss_median, 2 frac_gt1, 3 frac_gt3, 4 frac_gt6, 5 frac_gt12 (point loss clipped at 0 per move),
6 wrloss_mean (winrate loss in 0-1, clipped at 0), 7 logprior_mean (log policy prob of the played move, floored at -20),
8 top1_rate, 9 n_scored. Point loss = score lead before minus after, from the mover's side.
Raw arrays (`turns`, `score`, `wr`, `logp`, `top1`, `hd`, `color`) are stored in the same npz so other features can be derived without rerunning KataGo.
Files: `data/engine/engine_{dev,holdout,calib,test}.npz`, `gid` int64 in the split's own order (merge sorts to the pool order).

## Checks
- `python src/engine_feats.py selftest`: window bounds/determinism, feature maths on a hand-made game, colour swap symmetry. PASS.
- Mapping: `gtp()` identical to `humansl_feats.gtp` for all 362 points.
- PC smoke (4 calib games, 328 evals, OpenCL, KataGo 1.18.1 opencl on GTX 1660 Ti, tuning dominated the time so no speed number):
  mean black-view lead change on black moves -3.30, on white moves +3.51 (signs correct); mean point loss own 3.37 / opp 3.57; top-1 match 22% / 19%.
- The Kaggle kernel gate (after the first calib chunk) aborts unless: both colours' mean loss > 0, signs as above, own top-1 > 0.15.

## Run log
- **v1 (pushed 2026-11-09 14:03, ERROR after 6 s, 0 GPU-h):** `FileNotFoundError: .../aicup2026-go-engine-data/net.bin.gz`.
  Root cause: Kaggle unpacks uploaded `.gz` files, so the dataset holds `net.bin` (raw, 105,532,578 bytes), not `net.bin.gz`. Log: `kaggle_err1/`.
  No shard was produced. Fix: `run.py` accepts `net.bin` or `net.bin.gz`, verifies the SHA-256 of the RAW net
  (`46a623a366ef...c5c` = gunzip of the file whose gz SHA is `9d7a6afe...`), and re-gzips it for KataGo.
  Reproduced the model step locally on the gz copy (SHA check passes); the raw-file branch runs the same code after the gzip-magic test.
- **v2 pushed 14:18** (kernel version 2). Expected about 1.2 h wall x 2 T4 = 2.4 GPU-h. v2 also failed in 6 s: `IsADirectoryError`, Kaggle stores the upload as the directory `net.bin/model.bin`.
- **v3 pushed 14:35** (prep_model walks the input folder and matches the raw SHA; tested on both layouts), RUNNING at 14:37. A CPU probe kernel (`kaggle/engine_probe`) printed nothing (its input path likely differs); `kaggle datasets files` gave the layout. (more below when it finishes)

## Result (v3, finished 2026-11-09 ~15:44)
- Kernel `aicup2026-go-engine-run` v3: 66.0 min wall for the workers (setup 0.3 min), 2xT4 = about 2.2 GPU-h. Measured 532-550 evals/s per T4
  (chunks of 150k evals); the 350 evals/s speed guard never fired (`shrunk=False` in every shard). All 8 shards exit code 0, 0 KataGo warnings.
- Sizes: dev 14,091 games, holdout 13,471, calib 11,490, test 10,000; features finite in 100% of cells; about 39.7 own moves scored per game.
- Net SHA verified in-kernel: raw 46a623a3...c5c (= gunzip of 9d7a6afe...).
- Files: `data/engine/engine_{dev,holdout,calib,test}.npz` (gid, feat[N,20], feat_names, raw arrays, hd, color) and
  `engine_*_moves.npz` (one row per scored move of both colours: row, move, own, ploss, wrloss, logp, top1). Kernel output kept in `kaggle_out/out/` (shards).
- Gate numbers (own/opp mean point loss): calib 2.44/2.43, dev 2.45/2.46, holdout 2.47/2.46, test 2.48/2.52. Black-view lead change on black moves is
  about -3.1 (train pools) and -2.1 (test), on white moves +3.0 and +2.1: signs correct everywhere. The test magnitude is smaller than in train pools
  (watch: test has 22.8% HD1 = komi 0 games; the loss means themselves agree within 0.05).

### Calib trend (400 players, 40 per level; per-player mean over their games, then mean over players; own = target colour)
| level | loss_mean | loss_median | frac>3 | frac>12 | wr_loss | logprior | top1 | opp loss_mean |
|---|---|---|---|---|---|---|---|---|
| D | 3.179 | 1.785 | 0.329 | 0.048 | 0.055 | -4.48 | 0.258 | 3.167 |
| C | 3.051 | 1.693 | 0.319 | 0.044 | 0.050 | -4.21 | 0.281 | 3.013 |
| B | 2.958 | 1.561 | 0.299 | 0.042 | 0.050 | -3.95 | 0.300 | 2.929 |
| A | 2.698 | 1.335 | 0.268 | 0.038 | 0.048 | -3.70 | 0.325 | 2.686 |
| 1D | 2.435 | 1.212 | 0.250 | 0.031 | 0.043 | -3.46 | 0.344 | 2.472 |
| 2D | 2.336 | 1.143 | 0.238 | 0.030 | 0.046 | -3.44 | 0.345 | 2.351 |
| 3D | 2.243 | 1.074 | 0.223 | 0.027 | 0.044 | -3.33 | 0.354 | 2.246 |
| 4D | 2.061 | 0.937 | 0.205 | 0.025 | 0.042 | -3.14 | 0.373 | 2.041 |
| 5D | 1.911 | 0.873 | 0.185 | 0.021 | 0.042 | -3.05 | 0.376 | 1.890 |
| 6D | 1.703 | 0.725 | 0.165 | 0.018 | 0.039 | -2.72 | 0.417 | 1.715 |

Monotone fall of every loss measure from D to 6D and a monotone rise of top-1 (0.26 to 0.42), so the position/move alignment has no off-by-one (the
leader's worry about a flat 22% was only the 4-game smoke test). Player-level Spearman(level, own loss_mean) = -0.78 (p = 3e-82).
The winrate loss is nearly flat above 1D (0.043 to 0.039) because 1-visit winrates saturate; point loss and log prior carry the signal.
Adjacent levels overlap strongly at the game level (the gap per level is about 0.1-0.3 points against a per-game spread of a few points).
Not done: no dev scoring or tuning (by design), no per-feature calibration, no larger-net or more-window variant.

## Check: test vs dev "black-view lead change" gap (leader request, CPU only, no GPU, no dev scoring)
Result: no bug in `feat`; the gap was an artifact of how the kernel gate printed it. The gate averaged the black-view lead change over only the
first 300 finished games of each shard (a small, order-dependent sample), not over the split. On the full splits (all scored position pairs):
| | dev core | test |
|---|---|---|
| games | 14,091 | 10,000 |
| n_moves mean | 223.5 | 222.2 |
| games with a window-2 position | 98.9% | 98.6% |
| positions per game / own n_scored / opp n_scored | 81.5 / 39.8 / 39.8 | 81.2 / 39.6 / 39.6 |
| HD0: mean lead change on black / white moves | -2.16 / +2.15 | -2.14 / +2.15 |
| HD1: same | -2.30 / +2.23 | -2.38 / +2.34 |
| HD0 / HD1 mean abs lead change | 2.71 / 2.88 | 2.73 / 2.96 |
| mean own point loss, HD0 / HD1 | 2.43 / 2.57 | 2.42 / 2.64 |
Standardised to the test mix of (HD, game-length bin), dev gives mean |lead change| 2.755 vs test 2.783 and signed black-move change -2.194 vs -2.193.
So (1) the gap disappears (it was never in the data: both splits are about +-2.2 per move, signs correct in both, both HD groups); (2) no unit, sign or komi-0
score-origin problem: HD1 games have slightly larger swings and losses (+0.1-0.2) in dev and test alike, and test has more HD1 (22.8% vs 18.4%), which moves
the test average loss up by about 0.02. The -3.1 shown in the kernel gate for the train pools came from the first-300-games sample, not from the data.

## A11 visits pilot (L1 gate), run 2026-11-09 23:33 - 2026-11-10 00:03 on the PC (CALIB only; no dev/holdout/test)
- Spec as in protocol A11. `src/engine_feats.py` got a `--visits` option (default 1; selftest PASS). Files: `pilot_a11/` (`pilot_games.csv`, `FIXED.txt`, `chunk*.csv`, `v8_chunk*.npz`, `v1_repro10.npz`, `analyze.py`).
- Games: 300 calib games, 30 per level, drawn uniformly per level with seed 0 from `calib_pool.csv` (SHA e4bf4c36...), 217 distinct players, listed round-robin by level in `pilot_games.csv` (SHA 431e61b3...) and the file was written before any 8-visit run. Same net (SHA-256 9d7a6afe... checked on the file used), same `windows()` turns, chinese rules, same komi, maxVisits 8 the only change.
- Size rule: on a first 20-game timing run (94 s incl. startup, 4.7 s/game, those 20 were the lowest-gid calib games and are not used in the result) 300 games fit 30 min, so n = 300 was fixed (`FIXED.txt`, 23:35) before computing any 8-visit correlation. Measured over the run: 25.2 position evaluations/s at 8 visits (about 200 NN evaluations/s) on the GTX 1660 Ti OpenCL build, 6 chunks of 50 games, 2.6-3 min each.
- 1-visit reproduction: 10 calib games rerun at 1 visit on the PC reproduce the Kaggle run: identical turns, mean |score diff| 0.010 (p95 0.030, max 0.134), loss-mean correlation 0.99997.
- Result (game-level Spearman with level; 1-visit numbers are the existing engine_calib values on the same 300 games):

| feature | rho 1 visit | rho 8 visits | diff of |rho| |
|---|---|---|---|
| own_loss_mean | -0.368 | -0.416 | +0.048 |
| own_loss_median | -0.416 | -0.526 | +0.110 |
| own_frac_gt3 | -0.419 | -0.488 | +0.069 |

  Delta = +0.0757; paired player-level bootstrap (2000 resamples, seed 0): p5 = +0.0273, median +0.0748, p95 +0.1250.
  Rule (Delta >= +0.05 and p5 >= +0.02): **CASE MADE**. Mean own loss is about the same at both settings (2.52 vs 2.47), so 8 visits sharpen the ranking, not the scale.
- Caveats: 300 games / 217 players, a single draw; the median and frac>3 gain more than the mean. The result says nothing about the full gain in the stacker or in the final score; the L1 rerun still needs the user's OK on Kaggle quota (about 16 GPU-h at 8 visits by the A11 estimate; at the PC rate ratio measured here, 8 visits cost about 8x per position).

## L1 (A12) staging: engine at maxVisits = 8, prepared 2026-11-10 ~00:30, NOT pushed
- **Kernels** (generated by `kaggle/engine8/build.py` into `kaggle/engine8/{a,b}/`): `aicup2026-go-engine8a-run` = calib + dev, `aicup2026-go-engine8b-run` = holdout + test, 2xT4 each. Dataset `aicup2026-go-engine8-data` (new slug, so the 1-visit dataset stays untouched; same files + the net, 122.5 MB, 39,052 train games + test).
- **Only change vs rank-018:** `--visits 8` (maxVisits in the query and in the cfg). Same net with the raw-SHA check (46a623a3...c5c), `windows()`/turns, komi, chinese rules, features.
- **Search config** = the PC pilot's search settings: `maxVisits 8`, `numSearchThreadsPerAnalysisThread 1`, `nnRandomize false`, `rootNumSymmetriesToSample 1`, no root noise. The kernel uses 128 analysis threads and batch 64 (PC pilot: 16/16) for throughput; since every query's search is single-threaded this does not change which positions are searched.
- **Determinism:** not bit-exact. Each position is one single-thread search with a fixed symmetry, so the tree is a deterministic function of the net outputs, but FP16 batching and the NN cache change the net outputs slightly. Measured on the PC, rerunning 12 pilot games gave mean |score diff| 0.047 (max 1.3 on one node), own loss_mean correlation 0.99996. At 1 visit Kaggle vs PC mean |diff| was 0.010.
- **Speed guard:** the first chunk (40,000 positions) of each worker must run at >= 48 evals/s per T4, else the worker exits 5 (ABORT; `--min-eps 0` disables the old shrinking, so the window layout is never changed). 48/s is the rate at which kernel A (2.08M positions on 2 workers) still finishes in 6.0 h; B needs 44/s. The floor and the planning rate (70/s) are printed at startup with the wall estimate.
- **Progressive output:** after each chunk (about 10 min) every worker writes `engine8_<split>_s<i>of2.partial.npz` (raw arrays + `done` mask); a restart with the same arguments resumes from it; `engine_feats.py merge --allow-partial` turns partial files into a usable npz of the finished games. Each split gets `--max-minutes` = what is left of a 5.75 h budget (exit 4 if reached, partial saved).
- **Estimate** (at the 70 evals/s per T4 planning rate, which is an assumption = 1/8 of the 1-visit 540/s; PC measured only a 2x slowdown at tiny load, so the T4 may do better): A 2.08M positions = 4.1 h wall = 8.3 GPU-h; B 1.91M = 3.8 h wall = 7.6 GPU-h; total about 15.9 GPU-h. Ceiling at the abort floor: A 6.0 h = 12 GPU-h, B 5.5 h = 11 GPU-h. The two kernels run in parallel if both Kaggle slots are free.
- **Dry run on the PC** (tiny, foreground): `--visits 8` with the kernel's flags on 12 pilot games, 3 chunks: stopped by `--max-minutes` after chunk 1 (exit 4, partial saved), resumed to completion, partial merge OK (5 games), speed-guard abort exits 5 without shrinking; features match the pilot run (corr 0.99996). The kernel scripts compile but the Kaggle-specific part (paths, KataGo download, GPU) was not run locally; its model-prep and worker code is the rank-018 v3 code that ran on Kaggle, plus the thread/subprocess loop.
- **Contract checker:** `python -X utf8 src/engine8_check.py [--dir data/engine8]`: coverage of every gid in split order, schema and finite, n_scored >= 20, visits == 8 and not shrunk, gate signs, cross-split mean-loss agreement (6%), the 300 pilot games vs the PC pilot (loss_mean correlation >= 0.95; median and frac>3 shown as info). Tested on the 1-visit files relabelled as 8 visits: all structural checks pass and the pilot check correctly fails.
- **Exact commands (after the user's OK on Kaggle quota; run from Task2_Project/):**
  1. `..\..\ai-cup-go\.venv\Scripts\python.exe -X utf8 kaggle/engine8/build.py`
  2. `..\..\ai-cup-go\.venv\Scripts\python.exe -X utf8 kaggle/engine8/push.py data --net C:\Users\ttsh1\AppData\Local\Temp\claude\fa0709005029ac2c\a45cc350-5d65-4f3b-a869-f0f5f455e505\scratchpad\net.bin.gz` (net = kata1-b18c384nbt-s9996604416-d4316597426.bin.gz, gz SHA-256 9d7a6afe...; re-download from https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-b18c384nbt-s9996604416-d4316597426.bin.gz if the scratchpad file is gone). Wait until `uvx --with six kaggle datasets status haoping6028/aicup2026-go-engine8-data` says ready.
  3. `..\..\ai-cup-go\.venv\Scripts\python.exe -X utf8 kaggle/engine8/push.py kernel a` and `... kernel b` (the second retries every 5 min if Kaggle says the GPU session limit is reached).
  4. After COMPLETE: `uvx --with six kaggle kernels output haoping6028/aicup2026-go-engine8a-run -p logs/trials/rank-018-engine-pointloss/kaggle_out8a/` (same for b); merge each split: `python -X utf8 src/engine_feats.py merge --split S [--calib data/humansl/calib_pool.csv for calib] --out data/engine8/engine8_S.npz kaggle_out8?/out/engine8_S_s0of2.npz ...s1of2.npz` (use `--allow-partial` with the `.partial.npz` files if a kernel stopped early); then `python -X utf8 src/engine8_check.py`.

## L1 kernel A result (aicup2026-go-engine8a-run, calib + dev, finished 2026-11-10 04:37)
- Measured 88-91 evals/s per T4 (each worker, every chunk of 40k positions; planning rate was 70, floor 48). Both workers exit code 0, 0 KataGo warnings, `shrunk=False`.
- Complete: calib 11,490 games (5,745 + 5,745) and dev 14,091 (7,046 + 7,045); no partial split. Wall 195 min = 3.25 h (about 6.5 GPU-h if billed per 2xT4 session hour).
- Projection for B (holdout + test, about 1.91M positions): 1.91M / (2 x 90) = 10,600 s = 2.95 h, about 3.0 h wall with overhead, about 6 GPU-h.
- Kernel output kept in `kaggle_out8a_dl/` (log copy `kaggle_engine8a_log.txt`). Merged to `data/engine8/engine8_{calib,dev}.npz` and `engine8_{calib,dev}_moves.npz`
  (merge now also stores `visits`; the first merge lacked it and was redone).
- Gate numbers: mean own loss 2.38 (calib) / 2.35 (dev) at 8 visits vs 2.46 at 1 visit; 8-visit vs 1-visit own loss_mean correlation 0.88 per game.
- `src/engine8_check.py --splits calib,dev` full output (also in `engine8a_check_output.txt`):

```
PASS calib coverage: 11490 gids, exactly the split in order
PASS calib schema
PASS calib all features finite
PASS calib n_scored >= 20 (min own 20, opp 20)
PASS calib visits == 8, not shrunk
PASS calib signs: black-move change -2.22, white-move change 2.18
PASS calib mean loss own 2.378 opp 2.367, own top-1 0.337
PASS calib moves schema (gid + ['row', 'move', 'own', 'ploss', 'wrloss', 'logp', 'top1'])
PASS calib moves: row range, own in {0,1}, finite ploss/wrloss/logp (912184 rows)
PASS calib moves file consistent with feat (own counts and clipped mean loss)
  info calib: 8-visit vs 1-visit own loss_mean corr 0.881, means 2.378 vs 2.459
PASS pilot (300 games) own_loss_mean Kaggle-8 vs PC-8 corr 0.9995 >= 0.95
  info pilot own_loss_median Kaggle-8 vs PC-8 corr 0.9944
  info pilot own_frac_gt3 Kaggle-8 vs PC-8 corr 0.9950
PASS dev coverage: 14091 gids, exactly the split in order
PASS dev schema
PASS dev all features finite
PASS dev n_scored >= 20 (min own 20, opp 20)
PASS dev visits == 8, not shrunk
PASS dev signs: black-move change -2.19, white-move change 2.16
PASS dev mean loss own 2.352 opp 2.351, own top-1 0.337
PASS dev moves schema (gid + ['row', 'move', 'own', 'ploss', 'wrloss', 'logp', 'top1'])
PASS dev moves: row range, own in {0,1}, finite ploss/wrloss/logp (1120276 rows)
PASS dev moves file consistent with feat (own counts and clipped mean loss)
  info dev: 8-visit vs 1-visit own loss_mean corr 0.878, means 2.352 vs 2.457
PASS cross-split own mean loss within 6%: {'calib': 2.378, 'dev': 2.352}
PASS cross-split opp mean loss within 6%: {'calib': 2.367, 'dev': 2.351}
RESULT PASS 0 failures
```

## L1 kernel B result and A13.1 check (aicup2026-go-engine8b-run, holdout + test, finished 2026-11-10 08:33)
- Complete: holdout 13,471 games (6,736 + 6,735) and test 10,000 (5,000 + 5,000), no partial split; both workers exit 0, nothing shrunk. Merged to `data/engine8/engine8_{holdout,test}.npz` and `_moves.npz` (visits = 8 stored).
- Wall 210 min = 3.5 h (about 7 GPU-h if billed per 2xT4 session hour). Rate over all chunks: worker 0 87.1 evals/s, worker 1 76.4 evals/s (A was 88-91); projection was 2.95 h.
- Contract check holdout + test: PASS, 0 failures (`engine8b_check_output.txt`); all four splits together incl. cross-split mean-loss agreement (own: dev 2.352, holdout 2.385, calib 2.378, test 2.354; opp: 2.351 / 2.373 / 2.367 / 2.394): PASS (`engine8_check_all4_output.txt`).
- A13.1 label-free dev-vs-holdout |SMD| (`engine8_check.py --smd`, pools/gids only; 20 feat columns + 8 per-game moves means, each 8 visits vs 1 visit): **A13.1 PASS**.
  Largest increase of |SMD| over the 1-visit value is +0.0126 (opp_frac_gt12; threshold +0.05); the largest 8-visit |SMD| is 0.0465 (opp_top1_rate, n_scored columns about 0.046; identical at 1 visit, so game-length composition rather than the visit count). All four splits have visits == 8. Full table in `engine8_smd_output.txt`:

```
feature                        |SMD|_1   |SMD|_8     diff
feat:own_loss_mean              0.0206    0.0209  +0.0003
feat:own_loss_median            0.0288    0.0269  -0.0019
feat:own_frac_gt1               0.0151    0.0112  -0.0039
feat:own_frac_gt3               0.0181    0.0166  -0.0015
feat:own_frac_gt6               0.0209    0.0266  +0.0057
feat:own_frac_gt12              0.0184    0.0284  +0.0100
feat:own_wrloss_mean            0.0131    0.0085  -0.0045
feat:own_logprior_mean          0.0086    0.0086  +0.0000
feat:own_top1_rate              0.0071    0.0072  +0.0001
feat:own_n_scored               0.0460    0.0460  +0.0000
feat:opp_loss_mean              0.0112    0.0142  +0.0029
feat:opp_loss_median            0.0101    0.0020  -0.0081
feat:opp_frac_gt1               0.0025    0.0100  +0.0075
feat:opp_frac_gt3               0.0124    0.0044  -0.0080
feat:opp_frac_gt6               0.0176    0.0199  +0.0023
feat:opp_frac_gt12              0.0123    0.0250  +0.0126
feat:opp_wrloss_mean            0.0084    0.0054  -0.0030
feat:opp_logprior_mean          0.0414    0.0414  -0.0000
feat:opp_top1_rate              0.0463    0.0465  +0.0002
feat:opp_n_scored               0.0459    0.0459  +0.0000
moves:own_ploss_mean            0.0148    0.0186  +0.0039
moves:own_wrloss_mean           0.0115    0.0078  -0.0037
moves:own_logp_mean             0.0086    0.0086  +0.0000
moves:own_top1_mean             0.0071    0.0072  +0.0001
moves:opp_ploss_mean            0.0068    0.0118  +0.0049
moves:opp_wrloss_mean           0.0073    0.0047  -0.0025
moves:opp_logp_mean             0.0414    0.0414  -0.0000
moves:opp_top1_mean             0.0463    0.0465  +0.0002
visits calib    8
visits dev      8
visits holdout  8
visits test     8
A13.1 PASS
```
