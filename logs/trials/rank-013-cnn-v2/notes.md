# rank-013: cnn_v2, a colour-aware per-game CNN trained on train_v2 (the honest anchor)

- **Date:** 2026-11-09
- **Owner:** cnn (team member, rank-011 protocol)
- **Track:** rank (競賽二)
- **Ask:** a per-game model that knows the target colour, trained only on `train_v2` players, scored on dev with
  `src/evalkit.py`; outputs `data/preds/cnn_v2/cnn_v2_{dev,holdout,test}.npz` (board contract).
- **Code:** `src/cnn_v2/common.py` (data, GPU rendering, symmetries, model), `train.py`, `infer.py`, `selftest.py`;
  Kaggle kernel in `kaggle/cnn-v2/`.
- **Python:** `ai-cup-go\.venv\Scripts\python.exe -X utf8` (torch 2.6.0+cu124), run from `Task2_Project/`.

## Design (decided before any training result)

**Input: player-relative snapshots of the whole game, 260 planes.**
- 128 board snapshots × 2 planes (target's stones, opponent's stones), 2 moves apart:
  - start block: states 2, 4, …, 128 (aligned to the opening; zero after the game ends);
  - end block: states n−126, …, n−2, n (aligned to the final position; empty before move 0).
  - Two snapshots 2 moves apart differ by one own and one opponent stone, so the move sequence is almost fully
    recoverable. Games ≤ 256 moves (about 65%) are covered completely; longer games lose some middle moves.
  - Why both alignments: the old model kept only the last 250 boards (end-aligned), so it lost the opening of
    every game longer than 250 moves (about 35%). A CNN's input channels are fixed slots, so openings want
    start alignment and endings want end alignment.
- 4 constant planes: ones (board edge); target is black (= target to move in every start snapshot); target to
  move in every end snapshot (= the opponent made the last move); `HD[1]` game (optional; zeros when off).
- Why player-relative: the old model was never told whose level the label is (rank-005/006). Own/opponent planes
  plus the to-move planes make the target explicit without doubling the input.

**Orientation: random 8-fold symmetry per game in training, mean over all 8 at inference.**
- rank-010 §7: the orientation signal is mostly player habit (93–95% of a player's first 10 black games in one
  quadrant). Habit cannot transfer to unseen players, so with player-disjoint evaluation it is an overfitting
  channel, not a feature. The level cue (D lower-right 0.171 vs about 0.10) is small.
- rank-010 §9: test has 2–4× more off-convention orientations (mostly `HD[1]` games), which an orientation-
  specific model handles worse (rank-009: 2–3 points lower per game on rotated boards).
- The identity-only output is saved too (`logp_sym0`), so TTA-vs-identity is one pre-planned dev comparison.
- If orientation habit is wanted, the stacker can add it as a per-question hand feature.

**Model: ResNet 10 blocks × 256 channels, pooling head.**
- Stem 3×3 conv (260 → 256) + 10 residual blocks + 1×1 conv to 64 channels → mean and max over the board →
  MLP 128 → 256 → 10. About 12M parameters, half the old trunk's FLOPs (20 × 256).
- A pooling head instead of the old position-specific FC head (6×361 → 722), since inputs are augmented.

**Training.**
- AdamW (lr 1e-3, weight decay 0.05 on conv/linear weights), 600 warm-up steps, then cosine to 0; batch 256;
  fp16 autocast + GradScaler; gradient clipping 1.0; uniform label smoothing 0.1. Label smoothing bounds each
  game's log-ratios, so one atypical game cannot veto a level in the per-question sum.
- Total steps are fixed early in the run from the measured speed, so the full cosine fits the time budget
  (a guard cutting a cosine mid-way would leave a high LR).
- **Internal validation (ival):** 5% of the train_v2 players of each level (seed 2026) are held out of training.
  ival picks the checkpoint (lowest per-game NLL, one pass per epoch, identity orientation) and is the only data
  a temperature may be fitted on (protocol §3). Dev is never used for checkpoint choice.
- Data loading: the packed arrays sit in RAM; each batch gathers moves/cap (numpy, ~1 ms), and the 260 planes
  are built on the GPU (state t holds the stone of move i iff i < t ≤ cap[i]; one `scatter_add`).

**Not done on purpose (anchor, no sweep):** player-balanced sampling, ordinal loss, per-move heads.

## Leak guard

`train.py` checks before any step, and prints the result in every run log:

```
[09:10:49] LEAK GUARD: train games 38498, players 333 | dev+holdout players 1015 | player overlap 0 | move-sequence (h64) overlap 0
[09:10:50] LEAK GUARD: evalkit.assert_no_leak(train gids, dev) and (.., holdout) passed; train gids are a subset of evalkit.train_gids(): True
```

(pilot shown; the Kaggle run's lines are below.) The ival players are a subset of train_v2, so they are covered by
the same check. Their list is saved as `ival_players.txt` next to each run.

## Self-test (`src/cnn_v2/selftest.py`, CPU, 4.6 min on the throttled PC)

```
symmetries: 8 distinct bijections, identity, closed: OK
train: 48 games (n 100..445, all syms/colours mixed) rendered == reference
test: 48 games (n 100..367, all syms/colours mixed) rendered == reference
model forward OK; ALL 96 renders match. SELFTEST PASS
```

The reference builds the boards with `go_data.render_tutorial` (cumsum-based, bit-exact with the official
tutorial, rank-010), maps them back to SGF points, and applies colour and symmetry independently of the renderer.
The picked games include the shortest and longest games and games ≤ 128 moves, where the start block runs past
the end of the game.

## PC pilot

**Attempt 1 (08:50–09:02, stopped):** fp16 autocast + channels_last ran below 0.2 steps/s with the GPU at 98%
and 1875 MHz. `src/cnn_v2/bench.py` (batch 128, 10 × 256):

| setting | train step | games/s |
|---|---|---|
| fp16 autocast, channels_last | 4,719 ms | 27 |
| fp16 autocast, NCHW | 3,285 ms | 39 |
| fp32, NCHW | 469 ms | 266 |

- The GTX 1660 Ti (TU116) has no tensor cores, and its fp16 cuDNN path is 7–10× slower than fp32.
- `common.fast_settings` now picks fp32/NCHW on GTX 16xx cards and fp16 + channels_last elsewhere (the T4).
- The CPU was throttled (`% Processor Performance` 8–30%), but the GPU ran at full clock, so the throttle was
  not the cause.

**Attempt 2 (09:10–09:39, GPU lock held 08:49–09:39):** fp32/NCHW, batch 128 (6 GB card), 5% of train_v2
players per level (333 players, 38,498 games), ival capped at 10,000 games of 347 players, warm-up 150 steps,
budget 0.33 h. No HD plane, and HD≥2 games were not removed (A1 came later). Logs: `pilot_train.log`,
`pilot_history.json`, `pilot_infer.log`.

```
python -X utf8 src/cnn_v2/train.py --out data/preds/cnn_v2/pilot --player-frac 0.05 --budget-h 0.33 --max-epochs 6 \
       --batch 128 --warmup 150 --measure-at 200 --ival-max-games 10000
python -X utf8 src/cnn_v2/infer.py --ckpt data/preds/cnn_v2/pilot/best.pth --out data/preds/cnn_v2/pilot --name pilot \
       --splits dev --pool core --syms 8 --batch 128
```

- Speed: 1.12 steps/s = 144 games/s (bench without the training-loop overhead: 266). The CPU was throttled
  throughout. Max GPU memory 2.80 GB.
- The step count was set from the measured speed: 1,220 steps = 4.07 epochs.

| epoch | train loss (smoothed, label-smoothed CE) | train acc | ival NLL | ival acc | ival player score* |
|---|---|---|---|---|---|
| 1 | 2.297 → | 0.141 | 2.2863 | 0.136 | 0.189 |
| 2 | 2.217 | 0.197 | 2.2392 | 0.163 | 0.250 |
| 3 | 2.179 | 0.215 | 2.2195 | 0.165 | 0.300 |
| 4 | 2.143 | 0.230 | **2.2016** | 0.175 | 0.342 |

\* argmax of the mean log-prob over all of a (player, colour)'s ival games, scored with the competition metric
(649 groups). Diagnostic only. Not test-like, and not a dev number.

- **Training loss falls, and ival improves every epoch** with no sign of overfitting yet (only 4 epochs on 333
  players). Uniform prior: NLL ln 10 = 2.303.
- **Dev per-game** (core pools, 14,732 games): 8-sym TTA acc 0.1877, NLL 2.1719; identity only acc 0.1736, NLL
  2.1884. TTA helps here, as expected for a model trained with augmentation (rank-009 saw the opposite for the
  unaugmented old model).
- **Length shortcut:** Spearman(expected level, n_moves) on dev = −0.234, against the label's −0.086. That is
  2.7× too strong, and the old model was −0.32 (rank-005). Watch it in the full run.
- **evalkit dev** (`pilot_dev_eval.txt`; core pool, A1 draws, 200 draws × 380 questions, 12.41 games/question):

| | primary balanced ± SE | expscore ± SE | argmax | per level (balanced) D C B A 1D 2D 3D 4D 5D 6D |
|---|---|---|---|---|
| 8-sym TTA | **0.4026 ± 0.0105** | 0.3330 ± 0.0090 | 0.3538 | .650 .512 .393 .350 .287 .270 .314 .325 .422 .503 |
| identity only | 0.3929 ± 0.0104 | 0.3308 ± 0.0088 | 0.3482 | .646 .510 .401 .324 .271 .267 .300 .318 .419 .473 |

  Ceiling curve (TTA, balanced): n = 5 / 10 / 15 / 20 → 0.354 / 0.399 / 0.421 / 0.435. **Not flat**: more games
  still help this weak model.
- **Pilot verdict:** clearly above chance (always "A" scores about 0.17), and training works. It meets the
  protocol's pilot bar.
- **Bug found after the pilot (fixed before any Kaggle training):** `evaluate()` → `predict()` sets
  `model.eval()`, and the loop never called `model.train()` again. Pilot epochs 2–4 therefore trained with BatchNorm
  in eval mode (running statistics) and the head dropout off. Training still converged, but the pilot is a lower
  bound for this recipe. `train.py` now calls `model.train()` at the start of every epoch.

## Kaggle T4 probe (protocol pilot on the real hardware)

**Probe 1** (kernel v1, 09:49–09:55, ~0.1 GPU-h; `kaggle_probe1_log.txt`):
- Every file's SHA-256 matched the PC's: the 6 packed files, players_v2, pools_v2 (A1, ad83752b…), train_drop,
  train_hd (4e58dcd3…). CUDA selftest PASS. The VM has **2 × T4**, torch 2.11.0+cu130.
- Leak guard in the kernel: player overlap 0, h64 overlap 0, evalkit asserts passed. HD counts of train_v2:
  {0: 633,705, 1: 140,750, ≥2: 29,744}; ≥2 left out.
- Bench, one T4, batch 256: fp16 + channels_last 814 games/s (train step 308 ms), fp16 NCHW 645, batch 512 802.
  The real training loop ran at 640 games/s (2.50 steps/s).
- **Failed in inference:** after A1 some players have empty pools (NaN in `pools_v2.csv`). Fixed in
  `infer.pool_gids`. Checked locally: dev core 14,091 / full 52,748, holdout core 13,471 / full 44,062 gids,
  0 with HD ≥ 2.

**Probe 2** (kernel v2, 10:14–10:20, ~0.1 GPU-h; `kaggle_probe2_log.txt`): included the `model.train()` fix,
the empty-pool fix and an optional `nn.DataParallel` (the leader's suggestion: Kaggle's T4 VM has 2 GPUs).

| bench, batch 256 unless noted | train step | games/s |
|---|---|---|
| 1 × T4 | 317 ms | 792 |
| 2 × T4, DataParallel | 371 ms | 677 |
| 2 × T4, DataParallel, batch 512 | 666 ms | 755 |

- Real training loop with DP: 543 games/s, against 640 single-GPU in probe 1.
- DataParallel is slower here. Per step it replicates the model and gathers gradients, and the VM's CPUs are slow.
  So **training runs single-GPU** (`--dp 0`). DDP would need a multi-process rewrite, which is not worth the risk
  for the anchor.
- Inference with DP worked and is fast: dev core 14,091 games × 8 symmetries in 0.7 min, test 10,000 × 8 in
  0.4 min. Both npz files downloaded and loaded locally (gid, logp, logp_sym0, n_moves, label).

## Kaggle full run (kernel v3, pushed 2026-11-09 10:29; leader OK for ≤ 4.6 GPU-h)

- **Leader's addition (10:25):** permove's 400 calibration players (`logs/trials/rank-015-permove/calib_players.csv`,
  SHA-256 53c1852d…411c, 40 train_v2 players per level) are kept out of training: ival = 5% ival ∪ calib (27 overlap,
  720 players). The kernel asserts that no calib player has a training gid, and writes `cnn_v2_calib.npz`: all their
  games of the listed colour with HD ≤ 1 (43,337 games), so the stacker has a fitting set that no model trained on.
- **Training set:** train_v2, minus HD ≥ 2 (Amendment A1), minus ival, minus calib = **6,239 players, 665,715
  games** (CPU dry check of the same expressions; the kernel log has the real numbers).
- **Config** (`run_config.json` in `aicup2026-go-cnnv2-src`): HD plane on (hd == 1), batch 256, lr 1e-3, wd 0.05,
  label smoothing 0.1, warm-up 600 steps, cosine over min(12 epochs, what fits in 3.8 h), hard stop 4.26 h.
  Checkpoint = lowest ival NLL. Single T4, fp16 + channels_last.
- **Inference:** test, dev (full pool, 52,748 games), holdout (full, 44,062), then calib in a separate,
  failure-tolerant step. 8 symmetries, DataParallel.
- **Differences from the pilot:** HD plane on, HD ≥ 2 games out, calib players out, train/eval mode bug fixed,
  fp16 on T4, batch 256.

### Result (kernel v3, 10:29 → 13:32; `kaggle_full_log.txt`, `full_train.log`, `full_history.json`)

- **Provenance checked in the log:** `'probe': False`; all 11 data files' SHA-256 OK (incl. calib 53c1852d…, pools
  ad83752b…, train_hd 4e58dcd3…); CUDA selftest PASS; `GPUs used 1`; fp16 + channels_last.
- **Leak and exclusion guards (kernel log):**

```
[02:30:08] EXCLUDE: 400 players from data/calib_players.csv join ival (27 overlap with the 350-player 5% ival slice)
[02:30:09] HD: train_v2 games by hd (0, 1, >=2): {0: 633705, 1: 140750, 2: 29744}; HD>=2 games are left out of training and ival
[02:30:09] LEAK GUARD: train games 665715, players 6239 | dev+holdout players 1015 | player overlap 0 | move-sequence (h64) overlap 0
[02:30:10] LEAK GUARD: evalkit.assert_no_leak(train gids, dev) and (.., holdout) passed; train gids are a subset of evalkit.train_gids(): True
[02:30:11] EXCLUDE GUARD: 0 of the 400 excluded players have games among the 665715 training gids
CALIB GUARD: 43337 calib games, 400 players; overlap with this model's training gids: 0
```

- **Speed:** 769 games/s (3.01 steps/s), 14.5 min per epoch. The cosine was sized at step 300 to the full
  12 epochs (31,200 steps), so no budget cut was needed. Training wall 2.93 h; **kernel total 3.04 h**.
- **ival trajectory** (20,000 games of 708 of the 723 ival + calib players, identity orientation):

| epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ival NLL | 2.108 | 2.023 | 2.062 | 2.068 | 1.976 | 1.938 | 1.927 | 1.892 | 1.885 | 1.867 | 1.863 | **1.862** |
| ival acc | .173 | .208 | .195 | .194 | .221 | .228 | .235 | .239 | .242 | .250 | .251 | .253 |
| ival player score | .273 | .452 | .365 | .321 | .478 | .515 | .512 | .540 | .510 | .552 | .568 | .574 |

  - Best = the last epoch (12, LR → 0), so the checkpoint was not cut early. The epoch 3–4 bump comes from the
    high-LR phase.
  - The last three epochs gain only 0.005 NLL, so the curve is flattening. More epochs would add little at this
    LR schedule. Not tested.
  - No sign of overfitting to the 6,239 training players.
- **Inference:** test 0.4 min, dev full (52,748) 2.0 min, holdout full (44,062) 1.6 min, calib (43,337)
  1.6 min, all with 8 symmetries.

### Output checks (`check_outputs.txt`)

- All 4 files pass:
  - unique int64 gid; finite float32 `logp` [N,10] with normalised rows.
  - dev and holdout equal the `full` pool exactly (52,748 / 44,062) and contain `core`. All games are HD ≤ 1 and
    belong to that split's players. They cover every gid of evalkit's draws: core + full, standard and
    n = 5/10/15/20 (holdout: coverage only, nothing scored).
  - test equals the 10,000 test gids.
  - calib covers all 400 players, listed colour only, HD ≤ 1, complete, 0 overlap with `train_gids.npy`. It
    also contains the canonical calib question pool `data/humansl/calib_pool.csv` (SHA e4bf4c36…): 11,490 of
    11,490 gids.
- SHA-256: dev 9b0c8c1d…aa87, holdout f2ade28a…2d14, test 65a24ab9…4c54e, calib 97aaf6e5…4bb1,
  sym0_dev 80c74195…d17a.
- **Dev per-game:** 8-sym TTA acc **0.2675**, NLL 1.8216; identity only acc 0.2601, NLL 1.8378. The old CNN's
  24.4% was on a split that shared players with training.
- **Length shortcut gone:** Spearman(expected level, n_moves) on dev = −0.082, against the label's −0.074. The
  pilot was −0.234 and the old CNN −0.32.
- **Per-level per-game accuracy on dev:** D .555, C .248, B .256, A .310, **1D .004**, 2D .231, 3D .150, 4D .202,
  5D .224, 6D .581.
  - The model almost never answers 1D per game (0.2% of answers), and A and 2D absorb it.
  - 1D has the fewest training players (343 train_v2, fewer after ival/calib), and its games sit between two
    large classes.
  - The balanced decoder corrects the share per question: dev 1D balanced score 0.488.
  - A per-game prior/bias correction for 1D is an easy thing for the stacker to learn.
- **calib per-game:** acc 0.2537, NLL 1.8429. The NLL-optimal per-game temperature is T = 0.83 (NLL 1.8342).
  Information only; the npz files keep T = 1, and any calibration belongs to the stacker.

## Dev results (every dev evaluation is logged here)

| # | date | model / config | pool | primary balanced ± SE | expscore ± SE | notes |
|---|---|---|---|---|---|---|
| 1 | 11-09 09:55 | PC pilot (5% players, 4 ep, no HD), 8-sym TTA | core, A1 draws | 0.4026 ± 0.0105 | 0.3330 ± 0.0090 | + curve |
| 2 | 11-09 09:58 | PC pilot, identity only (`logp_sym0`) | core, A1 draws | 0.3929 ± 0.0104 | 0.3308 ± 0.0088 | pre-planned TTA A/B |
| 3 | 11-09 13:50 | **full run (kernel v3), 8-sym TTA** (`cnn_v2_dev.npz`, 9b0c8c1d…) | core, A2 draws | **0.5943 ± 0.0107** | 0.5816 ± 0.0116 | headline; + curve |
| 4 | 11-09 13:55 | full run, identity only (`cnn_v2_sym0_dev.npz`, 80c74195…) | core, A2 draws | 0.5921 ± 0.0105 | 0.5783 ± 0.0112 | pre-planned TTA A/B |
| 5 | 11-10 01:40 | **run 2 `cnn_v2b` (kernel v4), 8-sym TTA** (`cnn_v2b_dev.npz`, 37449cf5…) | core, A2 draws | **0.6055 ± 0.0109** | 0.5947 ± 0.0117 | scored once (leader); A4 PASS |

All rows: `python -X utf8 src/evalkit.py score <npz> --split dev [--curve]`, i.e. pool `core`, `agg=meanlogp`,
R = 200 draws, seed 0, 38 questions per level = 380 (A2), pools_v2.csv SHA-256 ad83752b…594d. Rows 1–2 were
re-scored on evalkit's final caches with byte-identical output. Outputs: `pilot_dev_eval.txt`, `dev_eval.txt`.
Nothing else was scored on dev, and holdout was never scored.

**Row 3 in full** (`dev_eval.txt`):

```
PRIMARY   balanced 0.5943 +/- 0.0107   draw0 0.5929   exact 0.4409
secondary expscore 0.5816 +/- 0.0116   draw0 0.5743   exact 0.4152
secondary argmax   0.5855 +/- 0.0107   draw0 0.6045   exact 0.4394
per-level (balanced): D 0.822  C 0.681  B 0.631  A 0.545  1D 0.488  2D 0.420  3D 0.514  4D 0.517  5D 0.602  6D 0.723
games-per-question curve (balanced +/- SE / expscore):
  n= 5  0.5491 +/- 0.0082  /  0.5400
  n=10  0.5954 +/- 0.0104  /  0.5816
  n=15  0.6135 +/- 0.0117  /  0.5978
  n=20  0.6226 +/- 0.0130  /  0.6053
```

**Reading.**
- **0.594 is the first honest (player-disjoint, A1-clean) per-game CNN number.** It is +0.086 over KataGo humanSL
  + LR (0.508, rank-008; that was its own 400-question set, not the same draws) and well above the old CNN's
  ~0.53, which could not be scored honestly. Public LB best is 0.528 (a different test set and decoder setting).
- **TTA vs identity:** +0.002 (row 3 vs row 4), inside the noise. TTA stays the headline as pre-planned, and it is
  not an important lever for this augmented model.
- **Ceiling probe:** 0.549 → 0.595 → 0.614 → 0.623 for 5 → 20 games. The curve is **not flat** (the protocol's
  between-player-limit signature), but it is flattening: +0.046 from 5 to 10 games, +0.009 from 15 to 20.
  At the test's 12.5 games per question the CNN alone sits at about 0.60, and even 20 games gives 0.62. So this
  model cannot reach 0.70 by itself; that needs other information (stacking with humanSL / permove / engine).
- **Weakest levels:** 2D (0.420) and 1D (0.488), the crowded middle. The extremes are easy (D 0.82, 6D 0.72).

## Run 2 (`cnn_v2b`): the same recipe, trained longer with a new seed (leader's request, 13:58)

- **Why (ival only, not dev):** at epoch 12 of run 1, ival NLL was still falling (1.8672 → 1.8631 → 1.8616) and
  the ival player score was still rising (0.552 → 0.568 → 0.574) while the LR reached 0. So the model looks
  undertrained.
- **What changes:**
  - `--seed 1` (initialisation and shuffling only);
  - a 20-epoch cosine with a 5.3 h training budget and a 5.5 h hard stop, so the kernel stays ≤ about 5.7 h (guard
    5.8 GPU-h);
  - the output prefix is `cnn_v2b` (local copy in `data/preds/cnn_v2b/`).
- **Everything else is identical:** the ival split seed stays 2026 (new `--split-seed` argument; run 1 used 2026
  for both), so the ival set, the ival sample, the calib exclusion and the HD ≥ 2 rule are the same. The kernel
  asserts that the training gids are **identical** to run 1's `train_gids.npy` (`--expect-train-gids`,
  SHA-256 736c0a46…). ival picks the epoch, as in run 1.
- **PC dry run** (`train.py --dry-run`, CPU only; 14:16–14:18): the leak guard, exclude guard and
  `SAME-SET GUARD ... (665715 gids): True` all pass. Same ival sample: 20,000 games of 708 players.
- **Quota check before the push (leader's rule: take the full branch only if ≥ 7 h remain after permove and
  engine):**

| kernel(s) | GPU-h |
|---|---|
| cnn v1 + v2 + v3 | 3.25 |
| humansl probe + run + calib (their per-GPU figure) | 3.3 |
| permove (running, guard) | ≤ 9.4 |
| engine (failed starts ≈ 0.3 + 1.2–1.5 h wall × 2 GPUs) | ≈ 3.3 |
| **total** | **≈ 19.3** |

  - About 10.7 h of 30 remain, which is ≥ 7, so the **full branch**. About 5 h remain after run 2.
  - No AI CUP kernel ran between 10-09 and today.
  - Caveat: the CLI cannot read the real quota. If Kaggle counted 2 × T4 sessions at 2×, permove alone would be
    about 19 h.
- **Push:** the code dataset was staged 14:19:59. A retry loop waits for the 14:55 engine cutoff, then pushes
  every 5 min until Kaggle accepts (`push_kernel_run2.log`).
- **HALTED 15:13:59 on the leader's order.** The quota accounting conflicts: humansl billed its 2 × T4 session per
  GPU, and if Kaggle bills that way the team may already be near 30 h. Attempts 1–3 (14:56, 15:02, 15:07) had been
  refused ("Maximum batch GPU session count of 2"). The loop was killed: pid 83112/83111; the attempt-4 child
  85997 exited before the kill. The Kaggle kernel was verified still COMPLETE with lastRunTime 10:29 local (= v3),
  so no run-2 push happened. The staged dataset is unchanged. Run 2 waits for the leader's GO after the real
  quota is read from the Kaggle UI.

### Run 2 result (GO 19:54; kernel v4 RUNNING 19:55:24 → COMPLETE ~01:15; `kaggle_run2_log.txt`, `run2_train.log`, `run2_history.json`)

- **Header and guards (kernel log):** config `name: cnn_v2b`, `probe: False`, all SHA-256 OK, SELFTEST PASS,
  `GPUs used 1`.

```
[11:55:43] LEAK GUARD: train games 665715, players 6239 | dev+holdout players 1015 | player overlap 0 | move-sequence (h64) overlap 0
[11:55:45] LEAK GUARD: evalkit.assert_no_leak(train gids, dev) and (.., holdout) passed; train gids are a subset of evalkit.train_gids(): True
[11:55:45] EXCLUDE GUARD: 0 of the 400 excluded players have games among the 665715 training gids
[11:55:45] SAME-SET GUARD: training gids identical to data/ref_train_gids.npy (665715 gids): True
CALIB GUARD: 43337 calib games, 400 players; overlap with this model's training gids: 0
```

- **Speed and length:** this VM was slower than run 1's (648 games/s vs 769; 17.1 vs 14.5 min per epoch), so at
  step 300 the cosine was sized to the budget, **18.38 epochs** (47,786 steps), not 20. Training wall 5.22 h;
  **kernel total 5.33 h**, under the 5.8 h guard.
- **ival trajectory** (the same 20,000-game ival sample as run 1):

| epoch | 1 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 15 | 16 | 17 | **18** | 18.38 (end) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ival NLL | 2.100 | 2.042 | 1.979 | 1.952 | 1.928 | 1.892 | 1.883 | 1.854 | 1.846 | 1.839 | 1.839 | **1.8380** | 1.8385 |
| LR at the eval | | | | | | | | | | 4.2e-5 | 1.4e-5 | 1.1e-6 | 0 |

  - The epoch 3, 5 and 9 bumps (2.090 / 2.146 / 1.990) come from the higher-LR phase.
  - Run 2 reaches 1.838, against run 1's 1.862 at the same ival sample.
- **A13.3, best epoch:** the checkpoint is **epoch 18** (step 46,800, LR 1.1e-6). It is **not the last
  evaluation**: the final partial epoch 18.38 (LR 0) scored 1.8385, worse by 0.0005. The ival sample contains
  calib players, so this is a **calib in-sample caveat**: the pick used calib games. The two candidates differ by
  0.0005 NLL at almost the same LR, so its practical size is negligible, but it is recorded. It does not change
  the A4 bar.
- **Output checks** (`check_outputs_run2.txt`): all 4 files pass the contract.
  - dev and holdout equal their full pools (52,748 / 44,062) and cover every evalkit draw gid (holdout: coverage
    only, never scored).
  - test = 10,000.
  - calib: complete, 0 overlap with `train_gids.npy`, contains `calib_pool.csv` (11,490 / 11,490).
  - SHA-256: dev 37449cf5…60a9, holdout 51e0a1d6…7078.
- **Dev per-game:** TTA acc **0.2768**, NLL 1.7935 (run 1: 0.2675 / 1.8216); identity only 0.2666 / 1.8188.
  - Spearman(expected level, n_moves) −0.084 vs label −0.074.
  - 1D is still almost never answered per game: share 0.6%, acc 0.012.
  - calib per-game acc 0.2663, NLL 1.8101; the NLL-optimal T is 0.86 (info only).
- **evalkit dev, scored once** (`dev_eval_run2.txt`; core, meanlogp, A2 380 q × 200 draws):

```
PRIMARY   balanced 0.6055 +/- 0.0109   draw0 0.6060   exact 0.4527
secondary expscore 0.5947 +/- 0.0117   draw0 0.6002   exact 0.4301
secondary argmax   0.5955 +/- 0.0109   draw0 0.6031   exact 0.4471
per-level (balanced): D 0.829  C 0.683  B 0.641  A 0.554  1D 0.502  2D 0.438  3D 0.530  4D 0.525  5D 0.623  6D 0.729
```

- **A4 bug check: PASS** (0.6055 ≥ 0.573).
- **Run 2 vs run 1:** +0.011 balanced and +0.013 expscore. That is about 1 unpaired SE, so it is not a
  demonstrated gain. Run 2 is a second, longer-trained seed of the same recipe, and the stacker decides how to use
  the two.

## GPU use

| what | where | GPU-h |
|---|---|---|
| pilot attempts 1 + 2, bench | PC 1660 Ti (lock 08:49–09:39) | 0.8 (wall) |
| probe 1 + probe 2 | Kaggle T4 | ≈ 0.2 |
| full run (kernel v3) | Kaggle T4 | 3.04 |
| run 2 (kernel v4, `cnn_v2b`) | Kaggle T4 | 5.33 |
| **Kaggle total** | | **≈ 8.6 session-hours** (run 1 phase 3.25 of 4.6 approved; run 2 5.33 of 5.8 approved) |

All three kernels ran on Kaggle's 2 × T4 VM, although training used one GPU. Wall times: v1 ≈ 6 min, v2 ≈ 6 min,
v3 3.05 h, so **≈ 3.25 session-hours**. If Kaggle bills per GPU, that is **≈ 6.5 GPU-h**. The CLI cannot show
which.

## Not done

- Run 2 (`cnn_v2b`) is done (see "Run 2 result"). It reached 18.38 of the planned 20 epochs, because the VM was
  slower and the cosine was sized to the time budget.
- **The `cnn_v2w` warm-restart fallback (8 epochs from `run/last.pth`, cosine 3e-4 → 0) is NOT staged.**
  `train.py` already has `--init-ckpt` and `--lr`. But the kernel only copies `*.csv` / `*.npy` from the src
  dataset, so shipping `last.pth` (50 MB) needs a small change to `cnnv2_train.py` and `push.py`, plus
  `--warmup 200 --max-epochs 8 --name cnn_v2w` and a dataset re-version. That is about 15 min of work.
- No larger trunk, ordinal loss or player-balanced sampling tried.
- No orientation/habit or HD-share hand features. Those are stacker inputs, not CNN inputs.
- No temperature or prior correction applied to the npz files (T = 0.83 on calib per game is only reported).
- DDP for 2 × T4 not attempted (DataParallel was slower).

## Caveat for the stacker owner (calib set)

The calib players are not in any training gid of cnn_v2, but their games were part of the ival sample that picked
the checkpoint epoch (lowest per-game NLL, one choice among ≤ 12 epochs). That is selection, not fitting, and the
bias is negligible, but calib is not 100% untouched by cnn_v2.

## Files

- Code: `src/cnn_v2/{common,train,infer,selftest,bench}.py`; Kaggle: `kaggle/cnn-v2/{cnnv2_train.py,push.py,kernel-metadata.json}`.
- Trial folder: this `notes.md`; `check_outputs.py` (contract/coverage checker, dev-only diagnostics);
  `selftest_cpu.txt`, `bench_pc.txt`; pilot `pilot_train.log`, `pilot_history.json`, `pilot_infer.log`,
  `pilot_attempt1_fp16.log`, `pilot_dev_eval.txt`; Kaggle `kaggle_probe1_log.txt`, `kaggle_probe2_log.txt`,
  `push_*.log`, and (after the run) `kaggle_full_log.txt`, `full_history.json`, `full_train.log`, `dev_eval.txt`.
- Predictions (git-ignored): `data/preds/cnn_v2/cnn_v2_{dev,holdout,test,calib}.npz`, `cnn_v2_sym0_dev.npz`;
  pilot `data/preds/cnn_v2/pilot/`; full-run checkpoints `data/preds/cnn_v2/run/{best,last}.pth`.
- npz arrays: `gid` int64, `logp` float32 [N,10] (8-sym TTA mean of log-softmax, renormalised, T = 1),
  `logp_sym0` (identity only), `n_moves`, `label` (−1 on test).
- Kaggle: dataset `haoping6028/aicup2026-go-packed` (static arrays; permove reuses it), dataset
  `haoping6028/aicup2026-go-cnnv2-src` (code + small CSVs + run_config.json), kernel
  `haoping6028/aicup2026-go-cnnv2-train` (v1, v2 probes; v3 full run).
