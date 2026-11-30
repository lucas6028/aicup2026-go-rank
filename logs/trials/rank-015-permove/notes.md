# rank-015: per-move rank model trained on our labels (rank-conditioned policy + rank head)

- **Date:** 2026-11-09
- **Track:** rank (競賽二)
- **Owner:** permove (team member, rank-011 protocol binding)
- **Question:** a per-move model trained on AI CUP labels and train_v2 players scores every own move. Does it give more
  per-question level evidence than per-game models or zero-shot humanSL (rank-008: 0.508)?
- **Origin:** rank-006 techniques 1–3 (option B: our own rank-conditioned policy) and rank-008 (the zero-shot version
  with squeezed dan levels).

## Design (fixed before any dev result)

**Samples:** each sample is (training game, own move t), drawn uniformly over all own moves of the training games,
with one random dihedral symmetry per sample. The target player is to move in state t.
- Boards are rebuilt on the GPU from `train_moves.npy` / `train_cap.npy` (`src/permove/board.py`). Stone i is on
  states i+1 … cap[i].
- One gather of moves 0..t, then a scatter_add, gives 8 history states × own/opp.

**Input planes (26), player-relative:**
- own/opp stones for states t … t−7 (16);
- one-hot of moves t−1 … t−5 (5);
- ones;
- colour (1 if the target is white);
- t/300;
- HD[1] flag and HD[n≥2] flag (`--use-hd 1`, from `data/train_hd.csv`, rank-016). Both stay 0 unless the model
  was trained with HD. Test has only HD 0/1.

**Data, amendment A1 (2026-11-09 09:35):** HD≥2 games are left out of training, the calibration set and the
pools. Their records lack the handicap stones, so the boards are wrong, and test has none.

**Trunk:** pre-activation ResNet, default 10 blocks × 128 ch (`--blocks/--ch`). Every 4th block carries a
KataGo-style global-pooling bias. Precision is fp16 autocast on the T4. The GTX 1660 Ti has no tensor cores and runs
fp16 7–10× slower (cnn's measurement), so `--amp` is chosen by `bench.py` there.

**Generative heads:** a shared 3×3 conv gives P (64 ch). Per level l, logits_l = lin_l(P) + out_l(relu(hid_l(P))),
where lin_l is a 1×1 conv 64→1 and hid_l/out_l is a private 1×1 MLP 64→8→1 (one grouped conv for all 10 levels).
Occupied points are masked with −1e4 in fp32. There are no passes in the data (rank-010 audit), so the policy is
361-way. Loss: CE of the played move under the head of the game's true level.

**Rank head (discriminative):** MLP(trunk features at the played point, P at the played point, global mean+max of
the trunk) → 10 logits, CE on the level.
- It does **not** see the generative log-probs, so "gen" and "disc" stay separate evidence. "Both" is the
  calibrator's (and the stacker's) job.
- Loss weight λ = 1.

**Optimiser and schedule:** AdamW, lr 1e-3, wd 0.01 on weights, grad-clip 1. The schedule is driven by wall-clock
time: warm-up over the first 3 % of the budget, then cosine down to 1 %. A run fills a fixed budget whatever its
throughput.

**Calibration players:** 40 train_v2 players per level, held out of training (`calib_players.csv`, SHA-256
`53c1852d1f41c67f279c55fc1ea418d78f02cba579b37533708e7ebd80cc411c`; rule in `src/permove/data.py`).
- Selection: seed 15, among train_v2 players with ≥ 20 **HD≤1** games of one colour, which is the dev/holdout rule.
  The question colour is the one with more such games.
- A first list (SHA 027bfae7…f6f2) counted all games. One of its players had no HD≤1 game in their colour. It was
  replaced at 09:40, before anything was fitted on it. Only the untrained smoke test (#0) used it.
- Calibration core pool: ≤ 30 HD≤1 question-colour games per player (seeded per player), 20–30 games each,
  11,490 games in total.
- They are used for all in-training monitoring and to fit the calibrator. Dev is touched only at the planned
  evaluations listed below.

**Per-game outputs (`src/permove/infer.py`):** every own move is scored, test included (target colour =
`color_k`). F = 53 features per game:
- `gen_ph{0,1,2}_l`: summed log P(played | l) for t < 50, 50 ≤ t < 150, t ≥ 150 (30);
- `rank_l`: summed rank-head log-softmax (10);
- `ent_l`: summed entropy of each head (10);
- `n_ph{0,1,2}`: scored moves per phase (3).

**Calibrator (`src/permove/calib.py`):** fitted on question sums of test-like draws of the calibration players
(`evalkit.draws_for_players`, R = 100, 40 per level, ≤ 30 games per player), by minimising question CE.
- Three forms, pre-registered:
  - gen: z = a·S + b_l·N
  - disc: z = c·R + b_l·N
  - both: z = a·S + c·R + b_l·N
- Per-game `logp` = log_softmax(z_game), so summing over the question's games is exact up to a constant.
  **Score with `agg='sumlogp'`**: evalkit's default is the mean, which changes the effective temperature.
- `logp` = **both**, pre-registered as the primary output. `logp_gen` and `logp_disc` are stored next to it.

## Leak guard

`train.py` prints this guard at every start, and the run aborts on any overlap. Output, smoke run (08:50, first calibration list, HD≥2 still included):
```
calib_players.csv sha256 027bfae7939fb398afa1910deb1f2995f965129551629a583fb8614f1e64f6f2
leak guard: training games 728014 of 6592 players; calib games 76185 of 400 players; train∩dev 0, train∩holdout 0, train∩calib 0, calib∩(dev∪holdout) 0
evalkit.assert_no_leak(train gids, dev/holdout) and (calib gids, dev): OK; train gids ⊂ evalkit.train_gids()
```
After A1 and the new calibration list, the full training set is 698,408 HD≤1 games and the calibration set
76,047 HD≤1 games (CPU check, 09:40). Each run's own guard lines are quoted in its section below.
- The training players are the 6,992 train_v2 players (players_v2.csv SHA-256 d700699b…eb867) minus the 400
  calibration players.
- `calib.py` re-runs `assert_no_leak(calib gids, 'dev'/'holdout')` before it fits anything.

## Board reconstruction check (`src/permove/check_board.py`)

- 2,000 random training positions on CPU, among them the 20 shortest and 20 longest games, t from 0 to 444, and
  9,427 stones removed before t: **0 mismatches** with `go_data.render_tutorial`. That function is itself bit-exact
  with the official parser (rank-010).
- All 8 symmetries are consistent: planes, label and legal mask go through the same permutation, with 0
  inconsistencies.
- The label is always a legal (empty) point.

## Pilot (PC, ≤ 60 min under gpu.lock)

**Pass criteria (written before the run):**
1. On the calibration-player monitor set, gen CE and rank CE both fall from step 0.
2. The true-head advantage (mean CE under the other 9 heads − CE under the true head) is > 0.
3. The per-question dev score is clearly above chance: balanced > 0.25. Always-A scores 0.174 and uniform random
   about 0.17.

### What ran (2026-11-09 09:42–10:25, GTX 1660 Ti under gpu.lock; PC CPU power-throttled at about 31 %)

**Attempt 1 (`pilot.sh`)** was stopped after its bench. In fp32 the 1660 Ti trained 6×96 at only 195 pos/s, 12× slower
than inference.
- **Cause** (`profile_step.py` → `profile_step.log`): channels_last (NHWC). The same 6×96 step at batch 512:

  | layout | precision | train | forward |
  |---|---|---|---|
  | NHWC | fp32 | 224 pos/s | 737 pos/s |
  | NHWC | fp16 | 168 pos/s | 548 pos/s |
  | NCHW | fp32 | **898 pos/s** | 1,845 pos/s |

- So NCHW is the default now, and `bench.py` measures amp × layout on whatever GPU it runs on. The Kaggle kernel
  runs it first and uses the fastest pair.
- fp16 is slow on the 1660 Ti because it has no tensor cores; cnn measured 7–10× slower.
- Board rebuild alone: 28,700 pos/s at batch 512 (`pilot_bench.log`). It is never the bottleneck.

**Attempt 2 (`pilot2.sh`)**, all on HD≤1 games with the HD planes on:
- Model: 6×96 trunk (1.26M params), fp32, NCHW.
- Training: 24 train-min on 200,000 random training games (22.3M own-move positions), batch 512, 1,811 steps,
  0.93M samples. Measured 590–700 pos/s end to end, including the board rebuild and Python on the throttled CPU.
- Inference: the calibration core pool (11,490 games) and the dev core pool (14,091 games, A1 pools), at 30 seeded
  own moves per game. Speed 2,272 and 2,624 pos/s.
- The first dev inference crashed on an empty A1 pool entry (NaN in `pools_v2.csv`). It was fixed and re-run at
  10:21–10:24 under a fresh lock.
- Leak guard of this run (`pilot_train.log`):
  ```
  calib_players.csv sha256 53c1852d1f41c67f279c55fc1ea418d78f02cba579b37533708e7ebd80cc411c
  leak guard: training games 698408 of 6559 players; calib games 76047 of 400 players; train∩dev 0, train∩holdout 0, train∩calib 0, calib∩(dev∪holdout) 0
  evalkit.assert_no_leak(train gids, dev/holdout) and (calib gids, dev): OK; train gids ⊂ evalkit.train_gids()
  ```

### Monitor on the calibration players (8,192 fixed positions)

Columns: ce_true = generative CE under the true head; adv = true-head advantage; rce/racc = rank head CE and
accuracy; gacc = per-move argmax of the generative evidence.

| train-min | ce_true | adv | top-1 | rce | racc | gacc |
|---|---|---|---|---|---|---|
| 0 | 5.472 | −0.0003 | 0.009 | 2.301 | 0.096 | 0.109 |
| 3.8 | 2.488 | 0.0021 | 0.378 | 2.492 | 0.104 | 0.100 |
| 7.9 | 2.268 | 0.0059 | 0.412 | 2.250 | 0.129 | 0.111 |
| 11.8 | 2.185 | 0.0041 | 0.428 | 2.388 | 0.120 | 0.110 |
| 15.8 | 2.078 | 0.0077 | 0.445 | 2.163 | 0.144 | 0.108 |
| 19.9 | 2.023 | 0.0079 | 0.451 | 2.150 | 0.153 | 0.105 |
| 24.0 | 2.003 | 0.0081 | 0.457 | 2.148 | 0.156 | 0.110 |

- **Train vs unseen players at the end:**
  - Training-batch losses at the low-lr end: gen 2.007, rank 2.135.
  - Calibration players: 2.003 and 2.148.
  - So there is no overfitting gap yet.
  - The rank head was noisy at high lr (2.49 and 2.39 are above ln 10 = 2.303) and settled as the lr fell.

### Calibration fit (calibration players, R = 100 draws, in-sample)

| form | a | c | question CE | balanced | expscore | argmax |
|---|---|---|---|---|---|---|
| gen | 0.298 | — | 2.003 | 0.325 | 0.324 | 0.318 |
| disc | — | 0.0225 | 1.633 | 0.472 | 0.474 | 0.469 |
| both | 0.068 | 0.0214 | 1.629 | 0.474 | 0.476 | 0.470 |

### Dev scores

Setup: evalkit A2 draws, `make_draws('dev')` = 200 draws × 380 questions (38 per level, core pool), 12.41 games
per question; pools SHA-256 `ad83752b…594d`; agg = `sumlogp`. Log: `pilot_calib_score.log`.

| variant | balanced (primary) | expscore | argmax | per level (balanced) D … 6D |
|---|---|---|---|---|
| gen | 0.346 ± 0.011 | 0.347 | 0.337 | .63 .44 .32 .27 .25 .25 .26 .24 .37 .43 |
| disc | 0.476 ± 0.010 | 0.475 | 0.475 | .69 .56 .50 .40 .38 .34 .39 .38 .51 .61 |
| **both** | **0.478 ± 0.010** | 0.477 | 0.477 | .71 .57 .51 .40 .38 .35 .39 .36 .50 .62 |

**Ceiling probe**, balanced, fixed games per question (same players):

| variant | n = 5 | 10 | 15 | 20 |
|---|---|---|---|---|
| gen | 0.315 | 0.346 | 0.366 | 0.373 |
| disc | 0.427 | 0.474 | 0.495 | 0.504 |
| both | 0.432 | 0.477 | 0.498 | 0.506 |

### Reading against the pass criteria

**All three pass.**
1. Both losses fell.
2. adv = +0.008 nats/move, against an SE of about 0.002.
3. Dev balanced 0.478 ≫ 0.25.

What the pilot shows:
- **The model is small, short-trained and sees only 30 of about 111 own moves per game, yet it is close to the
  references already.**
  - Dev balanced is 0.478, against 0.508 for the rank-008 humanSL zero-shot LR and about 0.53 for the old CNN on seen
    players.
  - **The calibration-player score matches dev** (0.474 in-sample vs 0.478 on dev). So the held-out train_v2
    players are a faithful proxy for dev. They can be used for monitoring and calibration without touching dev.
- **The curve is not flat.** It rises +0.074 from 5 to 20 games, and +0.03 from 10 to 20, so more moves still
  help. Scoring every own move (3.7× more than the pilot) is expected to add.
- **The discriminative head carries almost all the signal at this training length.** The generative evidence
  (0.346) adds only +0.002 to it. A rank-conditioned policy needs a well-trained policy before the per-level
  differences show. Whether more training changes that is the main question for the Kaggle run.
- **Per level, the middle (A … 4D) is weakest** (0.34–0.40), the extremes best. The dan squeeze of rank-008 is
  only partly fixed at this size.

### Decision

Go to the Kaggle T4 run, with the pre-planned settings:
- 10×128 trunk, all training data, 2×T4 DDP, about 8 h;
- every own move scored on dev/holdout full pools, test and the calibration players;
- no hyper-parameter changed because of dev.

Added after the pilot, with no dev result involved:
- `best.pt` is saved whenever the calibration-player rank CE improves.
- The kernel uses the final model unless its calibration rank CE is more than 0.01 worse than the best one.
  This guards against late overfitting of player styles and is decided on train_v2 players only.
- The monitor set is 32,768 positions.

## Dev evaluations (every one is logged here)

| # | date | model / run | variant | agg | balanced (primary) | expscore | argmax | note |
|---|---|---|---|---|---|---|---|---|
| 0 | 11-09 09:15 | smoke: untrained 2×32 net, 77 CPU steps, 2 moves/game, OLD pre-A2 draws (400 q) | gen / disc / both | sumlogp | 0.170 / 0.165 / 0.170 | 0.178 / 0.174 / 0.178 | 0.168 / 0.137 / 0.168 | pipeline check only; chance level as expected; not re-scored on A2 (untrained model, no information) |
| 1 | 11-09 10:30 | pilot: 6×96, 24 min PC, 0.93M samples, 30 moves/game, dev core (A2 draws 200×380, pools ad83752b) | gen / disc / **both** | sumlogp | 0.346 / 0.476 / **0.478** (±0.010) | 0.347 / 0.475 / 0.477 | 0.337 / 0.475 / 0.477 | pre-registered pilot check; plus the n=5/10/15/20 curve (both 0.432/0.477/0.498/0.506) |

## Kaggle full run (plan; approved by the leader 2026-11-09 ~10:40, ≤ 9.5 GPU-h wall)

**Kernel:** `haoping6028/aicup2026-go-permove-train`, built by `kaggle/permove/build.py --mode train`, script type,
2 × T4.
- Datasets: `aicup2026-go-permove-src` (code + small CSVs, mine) and `aicup2026-go-packed` (cnn's arrays,
  read-only).

**Steps:**
1. `bench.py` picks the fastest amp × layout for 10×128 on the T4.
2. DDP scaling check. `train.py --bench 300` runs on 1 GPU and then with DDP on 2. DDP is used only if it reaches
   ≥ 1.4× the single-GPU rate (leader's condition). The decision goes to `scaling_decision.txt`.
3. Training:
   - 10×128 trunk, batch 512 per GPU, AdamW lr 1e-3, time-driven cosine schedule;
   - all 698,408 HD≤1 training games, HD planes on;
   - budget = min(480 min, 9.4 h − setup − inference estimate − 10 min). The inference estimate comes from the
     measured inference rate;
   - monitor on 32,768 calibration-player positions every 20 min, `ckpt.pt` every 30 min;
   - `best.pt` is saved whenever the calibration rank CE improves. Pre-registered checkpoint rule: final model,
     unless its calibration rank CE is > 0.01 worse than the best.
4. Inference on every own move, both GPUs in parallel.
   - Sets: dev full (52,748 games), test (10,000), holdout full (44,062), and the calibration players' full
     listed-colour HD≤1 pool (43,337 games, the superset the stacker asked for).
   - About 16.7M positions in all.

**Rescue:** `build.py --mode infer` writes `kaggle/permove/kernel-infer/` (kernel
`aicup2026-go-permove-infer`). It reruns step 4 from the training kernel's saved checkpoint, if training finished
but inference did not.

**Before push:** a CPU dry run of the generated kernel (`kaggle/permove/dryrun.py` → `kernel_dryrun.log`), with a
fake /kaggle/input, a tiny model and 40 games per set.
- The first dry run found a cp950 print crash in the leak-guard line. It was fixed: ASCII logs and
  `PYTHONUTF8=1`.
- A GPU dry run on the 1660 Ti (`dryrun.py --gpu`, `kernel_dryrun_gpu.log`) checked the single-GPU path: bench
  parsing, precision flags and the inference-rate estimate. It found a second bug: with a guard smaller than the
  inference estimate, the training budget went **negative**, and `train.py` then never stopped (frac < 0 < 1).
  - Fixed. `train.py` asserts budget > 0, and the kernel floors the budget at 30 min with a warning.
  - The run was killed by process-tree kill; the lock was released.
- The first push (10:37) was refused with "Maximum batch GPU session count of 2 reached", because cnn and humansl
  were running. The leader gave permove the next slot. The retry loop was paused while the fix above went in.
- **Pushed** 2026-11-09 11:12:26: `aicup2026-go-permove-train` v1, code dataset v3. The guard ends the run by about 20:40.

### Final dev evaluation, pre-registered 2026-11-09 11:25, before any full-run result

- **Model:** the checkpoint chosen by the kernel's `run/choice.json`, under the rule above.
- **Features:** every own move. Check that `moves_per_game == 0` in every feature npz.
- **Calibrator:** `calib.py` with R = 100 draws of the calibration players. Forms gen, disc, both, with **both the
  primary `logp`**.
- **Dev scoring, once per variant:**
  - setup: `agg='sumlogp'`, `make_draws('dev')` = A2 draws (200 × 380, core pool), pools SHA `ad83752b…594d`;
  - primary = balanced decoding, with expscore and argmax beside it, ± player-bootstrap SE;
  - plus the n = 5/10/15/20 curve.
- **No further variant will be scored on dev.** Any new idea is tried on calibration-player draws first: an
  N-dependent temperature, phase features, opponent moves. If one is then scored on dev, it is logged as an extra
  evaluation in the table.
- **Holdout:** only `permove_holdout.npz` is written. It is not scored, which is the leader's job.

**Watch criteria for the first hour of the run:**
- the scaling decision line appears;
- the first eval is finite, with no NaN (fp16 has never trained on real boards before this run);
- `ce_true` falls and `rce` drops below 2.30 within about 20–40 min;
- `ckpt.pt` appears by about 45 min.

**Fallbacks:**
- ERROR in the first hour: re-push with `build.py --force-gpus 1`, which skips the DDP check.
- ERROR after a checkpoint exists: run the rescue kernel `build.py --mode infer`.
- 11:30: the rescue kernel (`--mode infer`) passed a CPU dry run (`dryrun.py --infer` → `kernel_dryrun_infer.log`).
  It found the checkpoint through the fake training kernel's `run/choice.json` and scored all four sets.
  `--force-gpus 1` (skip the DDP check) has been added to `build.py`; it has not been pushed.
- 11:21: the PC GPU started a second permove model, **rank-019-permove-pc** (leader's suggestion). Details are in its
  own notes.
| 2 | 11-09 18:45 | rank-019 PC 6×96, 320 train-min (13.2M samples), all own moves, dev core (A2 200×380, pools ad83752b) | gen / disc / **both** | sumlogp | 0.491 / 0.542 / **0.552** (±0.012) | 0.490 / 0.538 / 0.550 | 0.486 / 0.538 / 0.550 | rank-019's pre-registered single evaluation; curve both 0.516/0.554/0.569/0.579 |
| A5 | 11-09 19:30 | rank-019 frozen, OPPONENT moves only, dev core (A2, pools ad83752b) | both (unchanged calibrator) | sumlogp | **0.590** (±0.011) | 0.587 | 0.588 | A5 information-only evaluation (rank-019 notes) |

## Kaggle full run: results (kernel v1, 11:12 → 19:50 local; the kernel log is in UTC)

**Wall time:** 8.62 h on 2 × T4.
- setup + bench + DDP check: 8.1 min
- training: 491 min wall for 480 train-min
- inference: 26.2 min

Logs: `kaggle_kernel.log`, `kaggle_train.log`, `kaggle_history.json`, `kaggle_bench.log`,
`kaggle_scaling_decision.txt`, `kaggle_infer_gpu{0,1}.log`, `kaggle_choice.json`.

**T4 throughput** (`bench.py`, 10×128, batch 512, single T4):

| precision | layout | train | inference |
|---|---|---|---|
| **fp16** | **NHWC** | **2,386 pos/s** | **7,003 pos/s** |
| fp16 | NCHW | 1,814 | 5,745 |
| fp32 | NCHW | 815 | 2,512 |
| fp32 | NHWC | 509 | 1,347 |

- Best on the T4: fp16 + NHWC. That is the opposite of the 1660 Ti, which has no tensor cores.
- **DDP scaling check:** 1 GPU 2,093 pos/s, 2 GPUs 4,377 pos/s, ratio 2.09 ≥ 1.4, so training ran on 2 GPUs.
- Real inference rate: 6,200–6,800 pos/s per T4.

**Leak guard** (printed three times, at each `train.py` start):
```
calib_players.csv sha256 53c1852d1f41c67f279c55fc1ea418d78f02cba579b37533708e7ebd80cc411c
leak guard: training games 698408 of 6559 players; calib games 76047 of 400 players; train&dev 0, train&holdout 0, train&calib 0, calib&(dev|holdout) 0
evalkit.assert_no_leak(train gids, dev/holdout) and (calib gids, dev): OK; train gids subset of evalkit.train_gids()
```

**Training:** 114,223 steps, 117.0M samples (about 1.5 passes over the 77.8M training positions), 480.0 train-min.

**Monitor on 32,768 calibration-player positions:**

| train-min | ce_true | adv | top-1 | rce | racc |
|---|---|---|---|---|---|
| 19.8 | 1.836 | 0.0144 | 0.493 | 2.111 | 0.179 |
| 99.8 | 1.617 | 0.0251 | 0.539 | 2.040 | 0.195 |
| 199.7 | 1.565 | 0.0266 | 0.546 | 2.013 | 0.206 |
| 299.6 | 1.530 | 0.0324 | 0.557 | 1.999 | 0.211 |
| 399.5 | 1.513 | 0.0328 | 0.561 | 1.979 | 0.216 |
| 480.0 (final) | **1.507** | **0.0333** | **0.563** | **1.976** | **0.217** |

**Checkpoint:** the pre-registered rule chose `model.pt` (final rce 1.9759, best 1.9747 at step 99,843).

### Calibration (calibration players, R = 100, in-sample)

| form | a | c | question CE | balanced |
|---|---|---|---|---|
| gen | 0.110 | — | 1.482 | 0.560 |
| disc | — | 0.00432 | 1.299 | 0.606 |
| both | 0.0318 | 0.00370 | 1.287 | 0.614 |

### Dev evaluation (pre-registered, done once; `full_calib_score.log`)

Setup: A2 draws 200 × 380 (core), 12.41 games per question, pools `ad83752b`, `agg='sumlogp'`, every own move.

| variant | balanced (primary) | expscore | argmax | per level (balanced) D … 6D |
|---|---|---|---|---|
| gen | 0.5552 ± 0.0128 | 0.5524 | 0.5509 | .82 .61 .59 .51 .43 .36 .50 .44 .58 .70 |
| disc | 0.5856 ± 0.0117 | 0.5829 | 0.5765 | .80 .66 .65 .54 .48 .41 .51 .49 .62 .71 |
| **both** | **0.5928 ± 0.0121** | 0.5895 | 0.5848 | .81 .67 .65 .55 .48 .41 .52 .49 .63 .72 |

**Curve** (ceiling probe), balanced (expscore):

| variant | n = 5 | 10 | 15 | 20 |
|---|---|---|---|---|
| gen | 0.532 | 0.558 | 0.566 | 0.572 |
| disc | 0.545 | 0.587 | 0.601 | 0.608 |
| both | 0.562 (0.557) | 0.596 (0.591) | 0.606 (0.601) | 0.610 (0.605) |

### Reading

- **Size and training pay off.** 10×128 for 117M samples scores 0.593. That is +0.041 over the 6×96 PC model
  (0.552, 13M samples) and +0.115 over the pilot.
  - This is the best single-model dev number of the trial, above humanSL zero-shot (0.508) and the public-LB best
    (0.528).
- **Generative vs discriminative:** gen alone reaches 0.555. The true-head advantage grew to 0.033 nats/move.
  "Both" adds +0.007 over disc.
- **The curve flattens:** +0.034 from 5 to 10 games, +0.010 from 10 to 15, +0.004 from 15 to 20. At this model size
  the between-player spread is now the limit, not the number of moves.
- **1D–4D remain the weak band (0.41–0.52).** 2D is the hardest.
- **Own-move evidence only.** The A5 opponent-move result (0.590 with the smaller rank-019 model) suggests the
  stacker's own + opponent combination is the next lever. Per the leader, no 10×128 opponent inference was run.
| 3 | 11-09 20:05 | rank-015 Kaggle 10×128, 480 train-min (117M samples), all own moves, dev core (A2 200×380, pools ad83752b) | gen / disc / **both** | sumlogp | 0.555 / 0.586 / **0.593** (±0.012) | 0.552 / 0.583 / 0.590 | 0.551 / 0.577 / 0.585 | pre-registered final evaluation; curve both 0.562/0.596/0.606/0.610 |

**Coverage** (`full_check_outputs.log`): ALL OK. dev 52,748 / holdout 44,062 (written, not scored) / test 10,000 /
calib 43,337, a superset of `calib_pool.csv`. `n_moves` equals the own-move count everywhere. Post-run finished
at 20:06.
- `check_outputs.py` had a quadratic npz access, re-reading `z['n_moves']` per game, so the check took about
  12 min. Fixed afterwards; the results are unaffected.

## A6 lever 2: the 10×128 model on opponent moves (leader 20:30; protocol A6). Information-only dev score

**What ran** (`opp_run.sh`, 20:16–21:14 on the PC GPU under gpu.lock, 58 min):
- Model: frozen rank-015 `model.pt` (the checkpoint-rule choice).
- Moves: opponent moves (`infer.py --opponent 1`), fp32 NCHW, about 1,650 pos/s.
- Sets: dev core 14,091 / holdout core 13,471 / canonical calib pool 11,490 (SHA e4bf4c36…) / test 10,000;
  5.45M positions.
- Calibrator: rank-015's unchanged calibrator (`permove_calibration.json`) applied with `--apply-json`. No refit.
- Files: `data/preds/permove/permove_opp_{dev,holdout,test,calib}.npz`.
- Coverage (`check_outputs.py --opp 1`): ALL OK. Holdout written, not scored.

**Dev, scored once** (A2 draws 200 × 380, core, pools `ad83752b`, `sumlogp`, both):

| | balanced | expscore | argmax | per level (balanced) D … 6D |
|---|---|---|---|---|
| 10×128, opponent moves only | **0.6318 ± 0.0106** | 0.6277 | 0.6274 | .83 .71 .68 .58 .53 .43 .58 .58 .65 .76 |
| 10×128, own moves (above) | 0.5928 ± 0.0121 | 0.5895 | 0.5848 | |
| 6×96, opponent moves (A5) | 0.5902 ± 0.0110 | 0.5871 | 0.5880 | |

**Reading:** the A5 pattern holds at the larger size. The opponents' moves say more about the player's level than
the player's own moves (+0.039). Leakage caveats as in A5:
- opponent identity is unknown;
- shared games are ruled out (0 h64 duplicates);
- style memorisation is bounded by the small train-vs-calib rank-CE gap.
| A6 | 11-09 21:14 | rank-015 10×128 frozen, OPPONENT moves only, dev core (A2, pools ad83752b) | both (unchanged calibrator) | sumlogp | **0.632** (±0.011) | 0.628 | 0.627 | A6 information-only evaluation |
