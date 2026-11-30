# rank-028: a 20 × 128 per-move model, chained over two Kaggle sessions, added to the stack

- **Date:** 2026-11-16 (plan and pre-registration written 11:15, before any code change or result)
- **Track:** rank (競賽二)
- **Ask (user, 2026-11-16):** "yes, prepare the 20×128 per-move run"; then, asked whether one session is enough, chose
  **"Chain 20×128"**: two back-to-back sessions after the 2026-11-21 08:00 quota reset.
- **Status:** prepared and verified on the PC (sections 4a–4d). Nothing pushed; no Kaggle quota spent. Waiting for the 2026-11-21 08:00 reset (runner `kaggle/permove/chain_d20.sh`).

## 1. Why, and what it can be worth

- The per-move model is the stack member with a measured slope that has not flattened: 6 × 96 (13.2M samples, PC) dev
  0.552 → 10 × 128 (117M samples, 2 × T4, 480 train-min) 0.593 alone (rank-015 notes, evaluations 2 and 3). Its
  calibration-player rank CE was still falling at the end: 2.0125 (48.6M samples) → 1.9759 (117.0M).
- Stack gains carried to public about 1 : 1 (S005 +0.042 public / +0.025 dev, S006 +0.029 / +0.030, S008 +0.028 / +0.028).
- One session gives a 20 × 128 model only about 60–70M samples (half the rate of 10 × 128), which would likely tie the
  current member; hence two sessions, about 130–145M samples.
- **Expected gain on the final score: +0.003 to +0.01, unmeasured** (how much a better member adds inside the stack and
  after direction A is not known). Below the +0.01 bar that rank-011's protocol sets for a new lever after holdout;
  the user approved the lever with this estimate stated.

## 2. Run design (fixed now)

- Model: rank-015 `PerMoveNet`, **20 blocks × 128**, pch 64, gpool every 4th block; batch 512 per GPU, AdamW lr 1e-3,
  wd 0.01, HD planes on, all 698,408 HD ≤ 1 training games of train_v2 minus the 400 calibration players; monitor on
  32,768 calibration-player positions every 20 min; checkpoint every 30 min. Identical to the 10 × 128 run except
  the depth and the length.
- **One time-driven schedule over both sessions** (warm-up 3 %, cosine to 1 % of peak, over the TOTAL train-min).
  Session 1 stops at its own budget and saves the full state; session 2 resumes it and runs to the end of the schedule,
  then does all inference.
  - Session 1: about 620 train-min (12 h Kaggle limit, guard 11.3 h).
  - Session 2: about 540 train-min, then own-move inference (dev full, test, holdout full, calib full) and opponent-move
    inference (dev core, test, calib pool, holdout core) on both GPUs.
  - Exact minutes are set from the measured rate before the push and written here.
- Checkpoint rule (as rank-015): the final model, unless its calibration rank CE is more than 0.01 worse than the best.
- Quota: about 22.6 h of the 30 h week; a rescue inference kernel (from session 2's checkpoint) fits in the rest.

## 3. Evaluation plan (pre-registered)

- **Products:** own-move calibrator fitted on the calibration players under tag `permove_d20` (train_v2 only, as rank-015);
  `permove_d20_{dev,calib,test,holdout}.npz`; opponent files `permove_d20_opp_*` with the own calibrator applied unchanged.
- **Model check (no dev):** calibration-player rank CE of the chosen 20 × 128 checkpoint against 1.9759.
- **Stack refit, one variant only: add the model as a third member** (equal-weight average, as A3):
  permove = [Kaggle 10 × 128, PC 6 × 96, 20 × 128]; permove_opp = [PC 6 × 96, Kaggle 10 × 128, 20 × 128]. ord_tau, the same
  λ selection, the same folds and seeds; every product under a new tag (the frozen files are not overwritten).
- **Dev read (one):** the refitted stack's out-of-fold dev prediction, stack alone and stack × A (A = S018's,
  `LL_dev_e2dp.npz`), draws 0–7, paired to the frozen stack (player bootstrap).
- **Calib:** the dev-only fit applied to calib, stack × A with `LL_calib_e2dp.npz`, paired.
- **Pass:** stack × A paired gain on dev ≥ one paired SE AND calib paired gain > 0. Then candidate C7 = the new final
  stack (dev + calib fit, as the frozen one) × A on test, answers counted against S018. Holdout is read once after C7
  exists, nothing chosen from it. Whether C7 replaces S018 is the final-upload rule's call (rank-025 4c, unconfirmed).
- If the pass rule fails, S018 stays.

## 4. Preparation log

(below)

### 4a. Chained kernels built (2026-11-16, implementation worker; independent verification running)

- `src/permove/train.py`: `--schedule-min` (LR horizon in cumulative train-min), `--resume` (model, optimizer, GradScaler,
  step, seen, cumulative time, history, best bookkeeping), `state.pt` / `session.json` only when a new flag is given;
  `choice.json` only when the schedule is complete. Sampler seed `seed + 1000·rank + 100000·sessions`.
- `kaggle/permove/build.py`: modes `chain1` / `chain2` (chain2 reuses session 1's precision, layout, GPU count and bench
  rate; 8 inference jobs split by positions, 11.14M / 10.94M); `calib_pool_gids.txt` staged; `kernel/` and
  `kernel-infer/` protected. Kernels `kaggle/permove/kernel-d20-s1`, `kernel-d20-s2` (slugs
  `aicup2026-go-permove-d20-s1` / `-s2`, s2 `kernel_sources` = s1). Runner `kaggle/permove/chain_d20.sh`
  (re-entry `start|wait1|s2|wait2`), not run.
- **Minutes (`plan_minutes.txt`): session 1 = 620, session 2 = 540, schedule 1160 train-min**; wall estimates 11.0 h /
  10.8 h (guard 11.3 h, Kaggle limit 12 h); about 120–139M samples at the assumed half rate (10 × 128: 117M).
  Session 1 must reach ≥ 599 train-min for session 2 to finish the schedule.
- PC dry runs (logs in this folder): existing train / infer dry runs unchanged (exit 0); chained dry run 16/16 checks
  (resume step 490 = saved 490; train-min 1.0009 → 2.0015; LR ratio across the resume 0.996; final LR 1 % of peak; all
  8 inference outputs on the intended gid sets); `resume_test.log` on the GPU in fp32, fp16 and fp16 NHWC.
  Protected per-move files unchanged (`sha256_before.log` = `sha256_after.log`). Nothing pushed or versioned on Kaggle.
- Not testable locally: resume under 2-GPU DDP on Kaggle; a `.pt` inside a kernel output mounted as `kernel_sources`;
  whether Kaggle keeps the output of a session that ends in ERROR; the real 20 × 128 T4 rate.

### 4b. Independent verification and two fixes (2026-11-16 13:20)

- Fresh-context verifier: 8/8 checks PASS (backward compatibility incl. byte-identical train / infer kernels from HEAD
  vs the new build.py; resume by code reading; chain2 finds s1's output by searching for `run/session.json`; guard
  arithmetic recomputed; metadata; `chain_d20.sh`; 17/17 protected hashes; no push). Not testable locally: DDP resume
  on 2 × T4, the 2-GPU inference split.
- Fixed two of its risks:
  - chain2 now writes `run/INCOMPLETE.json` when the schedule did not complete (training failed or the guard cut it),
    and `chain_d20.sh` exits 3 with a warning if that file exists or `run/choice.json` is missing, so features from an
    unfinished model cannot pass as final.
  - `wait_kernel` gives up after 13 h without COMPLETE / ERROR (returns 2) instead of polling forever.
- Kernels regenerated with the runner's own build commands; both compile; chained dry run again 16/16 PASS
  (`dryrun_chain_after_fix.log`).
- Open risks (accepted): session 1 must reach ≥ 599 train-min for session 2 to finish the schedule; a crash after a new
  best.pt but before the next 30-min state leaves session 2 a stale best CE; build.py now needs
  `pc_opp/calib_pool_gids.txt` in every mode.

### 4c. Stack refit pipeline built and dry-run (2026-11-16, implementation worker; scripts in `post/`)

- `src/stacker.py`: `--out-tag` for devcv (outputs `…__<tag>.npz`, refuses existing tagged files); without it nothing
  changes (`post/check_outtag.log`). Scripts: `post_calib.sh` (own calibrator on the calibration players, opponent files
  with it unchanged, `check_outputs`; refuses frozen tags / existing outputs), `refit.sh STEP` (feat_a … dev2calib, each
  under 9 min, each guarded), `members.py`, `build_final.py`, `dev2calib.py`, `score.py`, `adapter.py`, `candidate.py`,
  `candidate.sh`, `RUNBOOK.md` (the 2026-11-22 sequence).
- **Dry run with a fake member** (a byte-identical copy of the 10 × 128 features as the "new" model): every step exit 0,
  about 31 min CPU. The frozen references reproduce (dev 0.6774 / 0.7754, calib 0.6749 / 0.7733) and the writer
  reproduces S018 byte for byte (sha256 8cd6393b…). Dry results, frozen → dry, stack × A: dev −0.0011 ± 0.0017, calib
  −0.0003 ± 0.0014 (a duplicate member re-weights the average; pass test FAIL, as expected). Refusal guards shown.
  73 protected files unchanged; all 32 dry products deleted (`post/dry_deleted.txt`); `dev_evals.tsv` gained one row
  labelled as the pipeline dry run.
- **Pre-registered fix (written before any real result):** the dry calib fit stopped at the project's 500-iteration
  L-BFGS-B cap (`ok False`; the frozen s7 fit had converged at 479). `post/dev2calib.py` now runs to convergence, up to
  the original 2000 iterations; a fit that converges under 500 is unchanged by this.
- Run times (s): post_calib 139, feat 372 + 297 + 158, cv 260 + 158, combine 38, final 269, dev2calib 108, score 20,
  candidate 16.

### 4d. Independent verification of the refit pipeline, and fixes (2026-11-16 ~14:40)

- Fresh-context verifier: 8/8 PASS. Nothing can write a frozen product (every output path checked, including through
  stacker's final / write_candidate / devcv); members and procedure equal the frozen model apart from the appended
  member (λ 1e-4, α 0.0352, 156,000 rows / 909 players); the calibrator is fitted on the calibration players only, the
  opponent files reuse it; score.py reproduces the frozen numbers with a player bootstrap on draws 0–7; the frozen stack
  through the candidate writer reproduces S018 byte for byte; 73/73 protected hashes unchanged.
- Fixed from its findings:
  - RUNBOOK 2h now expects `ok: True` (dev2calib runs to convergence) and warns that the step may take up to ~1 h on
    the throttled CPU (run it outside a 9-min tool timeout).
  - `candidate.sh` refuses unless `post/<TAG>_score.txt` ends its PASS TEST line with `-> PASS` (FORCE=1 overrides only
    by an explicit decision); tested against a passing line and against the dry run's FAIL line.
  - RUNBOOK member-line check wording.
- Test of the shipped `dev2calib.py` on the FROZEN model (writes a temporary `stack_dev2calib_20261110.npz`, compared
  with the frozen `stack_dev2calib.npz`, then deleted): **reproduces the frozen calib stack exactly** (max abs diff 0.0; fit nit 479, `ok: True`; balanced 0.6809 as s7), 106 s; temporary output deleted. Log `post/check_dev2calib_frozen.log`.
- Accepted low risks: devcv logs its dev_evals row before saving the oof (a crash in between, then a re-run, would log
  a second row); the R28dry row stays in `dev_evals.tsv`.

### 4e. Two-process DDP resume tested locally (2026-11-16 15:20; no Kaggle quota)

- The user asked about Colab instead of this week's Kaggle quota. Free Colab has one GPU and no kernel-to-kernel
  input, so it cannot test the two Kaggle-only risks; not used. Instead the DDP code path was tested on the PC CPU.
- `src/permove/train.py`: with `--device cpu` and WORLD_SIZE > 1, the process group is gloo (init method from
  `PM_DIST_INIT`, e.g. a `file://` rendezvous, because torchrun's rendezvous and TCPStore fail on this Windows build);
  DDP gets `device_ids=None` on the CPU. The GPU path (NCCL, Kaggle) is unchanged.
- Test (`ddp_cpu_resume_test.log`; two processes launched by hand, tiny 2 × 32 model, batch 32 per process):
  - session 1: world 2, stopped at step 312, seen 19,968 (= 312 × 32 × 2), train-min 1.0018, `state.pt` +
    `session.json` written, `complete: false`, no choice.json;
  - session 2 (`--resume`): both processes load the state (the load is outside the rank-0 branch, map_location cpu);
    resumed at step 312 / seen 19,968 / train-min 1.0018; LR 5.276e-4 against the last 5.301e-4 (continuous); ended at
    step 621, seen 39,744, train-min 2.0007, LR 1.0e-5 (1 % of peak), `complete: true`, choice.json written.
- Still untested: NCCL itself, and session 2 reading session 1's output through Kaggle's kernel input.
