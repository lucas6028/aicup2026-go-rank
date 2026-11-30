# rank-025: a 30-block identity encoder (the capacity step after d20 / w192)

- **Date:** 2026-11-16 (pre-registration written 00:45, before the push; nothing of a 30-block model has been seen)
- **Track:** rank (競賽二)
- **Ask (user, 2026-11-15/16):** "is it better to add Transformer as an option?", then "is there any higher priority",
  then "go ahead" to pushing a 30 × 128 val + xdev session on Kaggle this week.
- **Python:** `ai-cup-go\.venv\Scripts\python.exe -X utf8`, run from `Task2_Project/`.
- **Status:** closed 2026-11-16 07:00. **Gate failed** (section 5b): 30 blocks adds nothing on identity alone and nothing
  on calib in either composition. S018 stays; nothing uploaded; session 2 not pushed.

## 1. Why this, and what it can be worth

- Capacity has the best measured slope of the open levers. On calib, one member alone: 10 × 128 (`r_s7c`) 0.7468,
  20 × 128 (`r_d20`) 0.7545, 10 × 192 (`r_w192`) 0.7556 (rank-024 section 19). Depth bought it in less T4 time than width
  (val gallery 2.3 h against 2.9 h), so the next step is depth.
- S018's dev / holdout step (+0.0068 / +0.0083) bundled bigger encoders with exemplar scores (about +0.005 on calib by
  itself), so capacity alone is not confirmed on dev. **Expectation for this step: +0.002 to +0.004 on the score.** That is
  below the noise of 400 private questions (about ±0.02). It is taken because this week's Kaggle hours expire unused on
  2026-11-21 08:00 local otherwise.
- Ranked against the alternatives (chat of 2026-11-15): lock the final upload first (no GPU); this step; a gated
  move-sequence Transformer pilot on the PC; a new stack member not ranked (it does not fit nine days safely); a third
  seed of a same-size encoder dropped (dominated by this step; e5 did not beat e2d).

## 2. Recipe

- Identical to `sid_*_d20` except `--blocks 30`: 14 epochs, batch 256, lr 1e-3, wd 0.05, smoothing 0.1, seed 7,
  `--split-seed 2026` (same held-out games as every rank-024 member), `--crop 0.5`. 11.85M parameters.
- Smoke test on the PC (2026-11-16 00:37, fp16 path forced with `FORCE_AMP=1`, leave-dev-out mode, 40 steps at batch 64,
  then `infer.py --limit 300`): trains, evaluates, checkpoints and embeds without error. Output in the session scratchpad.
- Job lists: `kaggle/r24/jobs_enc_d30_s1.json` (this week). Session 2 gets its own file when (if) it is pushed.

## 3. Kaggle sessions (account haoping6028; one session at a time; two jobs per session, one per T4)

| session | kernel | GPU 0 | GPU 1 | estimate |
|---|---|---|---|---|
| 1, this week | `aicup2026-go-r25-d30` | `sid_xdev_d30` (7,349 classes) | `sid_val_d30` (6,452 classes) | about 4.7 h (xdev: 4.3 h training + embeddings) |
| 2, after the reset (only if section 4 passes) | | `sid_all_d30` (7,858) | `sid_xho_d30` (7,361) | about 5.2 h |

- Estimate from the d20 logs: 10 blocks 1,960 games/s, 20 blocks 1,155 games/s (val gallery, T4 fp16, two jobs side by
  side) give 3.6e-5 s per game per block, so 30 blocks about 820 games/s on val and 745 on xdev.
- Quota (API, `kaggle/r24/quota.py`) before the push: 22.45 h used, refresh 2026-11-21 00:00 UTC. After session 1 about
  27.2 h of the 30 h week. The API's `totalTimeAllowed` field reads 21,600 s; its meaning is unknown (it cannot be the
  weekly total). If it is a per-session cap, session 2 (about 5.2 h) is under it by about 0.8 h.
- xdev is trained before the val gate passes. That chooses nothing: nothing is read from xdev until the gate has passed.

| kernel / version | pushed | jobs | result |
|---|---|---|---|
| `aicup2026-go-r25-d30` v1 | 2026-11-16 00:42 (code dataset `aicup2026-go-r24-src` versioned 00:41, "rank-025 d30 session 1: xdev + val") | `sid_xdev_d30` (GPU 0), `sid_val_d30` (GPU 1), then embeddings of every training and test side | RUNNING at 00:42:36 and still at 01:11 (past the first held-out evaluation of both jobs by the estimate). The runner only fails the kernel after both jobs end, so a crash of one job shows only when the session ends. |

## 4. Pre-registration (fixed before any d30 result)

### 4a. Gate: calib only, validation gallery (`sid_val_d30`)

- Two compositions, declared now, no others: **G1 = d30 + w192** (d30 replaces d20), **G2 = d20 + w192 + d30** (added).
- Each is fitted exactly like `fit_e2dp.json` (rank-024 section 23): exemplar scores in the identity model, personal
  pairing profiles (threshold 0.8, kappa by the same calib grid), the same (a, c0) procedure, no direction B, frozen L1
  stack. Every fitted number comes from calib.
- Reference: e2dp on calib, CE 0.8191, expected score 0.7733.
- **Pass:** the composition with the lower calib CE has CE ≤ 0.8141 (at least 0.005 below e2dp) and calib expected score
  ≥ 0.7733. Otherwise **stop**: S018's setup stays, session 2 is not pushed for d30, and its quota goes to the Transformer
  siblings (if that pilot passes) or to nothing.
- Reported, not gating: held-out top-1 / NLL of `sid_val_d30` against `sid_val_d20` (top-1 0.3993 at epoch 14, best NLL
  3.4676).

### 4b. Dev read (one; only after the gate passes)

- The passing composition with its xdev members, leave-dev-out gallery, `run_chain.sh`-style chain, paired against dev
  read 7 (S018's setup, 0.7754 ± 0.0095). It needs only `sid_xdev_d30` (+ the existing xdev d20 / w192), so it can run
  before session 2.

### 4c. Final-upload rule (proposed in the 2026-11-15 plan; to be confirmed by the user)

- S018 stays the final upload unless a candidate beats S018's setup on the paired dev read by at least one paired
  standard error (about +0.003), built only from parts that transfer to test (stack, direction A; no direction B).
- Holdout is read once, after the candidate file exists; nothing is chosen from it. A paired holdout result below zero by
  more than one standard error is reported and the user decides.
- After any probe upload the chosen final is uploaded again. The last upload is done by the night of 2026-11-23, not at
  2026-11-24 23:59.

## 5. Results

### 5a. Session 1 (kernel `aicup2026-go-r25-d30` v1, COMPLETE 2026-11-16 ~05:05, 261.7 min; quota about 26.8 h used)

- Downloaded 05:07–05:16 to `data/sid/_k10/` (kernel log, `log_gpu*.txt`, `dl.log`), runs moved to `data/sid/sid_xdev_d30`,
  `data/sid/sid_val_d30`. Both jobs: 14 epochs, `DONE`, embeddings of all four sets, `ALL DONE`, no failure.
- Speed: 727 games/s (val), 784 (xdev); estimate was 820 / 745. Wall 3.62 h / 4.10 h training (+ about 15 min embeddings).

| encoder (same held-out games, seed 7, crop 0.5) | best epoch (by NLL) | held-out top-1 at best / at 14 | best NLL | T4 training |
|---|---|---|---|---|
| `sid_val_d20` 20 × 128 | | – / 0.3993 | 3.4676 | 2.31 h |
| **`sid_val_d30` 30 × 128** | 11 | 0.3997 / 0.3994 | **3.4595** | 3.62 h |
| `sid_xdev_d20` 20 × 128 | | – / 0.4051 | 3.4932 | 3.02 h |
| **`sid_xdev_d30` 30 × 128** | 12 | 0.4015 / 0.4021 | **3.5141** | 4.10 h |

- **Identity alone, 20 → 30 blocks gives nothing:** val NLL −0.008 and top-1 unchanged; xdev NLL +0.021 and top-1 −0.3
  points (worse). Both curves flatten after epoch 11–12 and the held-out NLL rises a little in the last epochs. The
  capacity curve has flattened between 20 and 30 blocks for this input and recipe. (Reported, not gating: section 4a.)

### 5b. Gate (section 4a)

`run_gate.sh` (2026-11-16 05:20–06:57, CPU; logs `r25g{1,2}_val_*.txt`, `run_gate.log`, `gate_calib_compare.txt`;
fit files `fit_r25g1.json`, `fit_r25g2.json`, written by idpipe to the rank-024 folder and copied here). All guards
passed (every stage). Calib, draws 0–7, stack × A, no direction B, fitted exactly like e2dp:

| fit | members | beta | (a, c0) | kappa | identity top-1 / mean log p(truth), held-out half | calib CE | calib expscore |
|---|---|---|---|---|---|---|---|
| e2dp (S018) | d20 + w192 | 0.0429 | (1.0, 2.0) | 30 | 0.4515 / −1.9474 | 0.8191 | 0.7733 |
| r25g1 = G1 | d30 + w192 | 0.0433 | (1.0, 2.0) | 30 | 0.4499 / −1.9532 | 0.8217 | 0.7730 |
| r25g2 = G2 | d20 + w192 + d30 | 0.0431 | (1.0, 2.0) | 30 | 0.4604 / −1.9298 | **0.8172** | 0.7732 |

- Lower CE: G2, 0.8172. The bar was CE ≤ 0.8141 and expscore ≥ 0.7733. **G2 fails on both, G1 on both. The gate fails.**
- Paired to e2dp (with-B line, player bootstrap): G1 +0.0002 ± 0.0027, G2 −0.0008 ± 0.0023.
- **Decision (pre-registered rule): the d30 line stops.** S018's setup stays. Session 2 (`sid_all_d30`, `sid_xho_d30`) is
  not pushed. `sid_xdev_d30` is not read. No dev read in this trial.
- What it teaches: G2 raises identity top-1 by 0.9 points (a third member) and moves the score by nothing: the confident
  share barely moves (top p > 0.9: 0.138 → 0.143). **One more point of identity top-1 is no longer a proxy for score.**
  So the Transformer pilot's pass bar of the 2026-11-15 plan (+1 point top-1) is too weak; a gate on calib CE / score
  (as here) is needed, and its expected value is lower than estimated then.
- Quota: about 26.8 h of 30 used; about 3.2 h left until 2026-11-21 08:00 local.
