# rank-029: rank posteriors for the Task 1 test2 units, for the player track (競賽一)

- **Date:** 2026-11-17 23:00 – (in progress)
- **Track:** rank (競賽二) pipeline, used for the player track. Nothing trained, nothing fitted, nothing uploaded.
- **Ask (teammate on Task 1, via the user):** for every candidate (10 games) and every question (1/2/3/5 games) of
  the Task 1 *new* test set (`Go_Dataset/task1_tests/*2_{public,private}.csv`; 1,200 candidates + 800 questions =
  2,000 units, 14,200 games), the 10-level posterior of
  - **A** the frozen L1 stack alone (`data/stack/final_l1_ord_tau_full_20261110.npz`, SHA b46107af…), and
  - **B** S018's pipeline: stack × direction A (encoders `sid_all_d20` + `sid_all_w192`, exemplar scores, personal
    pairing profiles kappa 30, fit `e2dp`, all-players gallery), no direction B.
  Posteriors before decoding, no per-level balance. Outputs to `Task1_Project/results/`.
- **Rules from the ask:** no refit of any fitted number; no dev / holdout use; new code and outputs in this folder;
  stop and ask before > 2 h GPU or any Kaggle quota.
- **GPU decision (user, 2026-11-17 ~23:20):** "PC only". Estimate shown to the user before any run: engine8 ≈ 13 h
  (1.16 M positions at the 25 pos/s of rank-018's PC pilot), humanSL ≈ 2 h (1.7 M evals at ~230/s), the PyTorch
  sources < 1 h, CPU stages ≈ 0.5 h. No Kaggle, no upload of Task 1 data.
- **Python:** `ai-cup-go\.venv\Scripts\python.exe -X utf8` (`-I` for the packer), run from `Task2_Project/`.

## 1. Data: `pack.py` → `data/t1test2/` (git-ignored)

- The 14,200 games are packed in the Task 2 test format as their own folder: `test_moves.npy`, `test_cap.npy`,
  `test_games.csv` (`question_id` = the unit id copied verbatim, `test_split` = pub2 / priv2, `k` = game number,
  `color` = the unit player's colour in that game), plus `units.csv` (output order) and `game_map.csv`.
- Regression: the same row / concat code rebuilds the Task 2 test split byte-equal to `data/test_*` (all 3 files).
- 0 games outside the official format; HD 0 / 1 = 10,838 / 3,362; colours W 7,222 / B 6,978; 100–369 moves.
  420 of the 800 questions mix colours; candidates hold 0–10 black games (most 3–7).

## 2. Sources and how each is run (nothing in `src/` or the stored products is changed)

| source (frozen member) | run on the new games | Task 2 regression before use |
|---|---|---|
| cnn_v2, cnn_v2b | `cnn_infer.py` = `src/cnn_v2/infer.py`'s test branch without its `len == 10000` assert (8 symmetries, HD plane, fp32 on the 1660 Ti as `fast_settings` chooses) | first 256 test games vs `data/preds/cnn_v2{,b}/*_test.npz` |
| permove ×2 own, ×2 opp | `src/permove/infer.py --set test --data-dir data/t1test2 --use-hd 1 --amp 0 --channels-last 0 [--opponent 1]`; calibrated by `rankprobs.py permove` with the calibration json stored in each Task 2 `permove*_test.npz` | first 150 games vs stored feature files; calibration on the stored features reproduces the stored logp |
| humanSL (own) | `src/humansl_feats.py --split test` with `HUMANSL_DATA=data/t1test2` (rank-014 PC config `ext/katago/humansl_analysis_v2.cfg`) | first 60 test games: turns identical, mean abs dlogP 0.106, top-1 flag agreement 0.97 (rank-014's PC vs Kaggle probe: 0.104 / 0.971: random symmetry + FP16) |
| engine8 | `src/engine_feats.py run --split test --visits 8 --min-eps 0 --chunk-evals 40000 --gate` with `ENGINE_DATA=data/t1test2`, net kata1-b18c384nbt-s9996604416-d4316597426 (re-downloaded; gz SHA 9d7a6afe…, raw 46a623a3… as in rank-018), PC OpenCL config `engine8_pc.cfg` (Kaggle cfg with OpenCL settings, 48 threads / batch 48) | first 30 test games: turns identical; own_loss_mean corr 0.9989 to the Kaggle values; per-column corr 0.97–1.00; mean abs score diff 0.07 |
| hand | `rankprobs.py hand` (handfeat.compute with the new folder's GameStore) | must equal `data/stack/hand_test.npz` exactly |
| spread8 | computed inside the stack from the new humanSL, engine8 moves and cnn_v2 files | — (part of the stack regression) |
| style encoders d20, w192 (opponent side) | `sid_embed.py` = `src/sid/infer.py`'s test_opp embedding, written to `data/t1test2/sid/<run>/` | first 512 sides vs stored `emb_test_opp.npy` |
| NB opening scores | `nb_score.py` = rank-020 `s9_nb_for_A.py` FINAL mode (final1 profiles), test table from the new folder | every 7th Task 2 test side vs `data/oppid/nbF_test.npz` |
| direction A stages enc / ex / idc / evidence | `rankprobs.py ida`: idpipe's own `stage_enc`, `stage_ex`, `stage_idc` for config `all`, outputs redirected to `data/t1test2/oppid/`; pool-B products and every fitted number read from S018's run; evidence = stage_evid's test branch without B | Task 2 test through the same code must give identical enc / ex / idc files, the same LLa and S018's answers |

- Engine benchmark on the PC: 48 or 16 analysis threads both run at 24–25 positions/s (the GPU is the limit).

## 3. Run log

- 2026-11-17 23:46 KataGo chain started (`run_katago_chain.sh`: humanSL, then engine8, then merge).
- 23:50 PyTorch sources started in parallel (`run_torch_sources.sh`). Running both on the one GPU was a mistake:
  humanSL fell from 234 to 69 evals/s and permove ran at 274 positions/s, together about half of what either gets
  alone. The KataGo chain was stopped at 00:05 after 3 humanSL chunks (partial file kept; it resumes) and is
  restarted after the PyTorch sources finish.
- PC re-runs on Task 2 test subsets (`compare_bench.py` → `compare_bench.txt`): cnn_v2 / v2b max |dlogp| 0.0017 /
  0.0013, argmax equal on all 256 games; permove Kaggle member (fp16 there, fp32 here) relative max diff 5e-4, the
  three PC members 7e-8; both encoders cosine to the stored embeddings ≥ 0.99999 (512 sides).
- NB (`nb_score.log`): every 7th Task 2 test side (1,429) reproduces `nbF_test.npz` exactly (max diff 0); new set
  scored with the vocabulary built on train + the new games (rank-020 built it on train + the Task 2 test games, so
  the population term P_pop moves by the share of 14,200 vs 10,000 query sides among ~1M; see README).
- `rankprobs.py regress` (`regress.log`, 39 min, mostly the exemplar loop under CPU load):
  - stack logp on the 800 Task 2 test questions = `test_qlogp_l1_ord_tau_full_20261110.npz` (max diff 0);
    hand features and all four permove calibrations exact (0).
  - direction A through idpipe's stages: candidate lists of `enc_lab`, `ex_lab`, `idc_lab` identical to S018's files;
    scores differ by at most 4.8e-6 / 5.7e-6 (float32 matmul order); `ex_lab` bit-identical; LLa max diff 6.7e-7;
    expected-score decoding of stack + LLa reproduces S018's upload on all 800 questions.
  - The run printed "REGRESSION FAIL" because the first version of the check demanded bit equality of the
    enc / idc score arrays; the differences above are the whole failure (`REGRESS-DETAIL` lines). The check now
    requires identical candidate lists and scores within 1e-4.
- 2026-11-18 01:09 PyTorch sources done (full runs: cnn 2 × ~3 min, permove 10×128 ~16 min per role at 1,600 pos/s,
  6×96 ~10 min at 2,600 pos/s, encoders ~2 min each). `rankprobs.py hand`, `rankprobs.py permove` written.
- 01:09 KataGo chain resumed; 01:10 `rankprobs.py ida` started (CPU). humanSL ran at 79–85 evals/s.
- **The PC is CPU-throttled:** `% Processor Performance` 8.6% with KataGo + ida, 30.8% with either alone and
  30.8% after both stopped (133% at 23:30). On AC (Win32_Battery status 2) but the battery has stayed at 59% for
  hours; power plan Balanced; GPU at 1,785 MHz, 87 W, throttle reason SW power cap. Same symptom as rank-014
  (31%, "check the charger"). Not something this trial can change; it makes the CPU-bound humanSL client about
  2.5× slower (90–108 evals/s alone instead of 234).
- 01:28 chain stopped again so `ida` could run alone; `ida` done 01:34 (`ida.log`, 1,469 s): 14,200 opponent sides,
  mean P(nobody) 0.719, top p > 0.5 on 0.145 of the sides (S018's Task 2 test run: 0.720 / 0.146).
- 01:36 chain resumed (12,000 of 85,200 humanSL queries done at 01:46). Projection at the throttled rate: humanSL
  to about 05:40, then engine8 (rate to be measured on its first chunk; 25 pos/s unthrottled = 13 h).
- 06:10 humanSL done (85,200 queries; finite share 1.0; mean logP per profile within 0.05 of Task 2 test's).
  engine8 06:10–21:02 (14.9 h, 21–28 pos/s; first-chunk gate PASS; 0 warnings; not shrunk; 8 visits; n_scored
  ≥ 20 for own and opp in every game; own / opp mean loss 2.30 / 2.39 against Task 2 test's 2.35 / 2.39).
  The CPU throttle had cleared by 19:50 (172%).
- 21:03 `rankprobs.py final` (`final.log`): first try stopped on a reporting assert (hand's cache path); fixed in
  the report only, the hand features come from `handfeat._mem`, and `data/stack/hand_t1test2.npz` is never read or
  written. Second try wrote both files, 2,000 rows each, every row sum 1.000000, no fallback rows.
  `find data/{stack,oppid,preds,humansl,engine8,sid} -newer data/t1test2/units.csv`: nothing, so no stored product
  changed during the trial.
- `summary.py` → `summary.txt`, `summary_subsets.txt`: the label-free checks quoted in the README.
- One dev read of label COUNTS (not scores) to confirm the stack's fit draws are level-balanced (calib 40 per level,
  dev 38 per level), so Σ p_cand · p_question needs no prior correction.

## 4. Results

- **Outputs:** `Task1_Project/results/task1_test2_rank_probs_stack.csv` (sha256 70cb6d46c07621ef…),
  `task1_test2_rank_probs_full.csv` (069a65c797ab416f…), `task1_test2_rank_probs_README.md`.
- argmax per level roughly flat (A: 158–258 units per level, B: 154–250); A–B argmax agreement 0.724 (candidates 0.665,
  1-game questions 0.935); differ by > 1 level 1.6%.
- Mean max p, A / B: candidates 0.553 / 0.725; questions with 1 / 2 / 3 / 5 games 0.577 / 0.592, 0.563 / 0.603,
  0.542 / 0.603, 0.549 / 0.642.
- Opponent recognised (top p > 0.5): 14.3% of candidates' games, 15.7% of questions' games; units with ≥ 1:
  candidates 71.8%, questions 13.0 / 31.5 / 40.5 / 55.5% for 1 / 2 / 3 / 5 games.
- **Main finding for the user of the files:** the stack's confidence does not change with the number of games
  (candidates' first 1 / 2 / 3 / 5 / 10 games: mean max p 0.575 / 0.562 / 0.554 / 0.553 / 0.553), while the 1-game
  argmax matches the same candidate's 10-game argmax only 30% of the time (2 games 42%, 3 games 48%, 5 games 62%).
  1–3-game posteriors from version A are over-confident. The cause is the stack's design, not mainly the
  extrapolation: the question features are per-game means and the only n-dependent sharpening is exp(α ln(n/12.5))
  with α = 0.035, so the width is about the same at any n (Task 2 test: 0.574 / 0.557 / 0.572 / 0.560 at n = 5–20;
  rank-024 §1: over-confident at n = 5, under-confident at n = 20 on dev). The ln_n z −4.6 and sd = 0 at one game are a
  secondary distortion. Not corrected: correcting it would need a fit.
- **Independent check** (fresh agent, own scripts, given the spec and the files only): format, units against the four
  input CSVs, 0 fallback rows, CSV = softmax(stack) / softmax(stack + LLa) from `final_posteriors.npz` within the
  6-decimal rounding (max 2.8e-6), and every README number in sections 4–5 recomputed: all PASS. Its README wording
  findings were fixed: B differs from A even without a recognised opponent (unrecognised candidates agree 0.770);
  "recognised" now names the evidence-stage probability; the step times overlap; the 0.69 is an exponent on p;
  10·Σp·p as a likelihood ratio. It did not recompute the self-consistency, orientation or feature-shift tables.
- **Decision:** files handed to the user for the teammate; nothing uploaded, nothing changed in the Task 2 pipeline.
