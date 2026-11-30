# rank-008: KataGo humanSL pilot (rank-conditioned human move likelihoods)

- **Date:** 2026-11-08
- **Track:** rank (競賽二)
- **Origin:** rank-006 step B. Nothing trained, nothing uploaded.
- **Question:** a human move model told which rank to imitate should give each player's moves a log-likelihood per rank. Does that curve predict the level well, on players the classifier never saw?
- **Data:** rank-007 held-out questions, the first 40 per level: 400 questions, 4,980 games, 12.45 games per question.
  - Each question is a different player, so 5-fold CV over questions is player-disjoint.

## Setup

- **KataGo:** v1.18.1, OpenCL build for Windows (`katago-v1.18.1-opencl-windows-x64.zip`, SHA-256 `1710db19…a9ff`), downloaded with `gh release download v1.18.1 -R lightvector/KataGo`.
  - Plain `curl` from github.com returned 504 that day; `gh` worked.
- **Model:** `b18c384nbt-humanv0.bin.gz` from release v1.15.0 (99,066,230 bytes, SHA-256 `637746e4…4ab5`).
- **Where it lives:** `Task2_Project/ext/katago/` (git-ignored through `ext/` in `.gitignore`). The binary is in `bin/`.
  - OpenCL tuning file: `bin/KataGoData/opencltuning/tune13_gpuNVIDIAGeForceGTX1660Ti_x19_y19_c384_mv15.txt`. Tuning ran on the first start, about 3 min.
  - KataGo logs: `ext/katago/logs/`.
- **Backend:** the 1660 Ti uses FP16 storage but not FP16 compute.
- **Config:** `humansl_analysis.cfg`.
  - The humanSL net is the **only** model, so `policy` is the human policy for the query's `humanSLProfile`.
  - 1 visit, which is one raw network evaluation.
  - `ignorePreRootHistory = false`, so recent moves stay as network input.
  - 48 analysis threads and batch size 48.
- **Rules:** chinese, komi 7.5. Training SGFs carry no komi or handicap tags.
- **Profiles (12):** 15k, 11k, 8k, 5k, 2k, 1d, 2d, 3d, 4d, 5d, 6d, 8d.
  - These are KGS-scale presets. The AI CUP mapping is D=10–12k, C=7–9k, B=4–6k, A=1–3k, but a classifier learns the offset rather than mapping one profile to each class.
- **Moves scored:** 20 of the target player's moves per game, sampled at random without replacement (seed 0). That is about 250 per question, out of about 1,390 on test.

## Scripts

| script | what |
|---|---|
| `humansl_logp.py` | drives `katago analysis`; for each sampled move and profile, records log P(played move) and whether it was the top move |
| `score_pilot.py` | builds the per-question curve (mean log P per profile), then fits multinomial logistic regression with 5-fold CV over questions; also runs ablations on moves per game and profile count |
| `cnn_on_heldout.py` | runs the S002/S003 CNN on the same 400 questions (reference only, see below) |
| `cnn_seen_share.py` | measures what share of the pilot games the CNN trained on |

```
..\..\ai-cup-go\.venv\Scripts\python.exe -I -X utf8 logs\trials\rank-008-humansl-pilot\humansl_logp.py --per-level 1 --moves 30 --out logs\trials\rank-008-humansl-pilot\smoke_pl1.npz
..\..\ai-cup-go\.venv\Scripts\python.exe -I -X utf8 logs\trials\rank-008-humansl-pilot\cnn_on_heldout.py --per-level 40 --out logs\trials\rank-008-humansl-pilot\cnn_pl40.npz      # 36 s GPU
..\..\ai-cup-go\.venv\Scripts\python.exe -I -X utf8 logs\trials\rank-008-humansl-pilot\humansl_logp.py --per-level 40 --moves 20 --out logs\trials\rank-008-humansl-pilot\pilot_pl40_m20.npz
..\Task1_Project\.venv\Scripts\python.exe -I -X utf8 logs\trials\rank-008-humansl-pilot\score_pilot.py logs\trials\rank-008-humansl-pilot\pilot_pl40_m20.npz --cnn logs\trials\rank-008-humansl-pilot\cnn_pl40.npz
```

## Smoke test (10 questions, 1 per level, 30 moves per game; `smoke_pl1.log`)

- **Run:** 41,400 evaluations in 364 s, including the one-off OpenCL tuning. 0 errors, 0 non-finite values.
- **Speed:** 244 evals/s steady state on the 1660 Ti.
- **Sanity:**
  - The played move is the human policy's top move 47–55% of the time, depending on the profile. That confirms the coordinate mapping.
  - Different profiles give different policies (mean |Δ log p| between 15k and 8d is 1.16).
  - Mean log P ranges from −1.56 (2k) to −2.13 (8d).
- **The curve's peak moves with level:** D peaks at 8k, C and B at 5k, A at 1d, 1D–3D at 2k, 4D–6D at 1d–2d.
  - The dan levels squeeze together at the top. The weak-side drop (15k vs the peak) grows fairly steadily, from −0.06 at D to −0.38 at 6D.
  - This is one question per level, so it only shows signal exists.
- **Known glitch:** `smoke_pl1.npz` stored `qids` as an object array and needs `allow_pickle=True`. Fixed in the script before the pilot.

## References to compare against (computed before the pilot finished)

- **Fair CNN reference:** `cnn_fair_reference.txt`. The CNN on rank-003 val, whose games are unseen but whose players are seen, reweighted to the pilot's game-count mix:
  - **0.533** with `logprob-argmax`;
  - **0.554** with `logprob-balanced`.
  - Public was 0.517 (S002) and 0.528 (S003).
- **Not a fair reference:** the CNN on these 400 pilot questions scores 0.573 / 0.616. But **90.4% of these exact games were in the CNN's training split** (`cnn_seen_share.txt`), so those numbers are inflated.
  - For the same reason the `humanSL + CNN` line that `score_pilot.py --cnn` prints is not evidence. Never fit submission weights on this set.

## Pass criterion (written before the results)

**Primary:** the `humanSL curve (LR)` score from 5-fold CV at 20 moves per game, compared rule for rule with the fair CNN reference (argmax vs 0.533, balanced vs 0.554).

| outcome | condition | next step |
|---|---|---|
| **scale up** | ≥ reference + 0.02 (about 1 SE) | plan the test run and a stack with the CNN |
| **promising** | within about 0.02 of the reference and still rising from 10 to 20 moves per game | more moves are needed; the cost question decides |
| **drop** | < 0.45 and flat from 10 to 20 moves per game | stop humanSL |

**Cost at 244 evals/s on the 1660 Ti:**
- Test with all own moves (1.11M) × 12 profiles = 13.3M evaluations, about 15 h.
- At 20 moves per game it is 2.4M, about 2.7 h.
- Calibration data costs extra.
- The two cost knobs are moves per game and profile count (both are ablated in `score_pilot.py`). A Kaggle T4 with a CUDA or TensorRT build would be faster, but it spends Kaggle quota, so that is the user's call.

## What happened during the run

- **Run 1 was aborted** (`pilot_run1_aborted.log`). It ran at about 245 evals/s for the first 120k evaluations, then fell to about 50/s.
  - KataGo used about 4 CPU cores while the GPU sat mostly idle.
  - **Cause: the PC was power-throttled.** The battery reported `PowerOnline True, Discharging True` (plugged in, yet discharging), and the CPU counter `% Processor Performance` read **8–31%**.
  - A fresh KataGo process was just as slow, which rules out KataGo slowing down over time.
  - Around 19:50 the throttling lifted (`% Processor Performance` about 150%), and speed returned to about 230 evals/s.
- **Script changes made then:**
  - `humansl_logp.py` now restarts KataGo every 30k evaluations (`--chunk-evals`). After each chunk it saves `pilot_pl40_m20.partial.npz`. Re-running the same command resumes from it.
  - Questions are interleaved across levels (question 0 of every level, then question 1, …), so a partial file already holds complete questions for every level.
  - Run 2 (`pilot_run2_part.log`) was stopped after 2 chunks to apply the interleaving and was then resumed. No evaluation was lost or repeated (checked by the verifier, below).
- **Scoring additions:**
  - `score_pilot.py --partial-per-level 40` scores only the complete questions in a partial file.
  - Secondary models added **after** the interim look: "ordinal ridge" (ridge regression of the level index, then Gaussian probabilities) and a "shape only" variant that drops the overall level.
  - **The primary metric stays the pre-registered full-curve LR.** The verifier flagged that picking the best of about 12 variants would be optimistic.

## Interim look (94 complete questions, 8–18 per level; `interim_results.txt`)

- **Separation:** the mean log-likelihood curve shifts steadily with level. The peak moves from 5k (D–B) to 2k (A–4D) to 1d (5D–6D). The weak side drops further as level rises: 15k minus best is −0.10 at D and −0.40 at 6D.
- **Primary LR:** 0.462 ± 0.043 (argmax), 0.494 (expscore), 0.464 (balanced).
  - Each fold trains on about 75 questions for 130 parameters, so this is far from final.
- **Exploratory, not for decisions:** shape-only LR 0.523; ordinal ridge 0.49–0.51.

## Independent verification (fresh sub-agent; all 7 criteria PASS)

- **Coordinates:** for all 361 points, SGF → GTP and the policy index agree. GTP columns skip 'I'.
- **Which moves are scored:** only the target colour's moves, never a pass, and with no off-by-one. All 99,600 sampled moves were checked. No game has two moves in a row by the same colour, and none has setup or komi tags.
- **Resume and chunking:** no query is duplicated or skipped. Done queries are fully filled and the rest are all NaN.
- **Scoring:** reproducing `interim_results.txt` gave identical output. The per-level complete counts and the curve table match the verifier's own code.
- **CNN share:** `cnn_seen_share.py` matches `load_val`. The 90.4% figure is confirmed.
- **No cache cross-talk between profiles:** there are 0% exact ties between profiles.
- **Caveats it raised:**
  - Komi and rules are assumed.
  - Each profile gets its own random symmetry.
  - The reader thread has no exception handling: a KataGo crash would hang the run rather than fail it.

## Results (400 questions, 40 per level; `results.txt`)

- **The run:** 1,195,200 evaluations. 0 errors, 0 non-finite values. Run 3 took 5,959 s at 191 evals/s, including about 25 min still throttled. The scored set averages 249 moves per question.
- **Top-move match:** 48–57% across profiles, highest at 2k.
- **The signal is real and ordered, but squeezed at the top.**
  - The best-fitting profile moves 8k/5k (D) → 5k (C) → 5k/2k (B) → 2k (A–3D) → 2k/1d (4D) → 1d (5D) → 1d–3d (6D).
  - So the KGS-scale presets sit about 3–5 ranks below the AI CUP labels, and 1D–3D are nearly indistinguishable by peak alone.
  - The weak-side drop (15k minus best) grows with level and carries part of the dan information.

| model (5-fold CV over players) | argmax | expscore | balanced |
|---|---|---|---|
| **humanSL curve LR, primary, 20 moves/game** | **0.508 ± 0.020** | 0.516 | **0.508** |
| same, 10 moves/game | 0.503 | 0.492 | 0.488 |
| same, 5 moves/game | 0.399 | 0.415 | 0.419 |
| every other profile (6), 20 moves/game | 0.514 | 0.520 | 0.514 |
| 4 profiles (15k/5k/1d/5d) | 0.510 | 0.524 | 0.536 |
| *exploratory:* shape-only LR | 0.515 | 0.536 | 0.540 |
| *exploratory:* ordinal ridge | 0.504 | 0.499 | 0.518 |
| *fair CNN reference (rank-003 val at this game mix)* | *0.533* | — | *0.554* |
| *CNN on these same questions (90% of games trained on; inflated)* | *0.573* | *0.546* | *0.616* |
| *humanSL + CNN LR on these questions (inflated, not evidence)* | *0.578* | *0.613* | *0.614* |

## Reading against the pre-registered criterion

- **Not "scale up".** The primary score is below the fair CNN reference: −0.025 with argmax and −0.046 with balanced. Those references come from different questions, so the SE of the gap is about 0.023.
- **Not "drop".** 0.508 is well above 0.45.
- **Not clearly "promising" either.**
  - Going from 5 to 10 moves per game adds +0.10.
  - Going from 10 to 20 adds only +0.005 (argmax) and +0.02 (balanced). The curve flattens, so scoring all ~111 own moves per game probably won't close the gap on its own.
  - The plateau looks like the CNN's (0.55 at 10–14 games vs 0.54 at 15–20 in rank-003). Spread between players, not too few moves, seems to be the limit.
- **Profiles are cheap to cut.** 6 or even 4 profiles score the same as 12, so cost falls 2–3× at no loss.
- **Alone, humanSL roughly matches the CNN without beating it.**
  - It needs no training on AI CUP data, and it sees different information: move choice in context, rather than the CNN's whole-game patterns and game-length cue (rank-005).
  - Whether it **adds** to the CNN is the open question. The humanSL + CNN lines above suggest so (+0.007 / +0.043 / +0.025 over CNN-via-LR), but 90% of these games were in the CNN's training data, so they can't be trusted.
- **More calibration questions won't fix it** (diagnostic, `learning_curve.py` → `learning_curve.txt`). The LR was refit on 80 / 160 / 240 / ~320 training questions per fold, with 5 seeds:
  - argmax: 0.495 / 0.498 / 0.498 / 0.503
  - balanced: 0.511 / 0.516 / 0.521 / 0.517
  - The curve is flat, so the classifier isn't short of data. That supports the reading that spread between players is the limit.
- **Against the public leaderboard:** on held-out players, humanSL at 0.508 is level with S002 (public 0.517) and slightly below S003 (0.528). The local CNN reference (0.533 / 0.554) is a bit optimistic because the CNN has seen those players. Fair summary: humanSL **matches the CNN but doesn't beat it**.
- **Cost of a test run, unthrottled (~240 evals/s):** 10,000 games × 20 moves × 6 profiles = 1.2M evaluations, about 1.4 h. A throttled PC can take 2–4× longer.

## Decision

- **Don't submit humanSL alone.** It doesn't beat S003.
- **Proposed next step (not started, for the user to decide): an honest stacking test.**
  1. Score the rank-003 val questions with humanSL: 6 profiles, 20 moves per game, about 80 per level (≈950k evaluations, ≈1.1 h unthrottled). The CNN never trained on those games, though it did see the players.
  2. Fit humanSL + CNN with player-disjoint CV.
  3. Compare paired against CNN alone on the same questions.
  4. Go to a test run and an upload only if stacking adds about +0.02 or more.
  - `load_val` would need to return each game's colour first.
  - **Caveat 1, the test is conservative.** The CNN has seen these players, so it is stronger here than on test, which leaves humanSL less room to add. A positive result can be trusted; a null result doesn't fully rule stacking out.
  - **Caveat 2, the calibration set doesn't look like test.** The stacking weights would be fit on mixed-colour questions averaging 9.9 games, while test questions are single-colour and average 12.5.
  - **Cost vs gain:** about 1.1 h for the test run plus about 1.4 h for test features (×2–4 if the PC is throttled), plus upload slots, for a plausible +0.02.
- **Not pursued here:** fine-tuning humanSL on AI CUP labels (rank-006 step D). It would fix the squeezed dan scale at its source, but it costs Kaggle GPU time.
