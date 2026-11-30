# rank-027: a colour correction for the frozen stack

- **Date:** 2026-11-16 (pre-registration written 09:45, before any fit)
- **Track:** rank (競賽二)
- **Ask (user, 2026-11-16):** "follow your recommendation": the colour correction first (rank-026 section 5).
- **Why:** on dev, the out-of-fold stack reads black questions about 0.18 levels higher than white ones relative to the
  truth (rank-026 diag1: residual −0.090 ± 0.028 per dev sd of the colour indicator; stack × A −0.060 ± 0.026).
- **Python:** `ai-cup-go\.venv\Scripts\python.exe -X utf8 logs/trials/rank-027-stack-colour/colour.py`, from `Task2_Project/`.

## Pre-registration (fixed before any fit)

- **Model:** stack' = normalise(stack + (t0 + t1 · black) · level index), level index 0..9 = D..6D, black = 1 if the
  question's games are the player's black games. Two numbers, an exponential tilt per colour. No other variant is fitted.
- **Fit:** (t0, t1) minimise the mean question cross-entropy of the stack ALONE on dev, all 200 draws of the out-of-fold
  stage-F stack (the frozen L1 model's dev predictions).
- **Dev (cross-fitted):** 5 player folds (`evalkit.player_folds('dev', 5, 0)`): each fold's questions get the numbers
  fitted on the other four folds' players. Scored on draws 0–7 (the rank-024 dev draws): stack alone and stack × A
  (direction A of S018's setup, `LL_dev_e2dp.npz`), expected score and CE, paired to the uncorrected stack (player
  bootstrap). This reads dev labels; it is the regime the stack itself was fitted in (out-of-fold on dev).
- **Calib (independent of the fit):** the numbers fitted on all dev players, applied to `stack_dev2calib.npz` (the
  stack fitted on dev only), draws 0–7, with A = `LL_calib_e2dp.npz`; paired to the uncorrected stack.
- **Pass:** stack × A paired expected-score difference > 0 on BOTH dev (cross-fitted) and calib, AND CE lower on both.
  If it passes: candidate C6 = S018 with the corrected stack (numbers from all dev), answers counted against S018.
  Whether C6 replaces S018 follows the final-upload rule (rank-025 section 4c, still to be confirmed by the user):
  dev paired gain of at least one paired SE.
- Holdout is not read.

## Result (2026-11-16 ~10:00; `colour.py`, log `colour.txt`)

| | stack alone: paired expscore, CE | stack × A: paired expscore, CE |
|---|---|---|
| dev, cross-fitted (5 player folds) | −0.0010 ± 0.0029, 1.0941 → 1.0889 | +0.0003 ± 0.0020, 0.8745 → 0.8688 |
| calib, numbers from all dev (t0 +0.147, t1 −0.295) | −0.0032 ± 0.0035, 1.0853 → 1.0904 | **−0.0030 ± 0.0022, 0.8191 → 0.8253** |

- Fold numbers are stable (t1 −0.25 to −0.32), and on dev the correction removes the colour gap (residual black −0.083 /
  white +0.097 → +0.001 / +0.012). **On calib the uncorrected stack has no colour gap** (black +0.022, white +0.030); the
  correction creates one (+0.103 / −0.054) and costs 0.003.
- **FAIL** (calib paired < 0, calib CE higher). No candidate written. The dev colour gap is a property of the dev
  player sample, not of the stack; it does not carry to other players.

## Part b: is direction A biased by the win share on labelled sets? (`a_winshare_calib.py`, log `a_winshare_calib.txt`)

- rank-026 section 3 suggested (from a training analogue) that A under-reads players who win more (H1). Checked on the
  two labelled sets with honest A: calib (validation gallery, outside every fit of this) and dev (leave-dev-out). Slope
  of each residual on (win share − 0.5), controls: stack level, size, colour, HD[1] share; player bootstrap; A spread ≥ 4.

| set | share | true − A | true − stack | A − stack |
|---|---|---|---|---|
| dev (2,527 q) | question | −0.10 ± 0.11 | −0.10 ± 0.13 | +0.01 ± 0.11 |
| dev | whole file | −0.34 ± 0.21 | −0.09 ± 0.30 | +0.26 ± 0.26 |
| calib (2,531 q) | question | +0.21 ± 0.12 | +0.01 ± 0.18 | −0.20 ± 0.15 |
| calib | whole file | +0.46 ± 0.28 | +0.17 ± 0.43 | −0.29 ± 0.35 |

- Calib leans towards H1 (about 1.6–1.9 SE), dev the other way (about 1–1.7 SE); pooled, the question-share slope of
  true − A is +0.05 ± 0.08. **No consistent A bias by win share among the labelled (near-equilibrium) players.** The test
  slope (−0.66) stays a property of the test's off-equilibrium small questions, which no labelled set holds.
- **Decision: no A correction is built.** It would rest on the training analogue alone, change about 20 public answers,
  and could not be confirmed locally or on public. S018 stays.
