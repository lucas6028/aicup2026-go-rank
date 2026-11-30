# rank-026: why does the stack lose about 0.04 from dev to test? (diagnosis only)

- **Date:** 2026-11-16 (07:30–09:30)
- **Track:** rank (競賽二)
- **Ask (user, 2026-11-16):** after rank-025, "ok" to a label-free diagnosis of the stack's dev → test gap.
- **Model:** nothing trained, nothing fitted, nothing uploaded, no candidate written. CPU only.
- **Labels read:** dev labels (diag1, diag2: residuals of the out-of-fold stack and of direction A; the same 8 draws as
  every rank-024 dev read; nothing is chosen from them); training labels (diag4, diag6). No holdout or test label.
- **Python:** `ai-cup-go\.venv\Scripts\python.exe -X utf8 logs/trials/rank-026-stack-test-shift/diagN.py`, run from
  `Task2_Project/`. Outputs `diagN.txt`.
- **Why:** the stack alone has lost 0.033–0.052 from dev to public at every rung since S004 (cnn alone −0.052, full
  stack −0.035; S009 −0.045), while S018's stack × A loses 0.011. rank-024 section 1 found no constant level shift, no
  activity effect, no question-order structure.

## 1. What differs about the test questions (diag1, diag2)

| | dev (8 × 380) | test (800) |
|---|---|---|
| share of games in which the question player made the last move | 0.502 | **0.534** (+4.5 SE); n = 5 / 10 / 15 / 20: 0.551 / 0.542 / 0.526 / 0.516 |
| HD[1] share | 0.196 | 0.228 (+3.4 SE) |
| spread of the players' own last-move rates beyond chance (sd), n = 5 / 10 / 15 / 20 | 0.04 / 0.10 / 0.08 / 0.09 | **0.13 / 0.15 / 0.11 / 0.09** |

- Making the last move is mostly winning (per game, even games: 0.54 against an opponent one level lower, 0.45 against
  one level higher; diag6). So the small test questions come from players who win or lose far more than chance, and
  more often win: **off-equilibrium players**, whose rank and results disagree.
- Training has them too, in the small files (diag4): whole-file true-rate sd 0.124 under 20 games, 0.097 at 20–40,
  0.073 at 160+. **Dev and calib hardly contain them:** dev 4 players under 20 games and 50 under 40; calib 0 and 40
  (their pools need enough games for questions). The local mirror misses this population, as it missed test players'
  absence from the training files for direction B2 (rank-024 section 17).

## 2. The stack and direction A disagree on test, by the win share, and not on dev (diag1, diag3, diag5)

- A − stack (mean level, A spread ≥ 4 nats), regressed on (last share − 0.5) with the stack's mean level, size
  factors, colour and HD[1] share as controls (diag5; bootstrap SEs: players on dev, questions on test):

  | | slope (levels per unit share) | size factor n = 15 / 20 against n = 5 |
  |---|---|---|
  | dev (2,527 questions) | +0.007 ± 0.117 | −0.03 / −0.05 |
  | **test (622)** | **−0.656 ± 0.187** | +0.27 / +0.26 (± 0.12) |
  | public (314) | −0.801 ± 0.241 | +0.17 / +0.14 |
  | private (308) | −0.503 ± 0.307 | +0.37 / +0.36 |

  - By size, same controls: n = 10 carries it in both halves (test −1.29 ± 0.39; public −1.20, private −1.42); n = 5
    −0.57 ± 0.47; n = 15 and n = 20 disagree between the halves (noise).
  - At n = 5 there is also an offset: A reads about 0.26 levels below the stack, relative to n = 15/20; dev has none.
- On test, for players who win more, their opponents' labels say "lower" than their play does; for players who lose
  more, "higher". On dev, neither the question's nor the whole file's win share moves the stack's residual (diag1:
  +0.012 ± 0.025 per dev sd; diag2: +0.30 ± 0.32 per unit whole-file share) or A − stack.

## 3. Which reading is biased? A labelled analogue in training, without the stack (diag6)

- For each training owner, opponent sides recognised as another labelled player with top p ≥ 0.8 (all-players
  gallery, S018's encoders, the personal-profile probabilities): mean (opponent label − own label), against the owner's
  whole-file last-move share.

  | file size (HD ≤ 1) | owners | slope, even games | slope, all HD ≤ 1 |
  |---|---|---|---|
  | under 20 | 1,095 / 1,364 | −0.58 ± 0.21 | −0.42 ± 0.17 |
  | 20–40 | 1,488 / 1,606 | −0.66 ± 0.17 | −0.68 ± 0.16 |
  | 40–80 | 1,318 / 1,362 | −0.51 ± 0.16 | −0.69 ± 0.15 |
  | 80–160 | 1,127 / 1,146 | +0.11 ± 0.16 | −0.14 ± 0.15 |
  | 160+ | 1,876 / 1,888 | −0.24 ± 0.16 | −0.49 ± 0.18 |

  (levels per unit share; top p ≥ 0.9 gives the same picture). The part due to chance (a won game is more often against
  a weaker opponent) is estimated at −0.02 to −0.1.
- **Reading:** in the training labels, players who win more carry labels above the players they were matched with, by
  about 0.5–0.7 levels per unit win share in files under 80 games. A reads a player's level from his opponents' labels,
  so A under-reads such winners and over-reads such losers, by about the size of the test slope (−0.66). That points to
  **A as the biased reading on test (call it H1), not the stack (H2).** Earlier the same day (chat) I had suggested that
  test players "look stronger than their label", i.e. H2; this labelled check goes the other way.
- What does not fit: dev's own numbers do not show A's bias (true − A on whole-file share −0.21 ± 0.20, the wrong sign,
  about 2 SE from what the analogue predicts for large files); the n = 5 offset is not explained (small-file owners' mean
  opponent − own gap is no lower than large-file owners'); the training small files may not be the same population as
  the test's small questions.

## 4. How much could a correction move? (diag5, aggressive versions, counted only)

- Cell excess = test (A − stack) − dev (A − stack) per size × last-share cell (−0.31 to +0.34 levels); S018 reproduced
  800/800 from stack + A first.

| correction (full cell excess, no shrinkage) | answers changed | public | private | by more than one level |
|---|---|---|---|---|
| H1: A shifted to the stack | 38 | 22 | 16 | 0 |
| H2: stack shifted to A | 65 | 32 | 33 | 2 |
| H2 at half size | 33 | 18 | 15 | 0 |

- One changed public answer moves the public score by at most 0.0025. With 22–32 changed public answers the
  difference carries about ±0.006–0.008 of noise, the size of the plausible gain. **A public probe cannot settle the
  direction.**

## 5. Side finding on dev (labels, dev-verifiable)

- The out-of-fold stack reads black questions about 0.18 levels higher than white ones relative to the truth
  (residual −0.090 ± 0.028 per dev sd of the colour indicator; stack × A −0.060 ± 0.026). A colour offset fitted by
  cross-fitting on dev and checked on calib would be a clean, small experiment. Not done.

## 6. Decision

- Nothing changed. S018 stays. The findings and their limits go to the user; the choice of whether to act on a
  test-only effect (same class of risk as B2) is theirs.

## Not done

- No candidate file written. No correction fitted. No upload.
- A correction sized from the training analogue (labels) instead of from the test cells; its check on calib.
- Whether the training small-file owners resemble the test's small-question players beyond the win-share spread.
