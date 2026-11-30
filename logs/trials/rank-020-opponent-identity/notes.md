# rank-020: opponent identity (the anonymous opponents are labelled players)

- **Date:** 2026-11-11 (started 00:10)
- **Track:** rank (競賽二)
- **Ask (user goal, 2026-11-11):** local validation and public both ≥ 0.70, no overfitting, no hyperparameter
  over-tuning, no data leakage. The public leader is at 0.77; we are at 0.6436 public / 0.676 dev-CV.
- **Python:** `ai-cup-go\.venv\Scripts\python.exe -X utf8`, run from `Task2_Project/`.
- **Status:** in progress. Nothing uploaded. Holdout has not been scored and is in no pipeline file, with one
  exception found by the audit (section 5): the first exploration script `explore/e7_opp_identity.py` had no
  split filter, so holdout players were among its queries and its gallery, and their levels are inside the
  "80% of opponents are labelled players" statistic. Nothing was fitted from it.

## 0. Decision the user has to make (read this first)

This trial uses a property of how the dataset was built, not a better strength model:

- About **80% of the anonymous opponents in the training games are themselves labelled training players**
  (section 2). The same holds for calib players' games, and has to be checked label-free on test.
- So a known label is often one pairing step away from the question's player:
  - **A.** recognise the opponent of a question game as labelled player X → the target is near X's level;
  - **B.** recognise the question's player as the anonymous opponent in labelled player Y's training game →
    the target is near Y's level.
- **No test label is used**, and local validation keeps every calib / dev / holdout player and all their games
  out of the gallery, so the local number is honest for this method.
- **But it is a dataset artefact.** Whether the user counts "identify the opponent, look up their training
  label" as *data leakage* is a judgment call that is theirs, not mine. Until they decide, both pipelines are
  kept: the frozen stage-F stack (no identity) and stack × identity evidence.

## 1. What limits the stage-F stack (why a new kind of signal was needed)

Scripts in `explore/` (run from the session scratchpad; they read existing prediction files only).

| check | result |
|---|---|
| `same_player_check.py`: do test questions share players? | No usable structure. 23 of 800 questions have a nearest-neighbour similarity above the 99% null level (8 expected, 60 in a control with every player twice). |
| `e1`: per-GAME accuracy, own-move view vs opponent-move view (same frozen permove model, dev) | 0.285 vs 0.279, same confidence. The opponent view is as good as the own view per game. |
| `e2`: HD1 × colour | In HD1 games the opponent looks +0.3 to +0.4 levels stronger when the target is black, and the reverse when white (as expected: black is the weaker side). Small at question level (HD1 share ≈ 20%). |
| `e3`/`e4`: variance of per-game predicted level, split into between-player (inside a level) and within-player | Every source (cnn, permove own/opp, engine, humanSL) has a between-player SD of 0.73–0.92 levels. At 12.5 games that is 65–79% of the question-mean variance. More positions per game cannot remove it. |
| `e5`: time order | File order carries no time information (lag autocorrelation ≈ 0). Own-view and opponent-view estimates of the same game correlate +0.855 within a player. |
| `e6`: engine own vs opp per game | loss_mean +0.88, top1_rate +0.15. |
| stack curve fit, σ²(n) = Vb + Vw/n on stage F's 0.612 / 0.676 / 0.702 / 0.716 | Vb ≈ 0.31, Vw ≈ 2.2 (level² units): asymptote ≈ 0.76 at infinite games, 0.716 at 20. The 0.735 needed for public 0.70 (public − dev ≈ −0.035) is out of reach for strength-only sources. |

## 2. The finding (`explore/e7_opp_identity.py`, 2026-11-11 ~00:30)

Single-game style matching (Naive Bayes over the first 20 own moves) against all labelled players of that
colour, 80% of each player's games as the gallery:

| query | top match is the true player | top match's level within ±1 of the target, by match margin (z) [6,7) / [7,8) / [8,10) |
|---|---|---|
| POS: own side of a held-out game, true player in the gallery | 18.5% (B) / 11.6% (W) | 0.81 / 0.93 / 0.97 |
| NULL: the same, true player masked | 0 | 0.41 / 0.62 / 0.77 |
| **OPP: the opponent's side** (target masked) | n/a | **0.72 / 0.83 / 0.82** |

- Share of queries with margin in [6,7): POS 3.26%, NULL 1.25%, OPP 2.92% → mixture weight ≈ 0.83; the [7,8)
  bin gives 0.82, [5,6) gives 0.88. **About 80–88% of opponents are labelled players.**
- Among confident opponent matches the matched player's level equals the target's level 44% of the time and
  is within ±1 for about 80%.
- An earlier audit line ("the opponent is never a dataset player", audit.txt §5) only showed that no game is
  listed twice. It does not follow that opponents are outside the player set, and they are not.

## 3. Method

- **Gallery (local validation):** train_v2 minus calib, 6,592 players, their own target-side games only.
  Calib, dev and holdout players are never in the gallery, as test players are not.
- **Matcher v1** (`src/oppid.py: Tokens, Matcher`): unconditional opening tokens. Identity top-1 on held-out
  games: K=12 0.234 (B) / 0.162 (W); longer openings are worse (K=30: 0.11 / 0.07) because unseen tokens are
  penalised. (`s1_matcher_tune.py`, `s1_matcher_grid.txt`)
- **Matcher v2** (`CondTokens, CondMatcher`): (context → move) pairs for 5 contexts (move number, opponent's
  previous point, own previous point, both, exact prefix); a profile that never saw a context gives no
  evidence. Top-1 0.233 / 0.153 at K=16, log-posterior of the true player −6.27 / −7.23 against −7.6 / −8.9
  for v1 (uniform −8.67). (`s3_cond_matcher_tune.py`)
- **Style encoder** (`src/sid/train.py`, GPU): CNN on the 260 planes of rank-013 without symmetry
  augmentation, classes = the 6,452 gallery players with ≥ 5 HD≤1 games, cosine classifier on a 256-d
  embedding. 4% of games held out. Run `data/sid/run1` started 2026-11-11 00:54 (14 epochs).
- **Evidence** (`s4_scores.py`, `s5_evidence.py`): see the docstring of `s5_evidence.py`.
  Fitted on gallery players only: match softmax (a, c0), pairing lift ρ per HD × colour condition.
  Fitted on `gsim` (400 gallery players set aside as pseudo-test): the two question-profile parameters.
  Superseded on 2026-11-11 04:20 (section 4.2b): the four match numbers are now fitted on calib, so calib is
  in-sample for them; the single dev read is the first clean estimate and holdout the last.

## 4. Results

### 4.1 Direction A with matcher v1 (`s2_direction_a.txt`)
- Calib, A alone, 200 draws: **0.430 ± 0.010** balanced (chance 0.166). Mean top-match posterior on calib
  0.525 vs 0.526 on the gallery fit set: calib players' opponents are in the gallery as often as gallery
  players' opponents.
- The kernel fitted there is not a clean pairing table (a "1D" column absorbs the diffuse posterior mass). s5
  replaces it with a top-12 + "nobody" softmax and a lift matrix.

### 4.2 Machine notes (2026-11-11 night)
- The PC was plugged in but discharging again (`PowerOnline True, Discharging True`), CPU
  `% Processor Performance` 8.6–31%. CPU-bound work runs 3–10× slower while the GPU is busy.
  - The NB score pass for direction B (`s4_scores.py sim`, about 1 h unthrottled) had not finished its token
    build after 20 min, so it was stopped. The style encoder replaces it; `s4` is kept for an unthrottled run.
  - Style-encoder training runs at 320–360 games/s (620 in an unthrottled smoke test). Moving the data
    gather onto the GPU (`GpuPacked`) helped only a little (314 → 364): the Python side of each step is the
    bottleneck. A larger batch is the fix for the next run.
- Encoder run1, epoch 1 (step 2,617): held-out games top-1 **0.169**, NLL 5.44 (uniform 8.77). The NB
  matcher's ceiling is about 0.19 on the same kind of query. Restarted from the epoch-1 checkpoint at 01:42
  with the GPU gather (same data order per epoch, same schedule).

- Encoder run1, epoch 2 (step 5,234, 02:21): held-out top-1 **0.237**, NLL 4.67.
- `s7_dev2calib.py`: the stage-F stack fitted on dev only (λ fixed at the frozen 1e-4) and applied to calib
  scores **0.6809 ± 0.0105** balanced over 200 calib draws (dev-CV 0.6762). This gives calib honest stack
  log-probs, so "stack × identity" can be examined on calib before the one dev read.
  Output `data/oppid/stack_dev2calib.npz`; log `s7_dev2calib.txt` (fit 920 s on the throttled CPU).

### 4.2b Early end-to-end look with the EPOCH-1 encoder (held-out top-1 0.169), calib only
Purpose: debug the pipeline before the encoder finishes. Files `early_ep1.txt`, `early_ep1_fit2.txt`,
`s8_joint_calib_ep1.txt`. 20 calib draws × 400 questions. Dev was not read.

| setting | balanced | question CE |
|---|---|---|
| stack fitted on dev → calib | 0.6781 ± 0.0110 | 1.084 |
| A alone, match softmax chosen by a game's own level likelihood (`s5 fit`) | 0.4965 ± 0.0123 | 1.694 |
| B alone (uncentred prototypes) | 0.3371 ± 0.0133 | 2.141 |
| stack × A, same softmax, weight 1 | 0.6750 ± 0.0109 | 1.172 |
| stack × (A + B), weight 1 / weight 0.5 | 0.6695 / 0.6824 | 1.223 / 1.089 |

- **A scores 0.50 alone yet adds nothing to the stack.** Cause: a softmax chosen to explain one game's level
  spreads the match over many "style neighbours". Their levels follow the target's apparent strength, and
  that is what the stack already measures, so the two are not independent and their product double counts.
- **`s8_joint_calib.py`: only real recognitions are new information.** With the softmax made selective
  (slope ×2, "nobody" at the median top score + 2 sd, so 89–92% of opponent sides count as unrecognised):

| a | nobody threshold | share of sides with top p > 0.5 | A alone | stack × A (argmax) | stack × A CE |
|---|---|---|---|---|---|
| 0.7 | median | 0.042 | 0.492 | 0.677 | 1.151 |
| 1.5 | median + 2 sd | 0.045 | 0.470 | **0.700** | **1.020** |
| 2.0 | median + 2 sd | 0.049 | 0.454 | 0.700 | 1.023 |
| 3.0 | median + 2 sd | 0.051 | 0.440 | 0.698 | 1.031 |
| 1.0 | median + 3 sd | 0.012 | 0.480 | 0.697 | 1.023 |

  (stack alone on the same draws: argmax 0.6774, CE 1.084.) The optimum is flat over a 3× range of the slope.
  With about 0.5 recognised opponents per question the stack gains +0.022; the final encoder recognises
  several times more.
- Consequence for the method: the four match numbers are now chosen by the cross-entropy of
  (stack + evidence) on calib (`s5_evidence.py joint`), not by the evidence alone. ρ stays on gallery games.
- Other findings: opponent sides of games the encoder trained on and of its held-out games have the same
  top-score distribution (median 8.46 vs 8.45), so there is no memorisation shift at epoch 1.
  The median cosine between a question prototype and an unrelated side was 0.72: the embeddings share a
  large common component. Prototype matching now uses centred embeddings (`s6_nn_scores.py`, tag `c`).

### 4.2c `s5_evidence.py joint` with the epoch-1 encoder, centred prototypes (`early_ep1_joint.txt`, 05:15)
Calib, 20 draws, in-sample for the four match numbers.

| | balanced | exact | CE |
|---|---|---|---|
| stack | 0.6781 ± 0.0110 | 0.528 | 1.084 |
| stack × A | **0.7046 ± 0.0096** | 0.562 | 1.016 |
| stack × B | 0.6793 ± 0.0111 | 0.530 | 1.081 |
| stack × (A + B) | 0.7062 ± 0.0097 | 0.564 | 1.014 |

- By games per question (argmax): stack 0.606 / 0.678 / 0.703 / 0.722, stack × A 0.628 / 0.706 / 0.730 / 0.741.
- Chosen: a = 2.0 / sd, "nobody" at median + 2 sd (87% of opponent sides unrecognised, 4.3% with top p > 0.5).
- **Direction B gives almost nothing at epoch 1** (+0.0016): a prototype of 5–20 games of a player the encoder
  never saw does not separate that player's sides from 363k others. It stays in the pipeline only if it lowers
  the calib cross-entropy with the final encoder.

### 4.2c-bis Does the structure exist on test? (label-free, `early_ep1_test.txt`, 05:30)
Same gallery, same epoch-1 encoder, same match numbers, applied to the opponent sides of the three sets:

| set | opponent sides | mean P(nobody) | share with top p > 0.5 | > 0.9 | median top score |
|---|---|---|---|---|---|
| calib | 11,490 | 0.873 | 0.043 | 0.009 | 8.52 |
| dev | 14,085 | 0.883 | 0.035 | 0.006 | 8.48 |
| **test** | 10,000 | 0.883 | 0.038 | 0.007 | 8.45 |

The test players' opponents are recognised as gallery players as often as the dev players' opponents. So
direction A is not an artefact of how calib / dev were chosen. (Direction B: no confident match on any set.)

### 4.2d Pre-registration for the final encoder (written 05:20, before run1 finishes and before any dev number)
- Encoder: `data/sid/run1/best.pth` (lowest held-out NLL of the 14-epoch run). No second look at epochs.
- Scores: `s6_nn_scores.py data/sid/run1 sim w` (classifier rows, centred prototypes, same-colour B).
- Match numbers: `s5_evidence.py joint nnwc_sim` on calib. B is kept iff its fitted calib CE is below
  stack × A's on the fit draws (the rule already coded).
- **One dev read:** `s5_evidence.py dev nnwc_sim`, draws 0–19, balanced decode = primary; the stack's dev
  log-probs are the stage-F out-of-fold ones. Reported next to the stack alone on the same draws.
- Then one holdout run of the frozen stack and of stack × identity, whatever dev says.
- Test candidate from exactly this configuration (gallery = train_v2 minus calib, 6,452 classes). A variant
  with every labelled player in the gallery is extra coverage that local validation cannot score; if made,
  it is labelled as such.
- Not allowed after the dev read: changing the softmax, the criterion, the encoder or the draws on dev.

**Amendments to 4.2d, written 05:30, still before the final encoder and before any dev number:**
- *B needs a margin.* B is kept only if it lowers the calib cross-entropy of stack × A by at least 0.002 nats
  on the fit draws. At epoch 1 the fit "gained" exactly 0.0020 by pushing the slope to the edge of its range,
  which is the noise floor, not a signal.
- *One more candidate for the primary pipeline: encoder + opening tokens.* The NB opening matcher (matcher
  v2) recognises 15–23% of single games on its own and reads different evidence from the CNN (exact opening
  lines). `s9_nb_for_A.py` scores the small query sets with it, `s10_ensemble.py` adds β × NB to the encoder
  score for the encoder's 50 best candidates and re-ranks.
  - β is chosen on identity only (the encoder's 28,045 held-out games, own side, player known), by the mean
    log-probability of the true player. No rank label.
  - Then `s5_evidence.py joint ens_sim ref=nnwc_sim` refits only A's two numbers; ρ, pool B and direction B
    stay those of the encoder-only run.
  - **Selection rule between the two, on calib only:** the ensemble becomes the primary pipeline iff its
    calib cross-entropy of stack × A is lower than the encoder-only one. The single dev read is made with the
    primary pipeline; the other one is not read on dev.

**Epoch-1 check of the ensemble path (`early_ep1_ens.txt`, 06:05; β fixed at 0.3 without fitting, calib, in-sample):**
stack × A 0.7046 → **0.7143 ± 0.0100** (CE 1.016 → 0.987), n = 5 / 10 / 15 / 20: 0.625 / 0.712 / 0.742 / 0.754.
NB alone recognises 21.5% of the encoder's held-out games (`s9_nb_for_A.txt`). The path works end to end.

**Amendment 2 (06:15, before the final encoder and before any dev number): direction B from NB profiles.**
- `s11_nb_for_B.py` scores every pool-B side against NB opening profiles of the questions (calib and dev
  draws 0–7, test), because encoder prototypes of unseen players found nothing. The labelled competition
  for those sides still comes from the encoder.
- All calib fits that are compared with each other use draws 0–7 (`rmax=8`).
- **Selection, on calib cross-entropy only, in this order:**
  1. `joint nnwc_sim rmax=8` (B = encoder prototypes) and
     `joint nnwc_sim qfiles=nbq_sim name=nnwc_sim_nbq rmax=8` (B = NB profiles). The B with the lower
     stack × (A + B) CE is "the B", and it is kept only if it beats stack × A by ≥ 0.002 nats.
  2. `joint ens_sim ref=<winner of 1> rmax=8`: the NB-re-ranked A replaces the encoder-only A iff its
     stack × A CE is lower.
- The single dev read uses the result of 1–2 on the draws its files cover (0–7 if B is NB, else 0–19).

**Epoch-1 check of direction B from NB profiles (`early_ep1_nbq.txt`, 08:25; calib draws 0–7, in-sample):**

| | balanced | CE |
|---|---|---|
| stack | 0.6722 ± 0.0113 | 1.085 |
| stack × A (encoder only, epoch 1) | 0.7013 ± 0.0107 | 1.021 |
| stack × B (NB profiles) | 0.6904 ± 0.0116 | 1.057 |
| stack × (A + B) | **0.7111 ± 0.0107** | 1.003 |

- B alone scores 0.426. So the question's player is found as the anonymous opponent in gallery games once
  the profile does not depend on the encoder having seen the player. It adds to A (CE 1.021 → 1.003).
- The fitted threshold sits about 10 sd above the median question score, outside the first grid
  (2–5.5 sd; Nelder-Mead walked there). The grid now reaches 13 sd. Changed before the final-encoder fits.
- `s12_mechanism.py` (calib, epoch 1 + NB re-ranking): when the top candidate has p > 0.5, its level equals the
  target's in 42–46% of cases and is within ±1 in 87–91% (a random gallery player: 9.6% / 26.9%). 5% of a
  player's pool games have such a recognised opponent; 34% of the players have none.

**Amendment 3 (08:30, before the final encoder's scores exist and before any dev number).** It replaces the
selection order of amendment 2 with one rule over three fully specified pipelines.
- `s13_nb_poolB.py` gives every pool-B side its 30 best labelled candidates under NB, so the labelled
  competition of direction B and the estimate of ρ can use encoder + β × NB as well (`s10_ensemble.py
  poolb=1` writes a complete `ens_sim` prefix; no `ref` needed).
- The three pipelines, all fitted by `s5_evidence.py joint ... rmax=8` on calib draws 0–7:
  - **J1** `nnwc_sim`: encoder everywhere, B from encoder prototypes.
  - **J2** `nnwc_sim qfiles=nbq_sim name=nnwc_sim_nbq`: encoder for A and for the competition, B from NB profiles.
  - **J3** `ens_sim qfiles=nbq_sim name=ens_sim_nbq`: encoder + β NB for A and for the competition, B from NB profiles.
- Inside each, B is kept only if it lowers the fit CE by ≥ 0.002 (amendment 1).
- **The primary pipeline is the one with the lowest calib cross-entropy of its own final form
  (stack × A, × B if kept) on draws 0–7.** The single dev read is made with it, on draws 0–7.
  The other two are not read on dev.

### 4.3 What is fitted where (kept this small on purpose)

| quantity | fitted on | size |
|---|---|---|
| style encoder weights | gallery players' own games (player identity, no rank label) | 5.7M params |
| match softmax for labelled candidates: slope `a`, "nobody" offset `c0` | calib, cross-entropy of (stack + A); the stack used on calib was fitted on dev only | 2 numbers, grid of 30 |
| pairing lift ρ[c][target level, opponent level], c ∈ {HD0, HD1 target black, HD1 target white, HD≥2} | soft identifications in 300k gallery games | 4 × 10 × 10 table |
| question-profile slope `aq` and threshold `thr` (direction B) | calib draws 0–7, cross-entropy of (stack + A + B) | 2 numbers |
| stack × identity combination | none: log-probs are added with weight 1 | 0 |

Dev labels: `s5_evidence.py dev` scores with them (one read, with the final encoder), and `s7_dev2calib.py`
fits the stage-F stacker on them, as the stacker always was (dev is its training split). Through that stack the
four match numbers depend on dev labels indirectly (the stack's calib predictions are an offset in their fit).
The exploration scripts e1–e6 read dev predictions next to dev levels (analysis only, nothing fitted).
Holdout: not scored; see Status for the e7 exception.

(continued below as results arrive)

## 5. Independent audit (fresh sub-agent, own scripts, 2026-11-11 04:25–04:55)

Given only the criteria and the file list. It rebuilt the splits itself (gallery 6,592 / calib 400 / dev 515 /
holdout 500 players) and checked the epoch-1 products `nnw_ep1_*` and `nnwc_ep1_*`.

| criterion | result |
|---|---|
| C1 encoder classes, train and held-out games are gallery only | PASS: 6,452 classes, 670,044 + 28,045 games, 0 overlap |
| C2 every match candidate is a gallery player | PASS: 8,719,284 + 137,880 + 169,020 candidates, 0 outside |
| C3 pool B = every gallery game; a game's own target is never a candidate | PASS: 726,607 rows, 0 violations |
| C4 question files use gallery games only as pool B | PASS |
| C5 holdout absent from every pipeline product and from the code | PASS for the pipeline; **exception: `explore/e7`** (Status above) |
| C6 calib / dev query rows and question players are the right sets | PASS |
| C7 which labels each fitted number uses | PASS: ρ gallery; a, c0, aq, thr calib; dev labels only in `dev` and in the s7 stacker fit |
| C8 the calib stack is fitted on dev rows only | PASS; caveat: λ is the frozen model's, chosen earlier by inner CV on dev + calib (one value of a 4-value grid) |
| C9 direction B can never use a validation player's own labelled game | PASS: those games are not in pool B |
| C10 other paths for a player's own label | none found |

Points it raised, all accepted:
- **Calib is not a clean check any more.** `joint` fits a, c0 on all 20 calib draws and aq, thr on draws 0–7, and
  every draw contains all 400 calib players. Design choices were also made against calib scores (the s8 grid,
  weight 1 vs 0.5, centring, the criterion itself). Calib numbers in this file are in-sample for those choices.
  **Only the dev read is a clean estimate, and holdout after it.**
- The base cnn's checkpoint was picked on an internal split that contains the calib players (known, rank-013).
- `infer.py` without row lists embeds every training game, holdout included, and mode `final` puts every
  player in the gallery. Both are meant for the test submission only and must not feed a local score.
- Not checked by the audit: the base models' training sets other than cnn, and the NB products of `s4`
  (they do not exist; `s4` was read only).

## 6. Final encoder (run1, 14 epochs, done 09:16) and the selection on calib

- Encoder `data/sid/run1/best.pth` = epoch 13: held-out games top-1 **0.384**, NLL 3.601 (epochs 11–14 flat:
  0.385 / 0.383 / 0.384 / 0.385). Train accuracy 0.58 at the end. Wall 7.6 h on the throttled PC.
- With β × NB added (β = 0.043, chosen on the 28,045 held-out games by the log-probability of the true
  player): top-1 0.388 → **0.428** among the encoder's 50 candidates (the true player is among them for 80%).
- Calib fits, draws 0–7, 400 players (`final_J1.txt`, `final_J2.txt`, `final_J3.txt`). In-sample for the four
  match numbers of each pipeline.

| pipeline | stack × A | stack × (A + B) | exact | **CE (selection number)** |
|---|---|---|---|---|
| stack fitted on dev, alone | 0.6722 ± 0.0113 | | 0.521 | 1.0853 |
| J1 encoder, B = encoder prototypes | 0.7276 ± 0.0102 | 0.7362 ± 0.0103 | 0.605 | 0.9337 |
| J2 encoder, B = NB profiles | 0.7276 | (see file) | | 0.9380 |
| **J3 encoder + NB, B = NB profiles** | 0.7526 ± 0.0096 | **0.7541 ± 0.0097** | 0.629 | **0.9041** |

- **Selected by the pre-registered rule (amendment 3): J3** (`ens_sim`, parameters `s5_params_ens_sim_nbq.json`).
  B is kept in all three (it lowers the CE by 0.007–0.02, above the 0.002 margin).
- J3 by games per question (argmax): stack 0.614 / 0.666 / 0.698 / 0.720 → 0.673 / 0.755 / 0.759 / 0.807.
- Note on J3's pool-B competition: an encoder candidate outside the NB top-30 gets the 30th NB score, so the
  re-ranking is coarser there than for the small sets (top candidate changed for 8% of pool-B sides against
  29–31% of calib / dev / test sides). It was fixed before the fits and is the same on every set.

## 7. Label-free test check, the single dev read, candidates (2026-11-11 11:55–12:10)

### 7.1 Does the structure exist on test? (`final_test.txt`; same gallery, same parameters, no label)

| set | opponent sides | mean P(nobody) | share with top p > 0.5 | > 0.9 | B: expected matched sides per question |
|---|---|---|---|---|---|
| calib | 11,490 | 0.748 | 0.165 | 0.078 | 0.81 |
| dev | 14,085 | 0.760 | 0.153 | 0.070 | 0.82 |
| **test** | 10,000 | 0.781 | **0.133** | 0.065 | **0.52** |

- Direction A carries over: a test player's opponent is recognised 13% less often than a dev player's.
- Direction B carries over less: 0.52 matched sides per test question against 0.82 on dev. Test players show up
  as opponents in gallery games about a third less often. B is the small part of the gain (+0.003 on dev).
- So the test gain should be somewhat below the dev gain. This fits the old public − dev gap of −0.035:
  the test players are a little less connected to the training players than dev players are.

### 7.2 The single dev read (`final_dev.txt`, started 11:58:20; pipeline J3, draws 0–7, 380 questions each)

| | balanced (primary) | expscore | argmax | exact | CE |
|---|---|---|---|---|---|
| stage-F stack alone (out-of-fold) | 0.6797 ± 0.0094 | 0.6774 | 0.6763 | 0.527 | 1.094 |
| **pipeline: stack × A × B** | **0.7443 ± 0.0096** | 0.7480 | 0.7501 | 0.617 | 0.960 |
| stack × A | 0.7411 ± 0.0096 | 0.7453 | 0.7445 | 0.613 | 0.972 |
| A alone / B alone / A + B (no stack) | 0.6732 / 0.4609 / 0.6816 | | | | |

- **Paired difference pipeline − stack: +0.0646 ± 0.0081** (player bootstrap, `s14_check.txt`); 20.7% of the
  questions score higher, 10.0% lower.
- By games per question (argmax): 0.619 / 0.668 / 0.696 / 0.725 → **0.692 / 0.742 / 0.776 / 0.802**.
- Per level (balanced): D .853, C .734, B .784, A .703, 1D .645, 2D .626, 3D .722, 4D .762, 5D .755, 6D .860.
- Calib (in-sample for the four match numbers) was 0.7541; dev is 0.7443. No sign of overfitting to calib.
- This dev number is clean in the sense of section 4.2d: one read, pipeline and parameters fixed before it.
  It is NOT a holdout number. **Holdout is still unspent** (see section 8).

### 7.3 Test candidates (not uploaded; the user uploads)
Gallery = train_v2 minus calib (6,452 labelled players), exactly the validated configuration.
`candidates/` (all: 800 rows, sample order, 40 per level per split; `s14_check.txt`):

| file | stack underneath | differs from that stack's own upload |
|---|---|---|
| `candidate_20261111_ens_nbq_stack_x_AB.csv` (sha256 c694d49e…) **primary** | frozen L1 (S009, public 0.6312) | 125 of 400 public questions |
| `candidate_20261111_ens_nbq_stack_x_A.csv` (b5817634…) | frozen L1 | 122 of 400 |
| `candidate_20261111_ens_nbq_a10_stack_x_AB.csv` | A10 (S010, public 0.6436, the current leaderboard entry) | |
| `candidate_20261111_ens_nbq_a10_stack_x_A.csv` | A10 | |

- Rough expectation for public, not a promise: the stack's public score plus about 0.85 × the dev gain
  (test recognition is 13% lower), i.e. 0.63–0.64 + 0.055 ≈ **0.69–0.70**, with ±0.02 of 400-question noise.
  "Public ≥ 0.70" is therefore a coin flip for this file, not a safe margin.

## 8. Not done / open
- **The user's decision on legitimacy** (section 0). The whole gain comes from recognising who the opponent
  is and looking up that player's training label. No test label is involved and local validation treats
  dev players as unseen, but it is a property of how the dataset was assembled, not a better reading of
  playing strength.
- **Holdout not run.** It is single-use. The pipeline is likely to change again (all-players gallery, a
  second B, a better encoder), and a holdout run now would leave nothing clean to validate those with.
  It should be run once, on the pipeline that is finally submitted, when the user says so.
- **All-players gallery for the test file** (`data/sid/final1`, started 09:28, about 11 h): every labelled
  player a class, 7,858 classes, 924,631 training games. It adds the 1,406 calib / dev / holdout players
  to the gallery and 273k games to pool B for the test questions. Local validation cannot score it (those
  players are its classes). The four match numbers and ρ would be reused from J3.
- Not tried: both B sources together; a weighted "style neighbour" term next to the strict recognition term
  (A alone scores 0.67 on dev, so the neighbours carry real information that weight 1 cannot use); a larger
  encoder; self-training the encoder on recognised opponent sides.
- The PC throttled the CPU to 9–30% for most of the night (plugged in but discharging). The encoder took
  7.6 h instead of about 4, and every CPU step 3–10× longer.

## 9. Independent verification of the dev number and the candidates (fresh sub-agent, 12:05–12:18)

Given only the criteria and file list; it recomputed everything from the saved arrays with its own scripts.

| criterion | result |
|---|---|
| C1 balanced score, draws 0–7 | PASS: pipeline 0.7443, stack 0.6797 (argmax 0.7501 / 0.6763); `evaluate_questions` gives the same |
| C2 the questions are dev players with the right labels, 38 per level per draw | PASS: 3,040 questions, 507 players, 0 label mismatches |
| C3 the evidence is finite and not built from dev labels | PASS: argmax(LLa) = label for 54%, argmax(LLb) for 32%; labels appear only in scoring calls; all 169,020 candidates and all 726,607 pool-B owners are train_v2 players |
| C4 one parameter set, one dev read | PASS: only `ens_sim_nbq_LL_dev.npz` exists; parameters written 11:51, read started 11:58 |
| C5 both candidate files | PASS: 800 rows, sample order, 40 per level per split |
| C6 paired difference by a player bootstrap | PASS: +0.0646, SE 0.0086 (7.5 SE); positive in every draw (+0.045 to +0.092); per level +0.002 (6D) to +0.115 (B) |

Its remarks, all accepted:
- The trial folder is untracked in git and `s5_evidence.py` was edited after the read (the `gal=final` option
  for the test command), so the exact code of the read cannot be pinned from disk. The dev block is unchanged.
- "One dev read" rests on there being no other `*_LL_dev.npz`; a deleted file would not show. (None was deleted.)
- The plan moved between 4.2d and the read (pipeline `ens_sim_nbq`, draws 0–7 instead of `nnwc_sim`, 0–19).
  The three amendments say so; disk cannot prove they were written before the read.
- The dev gain is likely an upper bound for test (section 7.1).
- The candidates use LF line endings like every file written by `stacker.py` (S004–S010); the sample uses CRLF.
- Dev draw 0 is the canonical draw and contains questions with fewer than 5 games (protocol A1/A2).

## 10. All-players gallery: stopped part-way (2026-11-11 12:20)

- Claude Code stopped two background shells because the system was low on memory while the session was idle:
  1. the NB scoring chain for the all-players gallery (`s9 … FINAL`, then `s11 FINAL`, `s13 … FINAL`); it was
     in its first step, so **none of `nbF_test.npz`, `nbq_final_q_test.npz`, `nbF_poolB_top.npz` exists**;
  2. the waiter that would have started `run_final_gallery.sh` once the encoder and those files were ready.
- Not restarted (memory may still be short). The encoder `data/sid/final1` runs as a detached process and was
  not affected: epoch 3 of 14 at 11:53 (held-out top-1 0.300), about 8.5 h left at 12:16.
- To finish the all-players candidates, from the user's own terminal in `Task2_Project/` (one at a time, about
  1.5 GB RAM each; several hours while the CPU is throttled):
  ```
  PY=/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe
  T=logs/trials/rank-020-opponent-identity
  "$PY" -X utf8 $T/s9_nb_for_A.py data/sid/final1 test FINAL
  "$PY" -X utf8 $T/s11_nb_for_B.py FINAL
  "$PY" -X utf8 $T/s13_nb_poolB.py data/sid/final1 FINAL
  bash $T/run_final_gallery.sh        # after data/sid/final1/train.log says DONE
  ```
- The validated candidates of section 7.3 do not depend on any of this.

## 11. The user's decisions (2026-11-11 ~12:30, asked in a dialog)
- **Method accepted**: recognising opponents and looking up their training labels is allowed under the user's
  "prevent data leakage" rule. The user uploads `candidate_20261111_ens_nbq_stack_x_AB.csv` themselves.
- **Holdout stays unspent** for now.
- **All-players gallery: restart the stopped jobs** (authorised). Restarted 12:30 as one chain that skips
  finished steps: `run_allgal_chain.sh`.

## 12. S011 on the leaderboard, and the next step (2026-11-11 13:20)

- **S011** (user upload 13:12:02, `submissions/2026-11-11_1312_rank_identity-ens-nbq.csv`): **public 0.6718, 38/117.**
  - Against S009 (the same stack without identity, 0.6312): **+0.041 public**, where dev gave +0.065. With 125
    differing public questions the public difference has an SE of about 0.015, so 0.041 and 0.065 × 0.87
    (recognition is 13% rarer on test) = 0.056 are one SE apart. The method transfers; less than on dev.
  - Public − dev = −0.073 (it was −0.045 for S009). **The 0.70 public target is missed by 0.028.**
- What limits it: only 13–15% of opponent sides are used with p > 0.5, while the identifier's top candidate is
  right for 43% of held-out games and about 80% of opponents are in the gallery. The two-number softmax
  (one slope, one "nobody" offset) throws away most correct identifications.

**Pre-registration of the next candidate (written before any of its numbers):**
- `s15_idcal.py`: a calibrated identity model in place of the two-number softmax. For each of the encoder's
  50 candidates: encoder score, NB score, gaps to the best, whether it is the encoder's or the NB's first
  choice, profile size; for "nobody": the best scores, the gaps between first and second, whether the two
  matchers agree. A linear softmax over 50 candidates + nobody.
  - **Fitted on identity only** (the encoder's 28,045 held-out games, own side, player known; each query also
    once with its true player removed, weighted 0.2, to teach "nobody"). No rank label.
  - Reported on a player-disjoint half of those games: log-probability of the truth and reliability.
- Then `s5_evidence.py joint idc_sim ref=ens_sim_nbq rmax=8 agrid=idc`: two numbers on calib as before (a
  sharpening exponent and a "nobody" offset, grid around the calibrated values 1 and 0); ρ, pool B and
  direction B stay those of J3.
- **Rule:** it replaces J3 iff its calib CE of stack × A × B on draws 0–7 is below J3's 0.9041. Then one
  dev read (the second dev read of this trial, labelled as such), and a new candidate file.
- Independent of this, the all-players gallery is being built for the test file only (section 10).

## 13. Calibrated identity model, second dev read, and why test gains less (2026-11-11 13:30–14:15)

### 13.1 `s15_idcal.py` (identity only) and the calib fit (`s15_idcal.txt`, `final_J4_idc.txt`)
- On a player-disjoint half of the encoder's held-out games: top-1 0.419, share with top p > 0.5 0.305;
  reliability by top-p bin: [0.4,0.6) 0.55, [0.6,0.8) 0.76, [0.8,0.9) 0.92, [0.9,1] 0.99.
- Applied to opponent sides, share with top p > 0.5: calib 0.248, dev 0.237, test 0.210 (before the calib
  adjustment).
- Calib fit: a = 1.0, "nobody" offset +2.0 (stricter than the identity-calibrated value: mass on wrong but
  similar candidates still repeats what the stack knows). **Selection number 0.8827 < J3's 0.9041, so by the
  rule of section 12 it replaces J3.** Calib balanced 0.7570 ± 0.0100 (J3 0.7541).

### 13.2 Dev read #2 (`final_dev_idc.txt`, 13:52:07; draws 0–7)

| | balanced | exact | CE |
|---|---|---|---|
| stack alone | 0.6797 ± 0.0094 | 0.527 | 1.094 |
| J3 (read #1) | 0.7443 ± 0.0096 | 0.617 | 0.960 |
| **calibrated identity (read #2)** | **0.7454 ± 0.0096** | 0.617 | 0.934 |

- Paired vs the stack: +0.0657 ± 0.0081. Against J3 the score is the same (+0.001); only the cross-entropy
  improves. **A better use of the same identifier does not move the score. More recognised opponents would.**
- A alone now scores 0.6956 on dev, above the stack's 0.6797.
- Candidates `candidate_20261111_idc_stack_x_AB.csv` (sha256 8daeab4e…) and the `_a10_` variant; format checked.

### 13.3 Where recognition is lost (identity only / label-free)
- `s16_identity_by_class_size.txt`: the encoder recognises a player in proportion to how many of his games
  it trained on: top-1 0.006 / 0.024 / 0.081 / 0.141 / 0.280 / 0.421 / 0.564 for 5–10 / 10–20 / 20–40 / 40–80 /
  80–160 / 160–400 / 400+ games. NB: 0.07–0.09 with 5–20 games of the query's colour, 0.30 with 160+.
  So "add each question as a class" cannot rescue direction B (a question has 5–20 games), and B's
  ceiling with opening profiles is under 10% of a player's sides.
- `s17_recognition_by_hd.txt`: on calib / dev, games whose first black move is in an unusual quadrant are
  recognised MORE often (0.19–0.35 against 0.14–0.15); on test they are twice as common (20% against 14%)
  and recognised LESS often (0.13–0.16). That accounts for almost the whole test shortfall.
- `s18_symmetry_probe.txt`: those test games are not rotated copies. Trying all 8 symmetries, another
  orientation beats the stored one by a clear margin for 1.2% of test sides and 1.2% of dev sides.
  Reading: more test players have an unusual orientation habit of their own (rank-010 saw the same), and
  their opponents, playing on an unfamiliar-looking board, match their own profiles less well.
- `s19_test_level_mix.txt`: the pipeline's posterior is overconfident (dev: self-estimated 0.806, true
  0.745). Expected questions per level on test, public: D 48, C 41, B 52, A 45, 1D 39, 2D 37, 3D 36, 4D 38,
  5D 28, 6D 37; private: 37, 43, 47, 47, 35, 35, 41, 39, 39, 38. Kyu levels are over-predicted in both
  splits (+26 and +14 of 400), by the stack alone as well. Either the test is not exactly 40 per level or
  test players look a little weaker than their label; the two splits disagree on which levels, so this is
  not strong enough to drop the balance constraint.

### 13.4 Two more checks that found nothing to use
- `s18b_symmetry_by_quadrant.txt`: when the TARGET is black and opens in an unusual quadrant, his white
  opponent matches the gallery slightly better after the game is turned to the usual quadrant (best score
  9.1 against 8.8 stored; 9.5 in ordinary games). Such games are 11.7% of test and 5.2% of dev: test players
  open unusually twice as often. Matching under the turned board would add about 0.5 points of recognition
  on test. Not built: too small.
- `s20_neighbourhood_level.txt` (gallery labels only): a recognised opponent's neighbourhood (the mean label
  of the players he meets) correlates 0.987 with his own label and does not predict the target better (exact
  0.43–0.45 either way; L_X − L_G has SD 1.28). The pairing itself is that wide; labels are not a noisy
  reading of a tighter hidden rating. So each recognised opponent is worth what he is worth now.

## 14. The decoder's balance assumption (2026-11-11 14:30)

- Since S003 every upload forces 40 answers per level in the public split and 40 in the private split. Nothing
  ever showed that each split is stratified.
- **Label-free hints against it** (`s19`, `s21`): the expected mean level is 4.13 on public and 4.40 on private
  (the same estimator on dev gives 4.50, the true value). Prior matching per split needs a tilt of about
  1 nat per level on public and 0.2 on private. One population shift cannot give both; a random split of a
  balanced set of 800 can, because the halves deviate in opposite directions.
- **"80 per level over all 800" is the weaker assumption** (true whether or not the splits are stratified).
- **Dev simulation** (`s22_joint_balance.txt`; each draw cut in two halves 25 times):

| how the draw is cut | decode per half | decode jointly | joint + prior matching |
|---|---|---|---|
| at random | 0.7342 | **0.7454** | 0.7445 |
| stratified | 0.7473 | 0.7454 | 0.7445 |

  Forcing per-half balance costs 0.011 when the cut is random; decoding jointly costs 0.002 when it is
  stratified. Joint decoding is the safe choice.
- Prior matching (`s21_prior_match.txt`): on unshifted dev −0.001; with an artificial shift of 0.7 nat per
  level it recovers +0.009 to +0.014. On the 800 test questions it asks for about 0.65 nat per level
  toward the dan levels and changes 18% of the answers. That is only right if the 800 really are balanced
  and the test players merely look weaker than their labels; if the test simply has more kyu players it
  hurts. Not validated; a diagnostic upload at most.
- **Candidates** (calibrated identity model, validation gallery; format checked, 80 per level overall):
  - `candidate_20261111_idc_stack_x_AB_joint80.csv` (sha f828d0c6): public answers per level 47, 38, 43, 41,
    41, 42, 35, 44, 28, 41; differs from S011 on 42 of 400 public questions. **Recommended next upload.**
  - `candidate_20261111_idc_stack_x_AB_joint80pm.csv` (e24db992): joint + prior matching, differs on 75.
  - `candidate_20261111_idc_stack_x_AB_priormatch.csv` (f4dbda4e): per-split prior matching, differs on 129.
    Not recommended (it leans hardest on the assumption the hints speak against).

## 15. S012 on the leaderboard (2026-11-11 15:49)

- **S012** = `candidate_20261111_idc_stack_x_AB_joint80.csv`: **public 0.6898, 34/119.**
- Against S011 (per-split balance, J3 identity): **+0.018** on 42 differing public questions, about 2 SE of
  that difference, where the dev simulation predicted +0.011 for a random split and −0.002 for a stratified
  one. (The identity model also changed, J3 → calibrated, which was worth +0.001 on dev.)
  **The public / private split is not stratified per level. Every earlier upload lost about a point to it.**
- Ladder so far: S009 stack 0.6312 → S011 + identity 0.6718 → S012 + joint balance 0.6898. Target 0.70: 0.010 short.
- Public − dev is now −0.056 (dev 0.7454).

## 16. All-players gallery chain stopped a second time (2026-11-11, evening)
- Claude Code stopped `run_allgal_chain.sh` again for low system memory while the session was idle. It was in
  its third step (`s13 … FINAL`, which only writes its file at the end), so that step's progress is lost.
  `nbF_test.npz` and `nbq_final_q_test.npz` exist; `nbF_poolB_top.npz` does not.
- Not restarted. The chain is resumable (finished steps are skipped): `bash logs/trials/rank-020-opponent-identity/run_allgal_chain.sh`
  from `Task2_Project/`. Run from the user's own terminal it is not subject to this stop.

## 17. Average of the two stacks as the base (`s23_stack_average.txt`, 2026-11-11 18:00; third dev read, no fitted number)
| base | alone | × identity |
|---|---|---|
| L1 (8-visit engine) | 0.6797 ± 0.0094 | 0.7454 ± 0.0096 |
| A10 (1-visit engine) | 0.6778 ± 0.0087 | 0.7463 ± 0.0095 |
| average of the two log-probs | 0.6805 ± 0.0091 | 0.7467 ± 0.0097 |

The base does not matter on dev. `candidate_20261111_idc_stackavg_x_AB_joint80.csv` differs from S012 on 7 public
and 10 private questions, so it cannot move the public score by more than about ±0.01 and is not worth an
upload on its own. The averaged base is used for the all-players candidate only because it avoids choosing
between two equal stacks on their public scores (`s23` writes that file once the all-players run exists).

## 18. Hand-over of the all-players gallery run to the user (2026-11-11 18:10)
- The user chose to run it from their own terminal (a third stop by the memory guard is then not possible):
  `cd Task2_Project` then `bash logs/trials/rank-020-opponent-identity/run_allgal_chain.sh`.
- It skips the two finished scoring steps, redoes `s13 … FINAL` (about 5–6 h while the CPU is throttled),
  waits for `data/sid/final1/train.log` to say DONE (about 21:15), then runs `run_final_gallery.sh` (about 1 h).
  Progress: `final_gallery_nb.txt`, then `final_gallery.txt`.
- Files to expect in `candidates/`: `candidate_20261111_idc_allgal_stack_x_AB_joint80.csv` (same pipeline and
  base as S012, only the gallery is larger: the clean comparison) and
  `candidate_20261111_idc_allgal_stackavg_x_AB_joint80.csv` (averaged base).
- Untested code paths in that run: `infer.py` without row lists, `s6 … final w`, `s10 … nnwc_final poolb=1`,
  `s5 … gal=final`, `s15 … model=`, `s22` / `s23` on the all-players files. They were written and compiled but
  never executed end to end, because their inputs did not exist yet.

## 19. Does any balance constraint still pay? (`s24_free_vs_balanced.txt`, 2026-11-11 18:40)

- The test design, read off the files: each split has exactly 100 questions of each size (5 / 10 / 15 / 20),
  so sizes were stratified. Levels were not stratified per split (S012). The four size groups have expected
  mean levels 4.28 / 4.02 / 4.25 / 4.52 and the whole test 4.27 (dev, same estimator: 4.50 = truth, and it
  tracks the truth inside every size group and colour). The largest questions (n = 20), where the posterior
  is most reliable, show no kyu excess (expected counts 16–24 per level). That pattern fits a level mix that
  simply is not exactly 80 per level better than it fits test players "looking weaker".
- The dev read already said the constraint is not needed: on the exactly balanced dev draws the pipeline
  scores 0.7454 with the balanced decoder and **0.7488 without any constraint** (expected-score argmax).
  The constraint was introduced at S003 for a model whose answers collapsed onto D and 6D.
- **Dev simulation with other level mixes** (questions re-drawn from each dev draw; labels for scoring only):

| level mix of the question set | forced n/10 per level | no constraint |
|---|---|---|
| exactly balanced | 0.7454 | 0.7488 |
| multinomial (every player drawn from the 10 levels with equal chance) | 0.7300 | 0.7492 |
| kyu-heavy (D–A at 1.1–1.3×, dans at 0.8–0.9×) | 0.6993 | 0.7494 |

  Unconstrained decoding is never worse on dev and is 0.02–0.05 better as soon as the mix is not exact.
  The one case it cannot cover is a real shift of the posteriors on test; a balance constraint would then
  act as a correction. The label-free evidence for such a shift is weak (see above).
- **Candidate `candidate_20261111_idc_stack_x_AB_free.csv`** (800 rows,
  sample order, sha 1ebe72d1): answers per level 84, 84, 100, 94, 76, 64, 79, 76, 72, 71; differs from S012 on 38 public and
  42 private questions. **Recommended next upload.** It removes an assumption instead of adding one.

## 20. Correction to sections 16 and 18 (2026-11-11 18:15): the chain was never dead
- The two "stopped for low memory" notices ended only Claude Code's wrapper shell. The chain script itself
  (`run_allgal_chain.sh`, bash PID 18740, started 13:23) and its `s13 … FINAL` step (started 14:44:50) kept
  running as orphans. Section 16's "that step's progress is lost" was wrong: I inferred it from the notice
  without checking the process list.
- State at 18:13: `s13` finished its first pass (500,000 sides) and started the second at about 18:04; at
  50,000 sides per 17 minutes it should write `nbF_poolB_top.npz` around 21:00. The chain then waits for the
  encoder (epoch 10 of 14 at 17:43) and runs `run_final_gallery.sh` in its current form (with the s22, s23
  and s24 steps).
- **So the user must not start a second copy** (two scoring processes would need about 3.4 GB together and
  write the same files).

## 21. S013 on the leaderboard (2026-11-11 20:14): public 0.7041, 30/120

- **S013** = `candidate_20261111_idc_stack_x_AB_free.csv` (no balance constraint): **public 0.7041**.
- Against S012 (80 per level over the 800): **+0.014** on 38 differing public questions (about 1.8 SE of that
  difference). The dev simulation of section 19 predicted +0.003 for an exactly balanced test and +0.02 for
  a multinomial mix; the test's level mix is not exactly even.
- Ladder: S009 stack 0.6312 → S011 + opponent identity 0.6718 → S012 balance over 800 instead of per split
  0.6898 → **S013 no balance constraint 0.7041**. Identity is worth +0.041, the decoder +0.032.
- Dev for the same file's method: 0.7488 (expected-score decoding, second dev read) against the stack's 0.6774
  with the same decoder. Public − dev = −0.045, the same offset the stack alone had (−0.045 for S009).
- **Both halves of the user's target are met: dev 0.7488 and public 0.7041.** The margin on public is 0.004,
  inside the ±0.02 noise of 400 questions, so "≥ 0.70" holds for this upload, not with certainty for a
  re-draw. Holdout is unspent by the user's choice.

## 22. All-players gallery built (2026-11-11 20:39–20:48), test submission only

- The chain finished on its own: `s13 … FINAL` saved at 20:10, the encoder `data/sid/final1` ended at 20:38
  (11.2 h; best = epoch 12, held-out top-1 0.401, NLL 3.501; 7,858 classes), `run_final_gallery.sh` ran in
  9 minutes without error (the CPU was no longer throttled once the GPU went idle). Logs `final_gallery*.txt`.
- Label-free comparison on the 10,000 test opponent sides, same match numbers as the validated pipeline:

| gallery | share with top p > 0.5 | > 0.9 | mean P(nobody) | B: expected matched sides per question |
|---|---|---|---|---|
| validation gallery (6,452 players) | 0.098 | 0.029 | 0.774 | 0.52 |
| **all labelled players (7,858)** | **0.131** | 0.041 | 0.734 | 0.62 |

  The gallery grew by 22% and confident recognitions by 34%; the all-players encoder is also a little
  better (0.401 against 0.384 held-out top-1). The identity evidence per question is 27% wider (spread over
  levels 9.75 against 7.68 nats).
- **Candidate `candidate_20261111_idc_allgal_stack_x_AB_free.csv`** (sha f1a3d0d2; 800 rows, sample order;
  answers per level 81, 89, 100, 93, 76, 70, 75, 79, 67, 70): S013's pipeline and decoder with the larger
  gallery. Differs from S013 on 46 public and 46 private questions, always by one level.
- **Not validated locally and cannot be**: calib, dev and holdout players are classes of this encoder. The
  four match numbers, β and ρ are the validated ones; whether they are still well calibrated for this
  encoder's scores is an assumption (the median top score on test moved from −0.69 to −0.43).

## 23. Holdout: pre-registration (written 2026-11-11 20:52, before any holdout file exists)

- The user reversed the earlier choice (section 11) after S013 met the public target: score holdout once, now.
- **Pipeline (frozen):** the one behind S013. Stack `data/stack/final_l1_ord_tau_full_20261110.npz` (fitted on
  dev + calib), encoder `data/sid/run1/best.pth`, β = 0.0432, identity model `s15_model_idc_sim.json`, match
  numbers and ρ from `s5_params_idc_sim.json` (ref `s5_params_ens_sim_nbq.json`), gallery = train_v2 minus
  calib. Nothing is fitted or chosen on holdout.
- **Run:** `bash logs/trials/rank-020-opponent-identity/run_holdout.sh` (it refuses to run a second time).
  Holdout players are unseen by every part: not encoder classes, not in the gallery, their games not in pool B.
- **Reported, all of it, whatever it says:**
  - the stack alone on all 200 holdout draws (the number protocol rank-011 asked for) and on draws 0–7;
  - stack × identity on draws 0–7 with the balanced decoder (the protocol's primary) and with the
    expected-score decoder without constraint (the decoder of S013).
- **Reading:** the claim "local validation ≥ 0.70" stands if the S013 decoder scores ≥ 0.7000 on holdout.
  dev − holdout above 0.03 is flagged as overfitting (protocol section 6). No change to the pipeline after
  the run on the strength of its result.
- Note on what differs between dev and holdout questions: holdout draws use 46 players per level (460
  questions), dev 38 (380); otherwise the same construction.

## 24. S014 on the leaderboard (2026-11-11 20:57): public 0.7403, 20/120

- **S014** = `candidate_20261111_idc_allgal_stack_x_AB_free.csv` (all-players gallery): **public 0.7403**.
- Against S013 (validation gallery): **+0.036** on 46 differing public questions, each by one level. That is
  about 4 SE of that difference and three to four times what I predicted (+0.01).
  - Label-free, the larger gallery raised confident recognitions on test by 34% (section 22). On dev, going
    from the epoch-1 encoder to the final one (recognition roughly doubled) was worth +0.03 to +0.05, so
    +0.036 for +34% is more than that scaling gives. Part of it may be public-set luck; the private score
    will tell. It may also mean test players meet the 1,406 added players (calib / dev / holdout) more than
    proportionally. Not investigated.
- Ladder: 0.6312 (stack) → 0.6718 (+ identity) → 0.6898 (balance over 800) → 0.7041 (no balance) → **0.7403
  (all labelled players in the gallery)**.
- This file has no local validation of its own: the dev and holdout players are classes of its encoder. The
  local evidence for the method is the dev read and the holdout run of the validation-gallery pipeline.

## 25. Independent audit #3 of the dev pipeline (2026-11-11 20:50–21:03, before any holdout file existed)

Fresh agent, read-only, given the files and ten criteria, not my conclusions. **Verdict: no label leak found;
every number reproduces.** Its scripts: session scratchpad `audit3/` (c1_5.py, c5b.py, c7.py, c7b.py, c8.py,
dup.py, dup_sym.py).

- **Passed, by its own recomputation:**
  - Encoder run1: 6,452 classes, all gallery; no calib / dev / holdout game in its training or held-out games.
  - Every candidate list and pool-B row of the dev pipeline: gallery only. No holdout gid, player or file
    anywhere; the run1 embedding rows of the holdout games were all zero.
  - β, the identity model's weights, ρ and (a, c0) refitted from scratch: equal to the stored values. ρ
    recomputed with every non-gallery level blanked: identical.
  - Dev numbers recomputed with its own script, with all calib / dev / holdout levels blanked while building
    the evidence: pipeline 0.7454 (balanced), 0.7488 (expected score); stack 0.6797 / 0.6774. Paired
    difference +0.0714 ± 0.0083 (expected score), +0.0657 ± 0.0085 (balanced).
  - No duplicated games: 0 of 14,085 dev games copy a gallery game under the 8 symmetries; 0 of 10,000 test
    games copy a training game.
- **What weakens "one clean dev number" (its words, accepted):**
  1. Dev was scored more than twice: two formal reads, plus six later scripts that re-scored the same
     evidence files with dev labels (s14, s19, s21, s22, s23, s24).
  2. 0.7488 uses the expected-score decoder, promoted after dev was seen; its +0.0034 over balanced is
     selection-exposed. The balanced decoder on dev uses the 38-per-level construction, which is label-derived.
  3. Code is not pinned: the trial folder, `src/oppid.py` and `src/sid/` are untracked, and several scripts
     were edited after their outputs. Only the recomputations tie outputs to logic.
  4. Five of the seven dev-pipeline files were written after the all-players encoder had a usable checkpoint
     (10:16). Closed by recomputing them from run1 only (exact match).
  5. NB population statistics use the openings of all 1,000,000 training and 10,000 test games (moves only, no
     labels), so holdout and dev moves enter them.
  6. Transfer: recognition is rarer on test than on dev with the same gallery (share of sides with top
     p > 0.5: 0.210 vs 0.237).
- **Not audited:** the NB score files were not recomputed from moves (judged by code, shapes and times); the
  embeddings were not regenerated from the checkpoint; the stack's base models from earlier trials; the
  Nelder-Mead search for (aq, bq) was not rerun (its optimum's CE reproduces).
- **Consequence for the holdout run:** it is the one number none of the above touches. Changes made to the
  run script after the audit, before running (21:1x): a guard that hashes every non-holdout embedding row
  before and after the in-place update (`s25_emb_guard.py`), `only=holdout` for s15 so the calib / dev / test
  candidate files are not rewritten, and the draw range in two printed titles.

## 26. THE holdout run (2026-11-11 21:05–21:11, once; pre-registration in section 23)

Command: `bash logs/trials/rank-020-opponent-identity/run_holdout.sh` (exit 0, 6 minutes). Logs: `holdout_run.txt`,
`holdout_result.txt` (complete output). Nothing was fitted; nothing was changed afterwards.

| 500 holdout players, 460 questions per draw (46 per level) | balanced | expected score, no constraint (S013 decoder) |
|---|---|---|
| frozen stack, all 200 draws | 0.6924 ± 0.0096 | 0.6910 ± 0.0097 |
| frozen stack, draws 0–7 | 0.6940 ± 0.0103 | 0.6930 ± 0.0104 |
| **stack × identity (the S013 pipeline), draws 0–7** | **0.7691 ± 0.0098** | **0.7698 ± 0.0098** |
| stack × A only, draws 0–7 | 0.7625 | 0.7638 |

- **Reading against the pre-registration:** the S013 decoder scores 0.7698 ≥ 0.7000, so the local-validation
  claim stands. dev − holdout = 0.7488 − 0.7698 = −0.021: holdout is higher, so the overfitting flag
  (dev − holdout > 0.03) is not raised.
- **Gain from identity on holdout:** +0.077 (expected score), +0.075 (balanced), against +0.071 / +0.066 on
  dev. Same size on players that no choice in this trial ever saw. A paired SE was not computed, to keep
  holdout labels to the one scoring; each number's own SE is 0.010 and the dev paired SE was 0.008.
- By games per question (argmax): n=5 0.627 → 0.697, n=10 0.692 → 0.775, n=15 0.717 → 0.787,
  n=20 0.736 → 0.823. Question cross-entropy 1.071 → 0.856.
- Recognition on holdout sides: share with top p > 0.5 is 0.248 (dev 0.237, test 0.210).
- Guard: the SHA-256 of the 986,542 non-holdout rows of both run1 embedding files is the same before and
  after the in-place update (own 79ee154d…, opp 78ba3a29…).
- **What holdout does not say:**
  - It validates the validation-gallery pipeline (S013), not S014, which cannot be validated locally.
  - Local numbers overstate the leaderboard: the same pipeline is 0.7698 on holdout and 0.7488 on dev but
    0.7041 on public; the stack alone is 0.69 / 0.68 locally and 0.63–0.64 on public. Local questions are
    drawn 46 (38) per level from training players; the test mix and the test players' recognition rate
    differ. The gap is transfer, about 0.04–0.07, and it was there before this trial.
- Holdout is now spent. It must not be used to choose anything from here on.
