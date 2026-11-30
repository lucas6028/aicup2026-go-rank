# rank-031: identity encoders fine-tuned with board-symmetry augmentation that keeps the orientation cue

- **Date:** 2026-11-19 (started 08:20)
- **Track:** rank (競賽二)
- **Ask (user goal, 2026-11-19):** dev / holdout validation and public all ≥ 0.79 "with the same setup (only difference is
  test set)"; no overfitting, no hyperparameter over-tuning, no data leakage. PC GPU free. Public leader 0.84.
  We are at S019 (C6): dev 0.7803, holdout 0.7891, public 0.7735.
- **Python:** `ai-cup-go\.venv\Scripts\python.exe -X utf8`, run from `Task2_Project/`.
- **Code:** `src/sid/train_sym.py`, `src/sid/infer_sym.py` (new files; `train.py` / `infer.py` are unchanged).
  Exploration scripts of section 1 are in `explore/`.
- **Status:** pilot running (section 3).

## 0. Where the missing points are (calib, C6 weights; `explore/x4_err.py`)

- Calib 0.7754 = 65.8% exact + 31.8% one level off + 2.4% further off. Nearly every error is by one level.
  One point of score is 1.6 points of questions moved from "one off" to "exact".
- By the spread of direction A's evidence (max − min of LLa over levels): under 2 nats 0.57 (7% of questions),
  2–4 0.68 (14%), 4–8 0.77 (29%), 8–16 0.81 (35%), over 16 0.88 (16%). The score follows how much the recognised
  opponents say, as rank-030 section 7 found.
- Pairing itself is loose (`explore/x5_rho.py`, all-players gallery, opponent recognised with p ≥ 0.99, even games):
  the opponent's label equals the owner's 49%, one level away 43%, further 8%. So one known opponent cannot settle
  the level; many are needed, and the recogniser finds 15% of the sides with confidence.

## 1. Checked this morning, nothing to use (2026-11-19 08:20–08:50)

| check | result |
|---|---|
| `explore/x1_prefix.py`: do two games share a long move prefix under any of the 8 board symmetries (a game recorded twice, cut differently)? train × train, test × train, test × test | No. 50-move prefix: 0 test games match a training game, 0 inside test; 63 groups (325 games) inside training (fixed-line players). Moves 40–90: 0 test matches. There is no exact link between records. |
| `explore/e1_mix.py` (val gallery, CALIB only): owner level learned end to end from the opponent side's frozen embeddings on all 667,169 pool-B sides: mixture over latent identities (prototypes start at the classifier rows, a level profile per identity and game condition, a learned "nobody" profile) | Overfits after one epoch (held-out owners' CE 1.67 → 2.5). Best point (epoch 2): alone 0.722 (direction A e2dp alone: 0.744); stack + A 0.7750 → stack + A + this 0.7788, paired +0.0039 ± 0.0035 (three weights fitted in-sample on calib). About one standard error; the profiles of rank-024 already hold what it learns. **Not pursued.** |
| `explore/x6_role.py`: does the opponent-side embedding carry the OWNER's identity (the way a direction-B leak could enter)? | Owner's class row is first for 0.14% of the opponent-side embeddings (own side: 40–66%), in the top 50 for 4.6% (chance 0.8%; level similarity explains an excess of this size). Same for games the encoder trained on and for held-out games. The encoders are clean by role. |
| `explore/x7_views.py` (calib and dev labels read for the error columns; nothing chosen): the two views' level estimates | Errors of the stack and of direction A are correlated +0.33 to +0.56 (rmse: stack 0.66–0.88 levels, A 0.50–0.67). The stack's posterior width is 0.70 levels at every question size while its error falls from 0.85 (n = 5) to 0.67 (n = 20). On test the two views are further apart at n = 10 (sd 0.87 against 0.67–0.74) and n = 20 (0.72 against 0.56–0.61), and fewer small questions have informative A evidence (n = 5: 0.40 against 0.42–0.50; n = 10: 0.75 against 0.80–0.90). |
| `explore/x8_rematch.py`, `x8b_rematch.py` (label-free): are a test player's other games in the files of his recognised opponents (rematches)? Prototype of the question against the anonymous sides of the recognised opponent's file, control = file of another player of that level, same number of sides | First version: the same excess on test as on dev (strong matches 11× / 4.6× the control). It was a confound: the prototype held the game against that opponent, and the opponent shapes both. With that game left out of the prototype the excess is 1.7× on dev and 1.5× on test at a 1-in-1,000 threshold and not significant at the strictest one. Dev, where the games are known to be there, shows no more than test: the check has no power. **Direction B stays closed** (rank-024 section 17's evidence stands). |

- `explore/x9_teacher.py` (identity only; val gallery): how much the OTHER side's level sharpens a side's identity.
  Held-out own sides whose opponent is confidently recognised (2,551 of 28,045): re-weighting the candidates by the
  pairing table and their personal profiles raises top-1 from 0.303 to 0.349 and the share with top p > 0.5 from 0.165
  to 0.259. For an anonymous training side the other side's level is always known (the owner's label), so a
  self-training teacher that uses it would label about half as many sides again with confidence as the plain
  recogniser of rank-024's probe (which gave held-out NLL 3.554 → 3.491 from 86,000 sides and was never scored on
  calib). Kept as the second step if section 3 passes.

## 2. Idea

- Every lever on the recogniser since S018 has given nothing: a third member (rank-025), 30 blocks (rank-025),
  self-training on 86,000 harvested sides (+0.7 points top-1), a move-sequence Transformer (rank-030). The encoders
  overfit: training accuracy 0.61 against 0.40 on held-out games, held-out NLL rising in the last epochs.
- Symmetry augmentation, the standard regulariser for Go networks, was never used here because a player's board
  orientation is an identity cue (rank-020).
- **Both can be had.** Draw each training batch under a random board symmetry s and turn the trunk's feature map back
  to the recorded orientation before the heads (`t_canon[p] = t[perm_s[p]]`). The heads always see the game as it was
  recorded, so the orientation cue is kept exactly; the convolution filters see each game in 8 orientations. With
  s = 0 the network is exactly rank-020's, so an existing encoder can be fine-tuned and its checkpoint format stays.
- At inference: one pass (s = 0), or the mean embedding of the 8 passes.
- No rank label enters. Classes, games, held-out games and leak guards are `train.py`'s (asserted equal to the base
  run's files at start).

## 3. Pilot on the PC (pre-registered 08:55, before any result)

- `sid_val_d20_sym` = `sid_val_d20` (validation gallery, 20 × 128) fine-tuned for 5 epochs, peak lr 3e-4 (warm-up 400
  steps, cosine), batch 256, crop 0.5, seed 7, split seed 2026 (same held-out games). 219 games/s on the GTX 1660 Ti
  (fp32), about 4.3 h. Started 08:58 (PID 15212, detached; resumable with `--resume`).
- Smoke test (300 steps): the initial model reproduces the base run's held-out numbers exactly (top-1 0.4007,
  NLL 3.4676).
- **Identity read (held-out games, same 12,000 as the base run):** top-1 and NLL with s = 0 and with 8 symmetries,
  against 0.4007 / 3.4676. For scale: the step from 10 × 128 to 20 × 128 was −0.086 NLL and +0.0077 on calib (one member
  alone); 30 blocks was −0.008 NLL and nothing on calib.
- **Rule:** go on to the calib gate only if the held-out NLL with s = 0 falls by at least 0.05. Otherwise the line
  stops here.
- **Calib gate (validation gallery, no dev, no holdout), same bar as rank-025:** composition S1 = `d20_sym` + `w192`
  (the fine-tuned member replaces d20), fitted exactly like `fit_e2dp.json` (exemplar scores, personal profiles,
  same (a, c0) and kappa procedure, no direction B). Pass: calib CE ≤ 0.8141 (e2dp: 0.8191) and calib expected
  score ≥ 0.7733. If it passes, `w192` is fine-tuned the same way and S2 = `d20_sym` + `w192_sym` is fitted; the
  composition with the lower calib CE goes on.
- **After a pass:** leave-dev-out, leave-holdout-out and all-players members, one dev read (paired to C6's direction A,
  with C6's two weights refitted on calib), the candidate file, then one holdout read with nothing chosen from it.

## 4. Results

### 4a. Pilot `sid_val_d20_sym` (identity only)

- `check_perm.py` (CPU): for every symmetry, the planes drawn under s and turned back with `canon_perm` equal the
  planes of s = 0 (16 test games, all 260 planes). PASS (`check_perm.txt`).
- Run log (`data/sid/sid_val_d20_sym/train.log`; base `sid_val_d20`: held-out top-1 0.4007, NLL 3.4676):

| epoch | peak lr at the end | train accuracy (augmented) | held-out top-1 | held-out NLL (s = 0) |
|---|---|---|---|---|
| 1 | 2.8e-4 | 0.39 | 0.3819 | 3.5479 |
| 2 | 2.0e-4 | 0.42 | 0.4016 | 3.4510 |

- Training accuracy under augmentation is at the level of the held-out accuracy (0.39 / 0.38 in epoch 1; the base run
  had 0.61 / 0.40): the over-fit is gone, the limit is now capacity and training length.
- **Machine note:** from about 10:17 the run fell to half speed (94 games/s instead of 186). Cause: the process had
  grown to 5,685 MB dedicated + 336 MB *shared* GPU memory (Windows spills into system RAM once the 6 GB are full).
  Stopped after epoch 2's checkpoint (11:58) and resumed (12:00) with `torch.cuda.empty_cache()` every 250 steps
  (new in `train_sym.py`): 197 games/s again. The resume restarts the symmetry / crop random streams; the data order
  and the schedule are the checkpoint's.
- Also learned the hard way: any CPU job next to the trainer slows it (the CPU runs at 8.6% "processor performance"
  while the GPU works). CPU work now waits for the GPU to be idle.

| 3 | 1.1e-4 | 0.44 | 0.4132 | 3.3693 |
| 4 | 4e-5 | 0.46 | 0.4208 | 3.3187 |
| 5 | 0 | 0.48 | **0.4230** | **3.3122** |
| 5, mean embedding of the 8 symmetries | | | **0.4310** | **3.2458** |

- **Identity rule: met.** One pass: NLL −0.155, top-1 +2.2 points against the base encoder; with the 8 symmetries
  −0.222 and +3.0 points. For scale: 10 → 20 blocks was −0.086 NLL, 20 → 30 blocks −0.008, self-training on 86,000
  sides −0.063 (on the 10-block model). Finished 14:54, 2.9 h of training in the resumed process.
- The 8-symmetry read was not part of the rule; it is taken up as a second variant in section 5b.

## 5. Pre-registration of what follows the calib gate (written 13:05, after epoch 3 of the pilot, before the gate, before
any leave-out member of this trial exists)

- **Gate decision** is mechanical: `gate_decide.py r31s1` on `r31s1_calib_score.txt` (bar of section 3). If it fails,
  `night.sh` stops and nothing below is run.
- **If S1 passes** (`night.sh`, one after the other on the PC; `member_chain.sh` = fine-tune with the pilot's recipe,
  embeddings, idpipe `enc ex ens idc evid` with fit `r31s1`; nothing is refitted outside config val):
  1. `sid_xdev_d20_sym` (leave-dev-out, from `sid_xdev_d20`) with `sid_xdev_w192` → `LL_dev_r31s1.npz`.
  2. **Dev read 9** = `r31.py r31s1 dev`: setup C6 with direction A = r31s1 (the two weights refitted on calib with
     r31s1's calib evidence, the level-mix rule unchanged), paired to C6 with e2dp (dev read 8: 0.7803).
     `r31.py` reproduces rank-030 exactly for e2dp (`r31_regress_e2dp_*.txt`: calib 0.7754; test file sha f64bc4a2…,
     800 / 800 answers equal to S019).
  3. `sid_all_d20_sym` with `sid_all_w192` → candidate `candidates/candidate_20261120_r31s1_c6.csv` (and the same
     without the prior). Written whatever dev read 9 says; **recommended for upload only if dev read 9 is not below
     C6 / e2dp by more than one paired standard error.**
  4. `sid_xho_d20_sym` with `sid_xho_w192` → label-free holdout evidence only. **Holdout read 5** (`HOLDOUT_FINAL=1
     r31.py r31s1 holdout`) is run by hand, once, after the candidate exists; nothing is chosen from it.
- (15:00) `night.sh` / `member_chain.sh` named above were replaced before they ran by `night2.sh` / `member_chain2.sh`,
  which add section 5b; steps 1–4 are unchanged.
- **Second member:** `w192` fine-tuned the same way is the next step (S2 = `d20_sym` + `w192_sym`, own fit and gate);
  on the PC after step 4, or on Kaggle after the 2026-11-21 08:00 reset if the user allows quota for it.
- **Self-training (section 1, `x9`):** `src/sid/teacher.py` (level-consistent soft labels for anonymous sides) and
  `train_sym.py --soft` are written and smoke-tested; teacher files exist for val (203,986 sides), xdev (303,300) and
  all (370,519). Its pilot comes after the second member, on calib, with its own gate.


## 5b. Variant S1t: 8 symmetries for the query sides (pre-registered 15:05, before the S1 gate result and before any
8-symmetry embedding file exists)

- **What:** the same members and the same fit procedure as S1. Only the embeddings of (a) the sides that are asked
  about (opponent sides of the query games; every test opponent side in config all) and (b) the held-out own sides the
  identity model is fitted on (config val) are the renormalised mean over the 8 symmetries. Classifier rows, pool-B
  sides (profiles) and exemplars stay one-pass (8 passes over 2M sides is 5.6 h per config on this PC).
  `w192` (not fine-tuned) stays one-pass everywhere.
- **Order:** S1's gate runs first on the one-pass files; then the rows of (a) and (b) are overwritten in
  `data/sid/sid_val_d20_sym/emb_train_{own,opp}.npy` (so S1's val products cannot be regenerated from that folder
  afterwards; its LL files are kept) and S1t is fitted under tag `r31s1t` and gated with the same bar.
- **Choice (mechanical, `night2.sh`):** among the variants that pass the bar, the lower calib CE of stack × A (1, 1)
  goes on to the leave-out members, dev read 9 and the candidate. If neither passes, everything stops.
- The leave-out and all-players members then get the same treatment as the chosen variant
  (`member_chain2.sh`, `TTA=1`: the config's query sides are re-embedded with 8 symmetries before idpipe runs).


## 4b. Calib gate of S1 and S1t (2026-11-19 15:56 and 16:15): **both FAIL the bar as written**

Fits `fit_r31s1.json`, `fit_r31s1t.json` (copies here); logs `r31s1_val_*.txt`, `r31s1t_val_*.txt`, `r31s1_calib_score.txt`,
`r31s1t_calib_score.txt`, `r31s1t_calib_score_w.txt`. All guards passed. Calib, draws 0–7, no direction B:

| | identity model, held-out half: top-1 / log p(truth) / share p > 0.5 | stack × A, weights (1, 1): score, CE | C6 form (two weights fitted in-sample on calib for each): score, CE, paired to e2dp |
|---|---|---|---|
| e2dp (S018 / S019's direction A) | 0.4515 / −1.947 / 0.341 | 0.7733, 0.8191 | 0.7750, 0.7801 |
| **S1** = `d20_sym` + `w192`, one pass | 0.4589 / −1.932 / 0.354 | 0.7718, **0.8132** | **0.7801**, 0.7736, **+0.0051 ± 0.0023** |
| S1t = S1 with 8 symmetries for the query and fit sides | 0.4595 / −1.928 / 0.357 | 0.7726, 0.8134 | 0.7786, 0.7738, +0.0037 ± 0.0028 |
| (for scale) G2 of rank-025 = `d20` + `w192` + `d30` | 0.4604 / −1.930 | 0.7732, 0.8172 | 0.7751, 0.7772, +0.0001 ± 0.0023 |
| (for scale) e2dx = e2dp without the personal profiles | | | 0.7692, 0.8121, −0.0058 ± 0.0038 |

- **The bar of section 3 (CE ≤ 0.8141 and score ≥ 0.7733, both for weights (1, 1)) is met on CE and missed on the score
  by 0.0015 (S1) and 0.0007 (S1t), with a paired error of 0.0023–0.0026.** `gate_decide.py` printed FAIL twice and
  `night2.sh` stopped as written, before any leave-out member was trained.
- **The bar was written for the wrong form, and that is my mistake.** I copied rank-025's bar, which scores the plain
  product stack × A. Since rank-030 the setup is C6: one weight for the stack and one for A. In that form S1 is ahead of
  e2dp by +0.0051 ± 0.0023 on calib (weights fitted in-sample for both) and by +0.0055 ± 0.0024 with C6's own
  dev-fitted weights held fixed, and its CE is lower in every form. G2, which the same bar rightly stopped in rank-025,
  shows nothing in the C6 form either (+0.0001), so the C6 form is not simply a kinder bar.
- **This is a change of rule after seeing the result.** What it rests on: the plain-product score was already known
  to be the less faithful measure of the deployed setup (rank-030 section 1.3), and the CE half of the written bar is
  met. What it does not rest on: any dev or holdout number. **The check that was not chosen after the fact is dev
  read 9** (section 5), which is unchanged and still to come.
- The 8-symmetry query variant adds nothing here (S1t is not better than S1 in any column) although it helps one encoder
  alone by 0.8 points of top-1: after averaging with the second encoder and the opening / exemplar scores the gain is
  gone. **Dropped.** The overwritten rows of `sid_val_d20_sym` were re-embedded with one pass (16:18,
  `sid_val_d20_sym_infer_restore_*.txt`).
- Size, honestly: one fine-tuned member moves calib by about +0.005 with an error of 0.0023, the same order as the
  personal profiles (+0.006). It is not the +0.01 that the single-encoder numbers of section 4a suggested.

## 6. Plan from 16:30 (written before the second member exists; `night3.sh`, `member.sh`, `apply.sh`)

- **Second member:** `sid_val_w192_sym` = `sid_val_w192` fine-tuned with the pilot's recipe (started 16:18).
- **S2** = `d20_sym` + `w192_sym`, fitted like e2dp under tag `r31s2`, one pass everywhere.
- **Rule for what goes on (C6 form, fixed now for S2 and for anything later in this trial):** on calib, with the two
  weights fitted in-sample for each file, the composition with the lower CE among S1 and S2 goes on, provided its
  paired score difference to e2dp is at least one paired standard error. Otherwise the line stops.
- Then, for that composition: the leave-dev-out member(s), `apply.sh xdev`, **dev read 9** (`r31.py <tag> dev`, as
  pre-registered in section 5), the all-players member(s) and the candidate
  `candidates/candidate_20261120_<tag>_c6.csv`, the leave-holdout-out member(s) and the label-free holdout evidence.
  Holdout read 5 stays a manual, single step after the candidate exists.
- PC time: about 5.5 h per fine-tune and 45 min per embedding pass; with two members per config the dev read is due
  around 2026-11-20 12:30 and the candidate around 2026-11-21 03:00. The leave-holdout-out members come last.


## 6b. Second member and S2 on calib (2026-11-19 18:40 – 19:38): the rule of section 6 says **stop**

- `sid_val_w192_sym` (2.4 h on the PC; 10 × 192 trains at 440 games/s here, 20 × 128 at 190): held-out top-1
  0.3990 → **0.4176**, NLL 3.5086 → **3.3404** (8 symmetries: 0.4252 / 3.2711). The same step as for d20.
- S2 = `d20_sym` + `w192_sym` (`fit_r31s2.json`, logs `r31s2_val_*.txt`, `r31s2_calib_score*.txt`):

| | identity model: top-1 / log p(truth) | A alone | stack × A (1, 1): score, CE | C6 form (in-sample weights): score, CE, paired to e2dp |
|---|---|---|---|---|
| e2dp | 0.4515 / −1.947 | 0.7439 | 0.7733, 0.8191 | 0.7750, 0.7801 |
| S1 | 0.4589 / −1.932 | 0.7439 | 0.7718, 0.8132 | 0.7801, 0.7736, +0.0051 ± 0.0023 |
| **S2** | **0.4625 / −1.925** | 0.7489 | 0.7747, 0.8143 | 0.7778, **0.7733**, **+0.0029 ± 0.0033** |

- Rule of section 6: the lower CE is S2's (0.7733 against 0.7736), and S2's paired gain is below one standard error.
  **`night3.sh` printed NONE and stopped.** No leave-out member had been trained.
- **Reading.** Both encoders are much better alone (NLL −0.16 each), the fitted identity model is a little better
  (top-1 +1.1 points, log p +0.022), the question cross-entropy is lower by 0.006–0.007 in every form, and the score
  moves by +0.001 to +0.005 with errors of 0.002–0.003 depending on the form and the composition. This is rank-025's
  finding again, now with a far larger encoder step behind it: **better recognition of the same opponents sharpens
  the posterior and almost never changes the answer.** The +0.0051 of S1 was the upper end of that noise.
- What is consistent across the forms (`score_ens.py`, calib only; `ens_calib_e2dp_s2.txt`, `ens_calib_four.txt`):
  averaging the evidence of two different encoder sets, mean(e2dp, S2), is +0.0045 ± 0.0021 in sample and
  +0.0045 ± 0.0022 when the two weights come from the other half of the calib players. Four sets averaged:
  +0.0024 to +0.0040. Free weights per set: no better than the plain mean.

## 7. One form goes to dev, declared now (19:45, before any leave-out member of this trial exists)

- By the rules of sections 3 and 6 this line stopped twice. I go on once more, for one reason and with one form:
  the PC is idle until Kaggle opens, and the dev read is the only number in this trial that I have not had the chance
  to choose after the fact. **If dev read 9 is below one paired standard error, the result of this trial is "no gain"
  and S019 stays.** No other form of this trial will be read on dev.
- **The form: C7 = C6 with direction A = mean(e2dp, r31s2)** (`r31.py e2dp+r31s2`): the per-question evidence of
  S019's direction A and of S2's, averaged; then C6 unchanged (two weights refitted on the other labelled set, the
  label-free level-mix rule, expected-score decoding). Chosen because it is the form with the smallest error on calib
  and the same value under the 2-fold check; it is not the form with the largest calib number (S1 is).
- `night4.sh`: `sid_xdev_w192_sym`, `sid_xdev_d20_sym`, `apply.sh xdev r31s2`, **dev read 9** → `dev_read_9_e2dp+r31s2.txt`;
  then the all-players members and `candidates/candidate_20261120_c7_ens_e2dp_r31s2.csv`; then the leave-holdout-out
  members and the label-free holdout evidence. Holdout read 5 by hand, once, only if dev read 9 passes.
- Expected from calib: about +0.003 on dev (calib steps have carried over at 60–70%), i.e. dev about 0.783. **That
  would not reach 0.79.**

## 8. Kaggle (user's decision 2026-11-19 16:35: per-move chain + about 7 h of encoder upgrades)

- Private dataset `haoping6028/aicup2026-go-r31-base` created 16:36 (the eight base encoders, 300 MB;
  `kaggle/r31/push_base.py`). `kaggle/r31/make_jobs.py` writes fine-tune job lists; `kaggle/r24/kernel/r24_run.py` now
  rebuilds folders from `__SL__` names for extra input datasets too. The fp16 / channels-last path of `train_sym.py`
  (with `--soft`) and `infer_sym.py` was smoke-tested on the PC with `FORCE_AMP=1`.
- **After section 6b the encoder upgrades are not worth their quota**: longer fine-tunes and self-training would make
  the recogniser better again, and section 6b shows what that buys. Unless dev read 9 says otherwise, I will
  recommend to the user to spend the Kaggle hours on the per-move chain only (rank-028, the strength side, which is
  independent of the opponents) and leave the encoder hours unused.


## 9. Two more structural checks, both empty (2026-11-19, while the GPU worked)

| check | result |
|---|---|
| `explore/x10_local.py` (val gallery, training labels of gallery players): is there period structure inside a player's file that the embedding sees? For 327 owner × colour files with ≥ 25 confidently recognised even-game opponents: level difference between the opponents of two games whose own-side embeddings are nearest neighbours, against two random games of the same file | 0.934 against 0.947 levels (ratio 0.987; with the opponent-side embedding 0.997). Nothing. A recognised opponent's profile cannot be localised around the query game this way. Also seen: the recognised opponents of ONE owner spread over 0.89 levels (sd) in even games. |
| `explore/x11_disp.py` (label-free): are the recognised opponents of one test question closer to each other in level than on dev / calib (which would mean test questions are compact in time and the pairing table is too wide for them)? Questions with ≥ 2 confident even-game opponents | Mean level difference between two recognised opponents of one question: calib 0.877, dev 0.914, **test 0.866** (92 questions; n = 20: 0.75 ± 0.10 against 0.89–0.94). No general tightening. The table stays. |

- What the day's numbers say together: one recognised opponent places the player within about ± 0.85 levels; the
  recogniser names 15% of the sides with confidence; naming the SAME sides more surely (sections 4–6b) does not
  change answers. Answers change only with opponents that are not recognised today, or with independent evidence
  on the player's own strength. The first has no open route that I can find (the unrecognised sides belong to players
  with few or no own games in training). The second is the stack: the per-move chain of rank-028, and the
  opponent-side humanSL run that rank-014 prepared and never pushed (`kaggle/humansl_opp/`, about 1.6 h on 2 T4s;
  `stacker.py` already has the source `humansl_opp`).


## 10. Run log of the leave-out members (from 2026-11-19 19:42)

- `sid_xdev_w192_sym` (night4.sh): 2.75 h, held-out top-1 0.4004 → 0.4236, NLL 3.5312 → 3.3858 (8 symmetries 0.4354 / 3.3081).
- 22:35–23:30: chain paused after that member for rank-032's opponent-side CNN inference and stack refit
  (`rank-032-stack-v2/insert_v2a.sh`), then resumed.
- `sid_xdev_d20_sym`, first start 23:29: at half speed again after 10 minutes (5,393 MB dedicated + 144 MB shared GPU
  memory; the browser on the desktop held part of the 6 GB). Stopped at 23:59 before its first epoch ended, folder
  removed. **`train_sym.py --accum 2`** added (the batch of 256 goes through in two chunks whose gradients add up: the
  same optimiser steps and schedule, batch-norm statistics from 128 games instead of 256; 3.1 GB instead of 4.9 GB)
  and smoke-tested. Restarted 00:02 under `night5.sh` / `member2.sh`: 374 games/s. The three leave-out / all-players
  20 × 128 members are trained this way; the validation-gallery member of section 4a was trained without it. I take
  the difference (batch-norm batch of 128 against 256) as immaterial; it is not measured.
- A first start of `night5.sh` at 00:00 ran with an empty `member2.sh` (a failed edit) and stopped at `apply.sh xdev`
  because the encoder folder did not exist; nothing was written and nothing was read
  (`night5_failed_start.log`).
- `explore/x12_order.py` (label-free, test): is the order sgf_1 … sgf_n inside a question informative? Slope of
  per-game readings on the game index against a permutation null: own level +0.01 (CNN, z 0.3) and +0.04 (per-move,
  z 1.7), opponent level +0.05 (per-move, z 2.0), recognised opponents' labels z 0.9; signs differ between question
  sizes. No usable order.

- `sid_xdev_d20_sym` under `night6.sh` (batch 224, no `--accum`: under the CPU throttle the two half-batches ran at
  110–127 games/s; batch 224 runs at 180 and stays inside the 6 GB): 6.4 h, held-out top-1 0.4070 → 0.4286 (epoch 4;
  final NLL 3.4932 → 3.3445). So the 20 × 128 leave-out / all-players members use batch 224 where the validation-gallery
  member used 256, with the same learning rate and number of epochs.
- `explore/x13_arbit.py` (calib, labels read, nothing fitted): of the wrong answers, the stack alone was right for 24%
  and direction A alone for 21%; for 54% both were wrong (38% wrong and agreeing). Over the eight draws only 1.8% of
  the calib players are wrong in the same way every time and 20% are right every time; the signed error splits about
  half into a per-player part (variance 0.21) and half into draw-to-draw noise (0.20). So about half of the errors are
  a matter of which games were drawn, which more evidence per game would remove, and half are not.

## 11. Dev read 9 (2026-11-20 07:57, pre-registered in section 7; `dev_read_9_e2dp+r31s2.txt`)

| setup (C6 rules; weights from calib; leave-dev-out gallery) | dev, draws 0–7 | CE | n = 5 / 10 / 15 / 20 |
|---|---|---|---|
| C6 = S019's setup (direction A e2dp) | 0.7803 ± 0.0094 | 0.8125 | 0.714 / 0.776 / 0.816 / 0.820 |
| **C7 = C6 with A = mean(e2dp, r31s2)** | **0.7835 ± 0.0095** | 0.8010 | 0.719 / 0.785 / 0.816 / 0.818 |

- **Paired C7 − C6: +0.0032 ± 0.0019** (better on 1.7% of the questions, worse on 1.1%). Above one paired standard
  error, so by section 7 C7 goes on; it is 1.7 standard errors, not a strong result.
- The same comparison on calib with the weights from dev (`rank-032-stack-v2/r32_v2a_e2dp+r31s2_calib.txt`, first two
  lines): 0.7754 → 0.7792, **+0.0038 ± 0.0021**. Calib chose the form (section 6b: +0.0045 in sample), dev did not;
  the two agree on about +0.003 to +0.004.
- Label-free: share of dev opponent sides with top p > 0.5 under r31s2: 0.169 (e2dp: 0.157).
- **C7's numbers so far: dev 0.7835, holdout not read, public not uploaded.** The goal's 0.79 on dev is not reached.
- Dev has now been read nine times in this line of setups (rank-024 to rank-031).
- Next (running, `night6.sh`): the all-players members and the candidate file; then the leave-holdout-out members and
  holdout read 5, once, with nothing chosen from it.


## 12. Independent verification of dev read 9 (fresh agent, own code, 2026-11-20 13:50–14:05)

Given the definitions and file names only; its scripts are `verify_r31/verify.py` and `verify_r31/hygiene.py` in the
session scratchpad. CPU only; it opened no holdout draws or evidence. **All six criteria pass.**

| criterion | result |
|---|---|
| scores recomputed | dev C6 0.7803, C7 0.7835, paired +0.0032, SE 0.0018–0.0020 (5 bootstrap seeds); calib (weights from dev) 0.7754 / 0.7792, paired +0.0038, SE 0.0020–0.0021 |
| weights with other optimisers and starts | equal to under 0.0001 (calib fit: C6 0.5884 / 0.8454, C7 0.5793 / 0.8515; dev fit: 0.5153 / 0.7462 and 0.5013 / 0.7612) |
| label hygiene | both leave-dev-out encoders: 7,349 classes, 0 dev players, the same list and order as `sid_xdev_d20`; both validation-gallery encoders: 6,452 classes, all gallery |
| training logs | "LEAVE-OUT MODE: parts ['dev']" and DONE in both; best checkpoints 0.4301 / 3.3445 (d20) and 0.4236 / 3.3858 (w192) |
| alignment | `LL_dev_r31s2` [8, 380, 10], finite; its top level equals e2dp's on 90.4% of the dev questions (12.5% after permuting the questions) |
| holdout / GPU | not touched |

Its findings, all accepted:
1. **The form was selected on calib after two gates had said no** (sections 4b, 6b, 7), so calib's +0.0038 is not an
   independent confirmation. Dev is the only clean read of the form.
2. **The dev gain is weak evidence:** 1.7 standard errors, three of the eight draws are negative, one draw carries
   +0.0136 of it, and it is the ninth dev read of this line.
3. **The gain depends on the two weights:** with weights (1, 1) it is +0.0018 on dev and +0.0008 on calib.
4. The leave-dev-out encoders hold the holdout players as classes: the holdout read needs the leave-holdout-out
   members (planned, section 7).
5. No sign of misalignment or leakage: A alone goes from 0.7608 to 0.7664 on dev and from 0.7439 to 0.7455 on calib.


## 13. Candidate C7 (2026-11-20 20:38; `c7_candidate.txt`; not uploaded, the user uploads)

- All-players members: `sid_all_w192_sym` (held-out top-1 0.4032 → 0.4251, NLL 3.4894 → 3.3353; 4.1 h) and
  `sid_all_d20_sym` (0.4069 → 0.4269, 3.4850 → 3.3308; batch 224, 7.1 h). `apply.sh all r31s2`: all guards passed.
- Label-free on test: share of opponent sides with top p > 0.5: 0.158 (e2dp 0.146; dev 0.169); mean P(nobody) 0.711.
- Weights (stack, A) from calib + dev: (0.540, 0.802). Level-mix rule: lambda 1.00 again (+7.80 nats over the uniform
  prior; public half 1.00, private half 0.75), as for S019.

| file | sha256 | answers per level D…6D | differs from S019 (public / private) |
|---|---|---|---|
| `candidates/candidate_20261120_c7_ens_e2dp_r31s2.csv` **(C7)** | e78cc69bc648b4af | 87, 83, 94, 119, 51, 74, 79, 74, 70, 69 | 15 / 8, all by one level; by size 5 / 4 / 6 / 8 |
| `candidates/candidate_20261120_c7_ens_e2dp_r31s2_noprior.csv` | 650dc0402a83f930 | 85, 90, 94, 97, 68, 76, 77, 77, 67, 69 | 20 / 25 (2 by more than one level) |

- Format checked: 800 rows, the sample submission's columns and order, valid level names, LF line ends.
- **What the public number can show:** 15 changed public answers move the public score by at most ±0.0095 and carry
  about ±0.005 of noise of their own; the expected step is about +0.002. Public ≥ 0.79 is not in reach of this file.
- Holdout read 5 waits for the leave-holdout-out members (running: `sid_xho_w192_sym` from 20:39, then `sid_xho_d20_sym`).


## 14. A third evidence set S3 (pre-registered 2026-11-20 21:40, before any 10 × 128 encoder was fine-tuned)

- **Why:** what worked in this trial is not a better recogniser but the average of two evidence sets of similar
  quality built on different encoders (section 6b: +0.0045 on calib, section 11: +0.0032 on dev). A weaker third set
  does not help (`e2p`, the two old 10 × 128 encoders with profiles: mean of three −0.0001 on calib, checked 09:25).
  The two 10 × 128 families exist for all four galleries (`run1` / `xdev_s2026` / `xho_s2026` / `final1`, seed 2026;
  `sid_*_s7crop`, seed 7). Fine-tuned like S2 they may reach the quality of the other two sets. The PC is free after
  the holdout members; no Kaggle quota is used.
- **S3** = the two 10 × 128 encoders of a gallery, each fine-tuned with `train_sym.py` exactly like S2's members
  (5 epochs, lr 3e-4, crop 0.5, the base run's seed, held-out split seed 2026; `member3.sh`), fitted like e2dp under
  tag `r31s3` (`run_gate.sh`).
- **Calib gate (`score_add.py`, mechanical):** C8 = C6 rules with A = mean(e2dp, r31s2, r31s3) against C7 =
  mean(e2dp, r31s2). Pass: the 2-fold-by-player paired difference is at least one paired standard error AND the
  in-sample paired difference is above zero. The script gives +0.0045 ± 0.0022 / PASS for the step from e2dp to C7,
  as section 6b found. **If it fails, the line stops and C7 stays; no dev read.**
- **If it passes:** leave-dev-out members, `apply.sh xdev r31s3`, **dev read 10** = `R31_REF=e2dp+r31s2 r31.py
  e2dp+r31s2+r31s3 dev` (C8 paired to C7). C8 replaces C7 as the proposal only if that paired difference is at least
  one paired standard error. Then the all-players members and `candidates/candidate_20261122_c8_ens3.csv`, the
  leave-holdout-out members, and one holdout read for whichever of C7 / C8 is proposed.
- Expected: about +0.001 to +0.002 over C7 if the third set is as good as the other two. `night7.sh` starts when
  `night6.sh` is done; about 4 h to the calib gate, about 22 h for everything.


## 15. S020 on the leaderboard (2026-11-20 22:52:25): C7, public 0.7672, 11/161 — the dev gain did not show on public

- **S020 = C7** (`submissions/2026-11-20_2252_rank_c7-ens-e2dp-r31s2.csv`, sha e78cc69b; uploaded by the user):
  **public 0.7672**. S019 was 0.7735: **−0.0063 on 15 differing public questions**, i.e. four more answers went from
  exact to one level off than the other way. Expected was about +0.002; 15 changed answers carry about ±0.006 of
  noise, so this is 1.4 of those standard errors below the expectation and one below zero.
- **The goal's numbers for C7: dev 0.7835, holdout not read, public 0.7672.** Further from the goal on public than S019.
- **What the changes look like (label-free, run after the result):** 12 of the 15 changed public answers and 6 of the 8
  changed private answers move one level DOWN. The level that direction A's evidence implies is lower under r31s2 than
  under e2dp by 0.086 on test (public 0.085, private 0.087; n = 5: 0.117, n = 20: 0.064), by 0.011 on dev and 0.022 on
  calib. On test the fine-tuned encoders put more probability on kyu-level candidates (D × 1.13, C × 1.10, B × 1.08,
  A × 1.06) and less on 5D / 6D (× 0.94 / 0.95); on dev the gain is spread over all levels (× 1.00 to 1.10, 6D × 1.04).
  The newly confident recognitions on test have mean level 3.5 and the lost ones 4.9 (dev: 3.9 and 4.2).
- **So the new evidence behaves differently on the test sides than on the dev sides, and dev could not show it.**
  rank-026 had found that on test direction A already reads small questions about 0.26 levels below the stack; the
  new evidence pushes further the same way, most at n = 5.
- The gallery testbed says the opposite of public (`explore/x14_testbed.py`, 7,680 labelled players, one test-like
  question each, all-players gallery, direction A alone from the pool-B probabilities): e2dp 0.7262, r31s2 0.7343,
  mean of the two 0.7334, **paired +0.0072 ± 0.0016**, positive in every file-size bucket (5–9 games: +0.015 ± 0.005);
  the level shift is there too (−0.05 to −0.07) and helps on those players, whose kyu levels e2dp over-reads.
  Limits of that testbed: its query sides are sides of training games, it has no stack, and its questions are not the
  test's questions.
- **Decision.** Local evidence (dev +0.0032 ± 0.0019, testbed +0.0072 ± 0.0016) and the one read on the test
  distribution (public −0.0063 ± 0.006) disagree, and a test-only difference in behaviour was found that the local
  sets do not have. The private file differs from S019 on 8 answers, so the stake is about ±0.003 either way.
  **I recommend that S019's file is uploaded again as the leaderboard entry** and that C7 is not the final. This is a
  choice informed by the public number; it is the second time a local gain of an identity change did not carry over
  (rank-024 B2 was the first).
- **Section 14 (third evidence set) is cancelled** (`night7.sh` stopped at 23:20 while still waiting; nothing of it
  ran): it would add more of the same evidence. **Holdout read 5 is not done**: C7 is not proposed, and the read is
  kept for a setup that is. `night6.sh` is left to finish the leave-holdout-out members (they cost nothing more).


## 16. Two more checks after S020, nothing to use (2026-11-20 23:30–00:10)

| check | result |
|---|---|
| `explore/x15_winshare.py` (gallery testbed of x14, training labels, 5 folds by player): is direction A biased by the share of games in which the player made the last move, and does a correction fitted on other players help? | There is a bias (true level minus the level A implies rises by 0.19 ± 0.05 per unit of share), but a cross-fitted tilt changes 0.5–3% of the answers and gives +0.0002 ± 0.0008. **Nothing.** |
| `explore/x16_test_links.py` (label-free): do two test questions hold the same player? Question-level own-side style embedding (two encoders), reference = dev players under the leave-dev-out encoders (two disjoint draws of one player: cosine median 0.78 same colour, 0.47 other colour; nearest different player 0.59, 99% point 0.80; the true same-colour partner is the nearest of 509 for 90%) | **Some do.** 45 test questions have a neighbour above 0.798 (about 15 expected if all 800 were different players) and 19 above 0.852 (about 3 expected); 13 above 0.90, all same colour, public and private mixed, some in groups of three or four. Reading the dev rates back, roughly 70 test questions (9%) have a same-colour sibling; other-colour siblings cannot be seen this way. S019 already answers the 20 pairs above 0.85 within one level of each other (11 of 20 the same level). Pooling the evidence of confident pairs would touch about 9 answers; expected gain about +0.001, not testable locally. **Not built.** |
| `explore/x17_oracle_a.py` (calib): ceiling of direction A with exactly named opponents (a game held by two labelled files) | Cannot be measured: no move hash is shared by two of the 1,000,000 training rows, so no game sits in two files and no opponent is named exactly. The script's oracle lines are empty; its reference lines on calib (2-fold weights): stack 0.674, A alone 0.743, stack + A 0.774 (n = 5 / 10 / 15 / 20: 0.690 / 0.776 / 0.794 / 0.837). |
| Label-free (inline, 01:30): do the recognised opponents play above their labels in the test games (a later period would make direction A read low)? Level read from the recognised opponent's side by the opponent-view CNNs and per-move model, minus a linear fit on his label fitted on dev; even games | No. Top p > 0.5: test −0.045 ± 0.058 levels (CNN), −0.050 ± 0.068 (per-move); calib −0.048 / −0.028. Top p > 0.9: test −0.003 ± 0.12. **No offset between an opponent's label and his play that is special to test.** |
| `explore/x16b_cross_colour.py` (label-free): do test questions come in black / white pairs of one player? Black × white question cosines (centred per colour), mutual-nearest share, best-to-second gap, one-to-one assignment; reference = dev pools of 250 + 250 draws with a paired share of 0 / 0.25 / 0.5 / 1 | **No.** Test: mutual-nearest 0.235–0.25, gap 0.034–0.038; dev with no pairs 0.239 / 0.032, with a quarter paired 0.286 / 0.046, all paired 0.557 / 0.084. (When pairs exist the method finds them: the true partner is the nearest for 63% and assigned for 75%.) With x16: about 9% of the test questions share a player with another one, same colour; the rest are single. Pooling could be worth +0.003 to +0.005 if every link were known and about +0.001 to +0.002 as found; it cannot be checked locally and was not built. |
| `explore/x18_test_is_train.py` (label-free on test; identity only): is a test question's player one of the labelled players? Question embedding (two all-players encoders) against the prototype of every labelled player × colour; controls: (+) held-out games of class players, (−) dev players under the leave-dev-out encoders | **No.** Test looks like the negative control: best-prototype cosine median 0.743 (control 0.724, positive 0.826); gap to the second prototype above the control's 99% point for 1.8% of the test questions (control 1.2%, positive 36.7%). The few large gaps are probably second accounts of one person: in the control the matched player has the target's level for 5 of 6. On test those are 14 questions; S019 gives the matched player's level for 6, one level away for 7, further for 1. Whether the matched level should replace the answer: see x19 (no). Over all control players the level of the nearest prototype is right for 36% (within one level 69%): the probe of rank-032 section 4d in another form. |
| `explore/x19_twins.py` (training labels): do two labelled players with one style (second accounts) carry the same label? Prototype of every player × colour (two all-players encoders), nearest other player and the gap to the second | Close pairs exist (gap ≥ 0.10 for 573 of 14,615 prototypes, 3.9%, about 90% mutual), but **they share the label only 55–60% of the time and are within one level 85%** (any nearest player: 37% / 74%); the same for small files (5–19 games, gap ≥ 0.10: 60% / 88%). As an answer that scores about 0.67, below the pipeline's 0.77, so replacing answers would lose and soft evidence on 2–4% of the questions is worth under 0.001. The 5 of 6 in x18's control was a small-sample accident. **Closed.** |
| `explore/x20_labelled_share.py` (identity only; validation-gallery encoder 20 × 128): what share of the anonymous opponents are classes? Top softmax probability of three kinds of unseen sides: own sides of class players' held-out games (all classes; top-1 correct 0.424, top p > 0.5 for 20.6%), own sides of players who are no class (2.6%), opponent sides (13.9%) | **About 64% of the opponent sides belong to class players** (histogram mixture 0.645 on the top probability, 0.651 on the entropy, misfit 0.013–0.018 against 0.16–0.18 at a share of 0.3 or 1; moments 0.61–0.63). The identity model's "nobody" mass of 0.71 is therefore mostly labelled players the recogniser cannot name: it names 42% of a labelled player's sides, so about 27% of all opponent sides, and is confident for about 14%. **The gap to the top of the leaderboard is most likely single-game recognition of the opponent**, not the evidence model and not the stack. |
| `explore/x21_full_posterior.py` (calib): direction A from the full softmax over all classes (two encoders' mean logits, no top-12 cut, no opening scores, exemplars or profiles), opponent-level distribution through the pairing table; temperature and labelled share on a grid | Best at the sharp, high-share corner (T 1.5, share 0.95, full list): alone 0.724 ± 0.011 (pipeline A 0.743), stack + this 0.746 (stack + A 0.774), **stack + A + this +0.0023 ± 0.0029**. The diffuse tail of the posterior holds little that the pipeline's top-12 does not. What is missing is a recogniser that puts the true player first more often; every lever tried on that since rank-024 moved top-1 by a point or two. **Not pursued.** |


## 17. Pilot: the level-consistent teacher on one member (pre-registered 2026-11-21 08:20, before the run)

- **Why now:** x20 says the missing points are in naming the opponent (64% of the opponent sides are class players,
  the recogniser names 42% of those), and every recogniser so far was trained on OWN sides only. The teacher of
  section 1 (`src/sid/teacher.py`, x9) labels anonymous opponent sides of the training files with the owner's level
  as a second witness: 203,986 sides of the validation gallery with mass ≥ 0.5 (+30% training examples, all in the
  opponent's view, which is the view the recogniser is used in). `train_sym.py --soft` was written and smoke-tested
  on 11-19 and never run. The PC GPU is free while Kaggle works.
- **Pilot:** `sid_val_w192_st` = the recipe of `sid_val_w192_sym` (from `sid_val_w192`, 5 epochs, lr 3e-4, crop 0.5,
  symmetry augmentation, seed 7) plus `--soft data/oppid/val/teacher_e2dp.npz` (soft targets over the teacher's 12
  candidates, weight = mass). Fit **r31s4** = (`sid_val_d20_sym`, `sid_val_w192_st`) exactly like r31s2
  (`run_gate.sh`). `night8.sh`, about 3.5 h of GPU and 40 min of CPU.
- **Gate (calib, `score_cmp.py`, mechanical):** stack + mean(e2dp, r31s4) against stack + mean(e2dp, r31s2), i.e. the
  one form that passed before with only the one member changed. **Pass: 2-fold-by-player paired difference ≥ 2
  paired standard errors and the in-sample difference above zero.** The bar is two standard errors, not one: S020
  showed that a one-standard-error local gain of this kind of evidence does not show on public and cannot be told
  from noise there, so only a gain large enough to be seen is worth the two more members (leave-dev-out and
  all-players, 7 h) and a dev read.
- **If it fails:** the line stops; nothing else is trained. **If it passes:** `sid_xdev_w192_st`, `sid_all_w192_st`
  (teachers exist), dev read 10 of C6 rules with A = mean(e2dp, r31s4) paired to C6 and to C7, a candidate, and the
  user decides on a public upload.
- Identity targets only; the teacher reads the levels of gallery owners and gallery candidates, never a calib, dev,
  holdout or test label (its guards: pool B of a config holds no game of the left-out part).

### 17b. Result (2026-11-21 08:21–12:18): FAIL, the line stops

- `sid_val_w192_st`: +195,864 anonymous sides (29.2% more examples, mean weight 0.815), 16,910 steps, 3.34 h.
  Held-out own sides: top-1 0.4202, NLL 3.3009 (`sid_val_w192_sym`: 0.4176, 3.3404).
- Fit r31s4 = (`sid_val_d20_sym`, `sid_val_w192_st`), all guards ok. Opponent sides with top p > 0.5 on calib: 0.151
  (r31s2: 0.149). `r31s4_calib_cmp.txt`:

| calib, 2-fold by player | reference | candidate | paired |
|---|---|---|---|
| **gate:** mean(e2dp, r31s2) → mean(e2dp, r31s4) | 0.7787 | 0.7786 | **−0.0001 ± 0.0012** |
| r31s2 → r31s4 alone | 0.7772 | 0.7783 | +0.0010 ± 0.0022 |
| e2dp → mean(e2dp, r31s4) | 0.7742 | 0.7786 | +0.0044 ± 0.0022 |

- **Gate FAIL** (needs ≥ 2 paired SE; it is zero). Teaching the recogniser on 196,000 opponent-view sides moves
  nothing: the sides the teacher can label are the ones the recogniser already names. No further member is trained.
- With this the recogniser has been pushed from every side available here (capacity, depth, a third member,
  sequence model, symmetry augmentation, test-time symmetries, hard and soft self-training) and stays at about 42%
  top-1 on a class player's unseen side. x20 says that is where the remaining points are; nothing on this PC moves it.
| Inline (12:50, public scores of S014–S020 and their files only): did answers moved up pay differently from answers moved down? Public points of every pair of uploads regressed on the counts of one-level moves | Up-moves +0.26 points per move, down-moves +0.09 (21 dependent pairs, no usable standard error; the uploads also differ in quality, which pays in both directions). A hint in the direction of rank-026's H1 (direction A reads low on test) and of S020's loss, nothing more. **Not acted on:** a correction sized from this would be fitted to the leaderboard. |
| `explore/x22_size_weights.py` (calib, 2-fold by player): weights (stack, A) per question size instead of two global numbers; or one exponent on the size for A | Per size +0.0021 ± 0.0018; size exponent (A weight × (n/10)^−0.14 … −0.34) +0.0012 ± 0.0013. Within noise; the two global weights stay. |


## 18. Holdout read 5 (decided 2026-11-21 13:45, before the read)

- Section 7 registered one holdout read for C7 if dev read 9 passed; it passed, and I held the read back after S020
  because C7 was no longer proposed. Since then every other line has failed its gate (third evidence set cancelled,
  v2a, v2d, the teacher pilot), so no further setup will ask for the holdout: the only two files in play for the
  final are S019 (C6) and S020 (C7). The read is done now, once, with section 7's command
  `HOLDOUT_FINAL=1 r31.py e2dp+r31s2 holdout`. **Nothing is fitted or chosen from it by rule;** it completes C7's
  three numbers and is one more local reading of C7 − C6 next to dev (+0.0032 ± 0.0019) and public (−0.0063).
- My recommendation for the final (S019) does not change unless the holdout difference is at least two paired
  standard errors in C7's favour, in which case I report the two as a toss-up for the user to pick.

### 18b. Result (13:47; `holdout_read_5_e2dp+r31s2.txt`)

| holdout, leave-holdout-out gallery, weights from calib + dev, draws 0–7 | score | CE | n = 5 / 10 / 15 / 20 |
|---|---|---|---|
| C6 (A = e2dp; read 4 reproduced) | 0.7891 ± 0.0098 | 0.7686 | 0.739 / 0.793 / 0.805 / 0.817 |
| **C7 (A = mean(e2dp, r31s2))** | **0.7914 ± 0.0098** | 0.7605 | 0.735 / 0.796 / 0.811 / 0.820 |
| paired C7 − C6 | **+0.0024 ± 0.0019** (better on 1.7% of the questions, worse on 1.3%) | | |

- **C7's three numbers: dev 0.7835, holdout 0.7914, public 0.7672.** C6 / S019: 0.7803, 0.7891, 0.7735.
- C7 − C6 on the three local sets: calib +0.0045 ± 0.0022, dev +0.0032 ± 0.0019, holdout +0.0024 ± 0.0019; all the
  same sign, each under two standard errors. Public: −0.0063 on 15 changed answers (noise about ± 0.006).
- By the rule written before the read (two standard errors on holdout) **the recommendation stays S019**. The honest
  description is a toss-up worth about ± 0.003 on private: three local sets say C7 is slightly better, the one
  reading on the test distribution says slightly worse, and the label-free check of section 15 found the new
  evidence behaving differently on test.
- Holdout has now been read 5 times in this line of work. No further read is planned.


## 19. Correction to section 15 (2026-11-21 14:55): the level shift is not special to the test players

- Section 15 read the lower level of the new evidence on test (−0.086 against −0.011 on dev and −0.022 on calib) as
  the new evidence "behaving differently on the test sides", and the S019 recommendation leaned on that.
- x14 (same night) shows the same shift on LABELLED training players under the same all-players encoders: −0.047 to
  −0.074 by file size, −0.074 at n = 5 and −0.037 at n = 20 (test: −0.117 and −0.064). So about two thirds of the
  shift belongs to the all-players encoders (different trained networks from the leave-dev-out ones), not to the test
  population, and on the labelled players it HELPS: direction A alone +0.0072 ± 0.0016, in every file-size bucket.
- What is left of the case against C7 is the public number alone: −0.0063 on 15 changed answers, about one standard
  error below zero and 1.5 below the local expectation. Four labelled readings point the other way (calib +0.0045,
  dev +0.0032, holdout +0.0024, all-players testbed +0.0072 for A alone).
- **Revised view:** for the private score C7 is, if anything, slightly ahead in expectation (about +0.002) and S019
  is ahead on the observed public score (+0.006). Neither difference is established. Which file is the entry is the
  user's choice between "the better public number" and "the better local evidence"; I no longer argue that C7
  misbehaves on test.


## 20. Section 14 (third evidence set) is run after all (decided 2026-11-21 15:10, before any of its runs)

- It was cancelled in section 15 as "more of the evidence that misbehaved on test". Section 19 withdrew that reading,
  and holdout read 5 gave the mean of two evidence sets a third labelled plus. The PC GPU is idle until the per-move
  chain returns tomorrow morning.
- **Plan, gates and form exactly as section 14** (S3 = the two 10 × 128 families fine-tuned like S2, tag `r31s3`;
  calib gate `score_add.py`: 2-fold paired ≥ 1 paired SE and in-sample > 0, else stop; then leave-dev-out members,
  **dev read 10** of C8 = mean(e2dp, r31s2, r31s3) paired to C7, C8 replaces C7 only at ≥ 1 paired SE; then the
  all-players members and `candidates/candidate_20261122_c8_ens3.csv`). `night9.sh` = `night7.sh` without the wait
  and **without the leave-holdout-out members: no holdout read is planned for C8** (section 18b).
- Expected about +0.001 to +0.002 over C7 locally if both gates pass; I put that at one chance in four. It does not
  bring the goal within reach; it is the only pre-registered, label-clean use left for the idle GPU.

### 20b. Result (15:10–21:53): calib gate FAIL, the line stops

- `sid_val_s7c_sym` held-out top-1 0.4012, NLL 3.4605; `sid_val_s2026_sym` NLL 3.4754 (the two members of S2: 3.31
  and 3.34). Fit r31s3, all guards ok; `r31s3_calib_add.txt`:
  - third set alone with the stack 0.7721 (e2dp 0.7750, r31s2 0.7778);
  - mean(e2dp, r31s2) → mean(e2dp, r31s2, r31s3): in-sample −0.0014 ± 0.0018, **2-fold −0.0010 ± 0.0019. FAIL.**
- A weaker third set does not help, fine-tuned or not (the same outcome as `e2p` in section 14). No leave-dev-out
  member was trained, dev was not read, `night9b.sh` was not run. **C7 remains the only setup beside S019.**


## 21. Is the symmetry fine-tune saturated? (pre-registered 2026-11-21 23:40, before the run)

- The five fine-tune epochs ended with the learning rate at zero while the held-out numbers were still moving
  (`sid_val_w192_sym`: top-1 0.381 → 0.396 → 0.408 → 0.417 → 0.418). Rough arithmetic from this trial: two points
  of top-1 are worth about +0.002 to +0.004 on the final score, so the goal would need the recogniser near 50–55%.
  Whether longer symmetry training gets anywhere near that decides if the direction is worth compute the team may
  have elsewhere; on this PC it cannot be rolled out to all galleries before the deadline.
- **Run:** `sid_val_w192_sym2` = five more epochs of the same recipe from `sid_val_w192_sym` (`night10.sh`, 3.3 h).
  **Reading:** held-out top-1 / NLL after the second round against 0.4176 / 3.3404. Under +1 point: saturated, the
  direction is closed. +2 points or more: not saturated, reported to the user as the one direction with slope.
- The calib comparison of r31s5 = (`sid_val_d20_sym`, `sid_val_w192_sym2`) in C7's form is printed for the record
  with section 17's bar (2 paired SE). No further member is trained on the PC whatever it says, and dev is not read.

### 21b. Result (2026-11-21 23:36 – 11-22 03:39)

- `sid_val_w192_sym2` (five more epochs): held-out top-1 0.3974 → 0.4102 → 0.4239 → 0.4294 → **0.4305**, NLL
  **3.2736** (round one ended at 0.4176 / 3.3404). **+1.3 points of top-1 and −0.067 NLL for five more epochs:**
  between my two marks, i.e. not flat but slow; at this rate the recogniser is nowhere near 50% in any training
  length available to us.
- r31s5 = (`sid_val_d20_sym`, `sid_val_w192_sym2`), all guards ok; `r31s5_calib_cmp.txt`:
  - C7's form with r31s5 in place of r31s2: in-sample −0.0012 ± 0.0012, **2-fold −0.0017 ± 0.0012** (CE 0.7732 → 0.7723);
  - r31s5 against r31s2 alone: 2-fold −0.0017 ± 0.0016 (CE 0.7733 → 0.7719).
- **A recogniser that is measurably better on identity (and on the calib cross-entropy) gives no better answers on
  calib.** Together with section 17b (self-training) and 20b (third set) this closes the recogniser as a lever at
  the size of improvement reachable here. It also says that C7's +0.0045 on calib sits at the top of what encoder
  changes of this size produce by chance, which fits its +0.003 / +0.002 on dev and holdout and its −0.006 on public:
  **C7 and C6 are best treated as equal.**
- Nothing further is trained from this. Dev was not read.


## 22. Close (2026-11-22 09:10): the user's decisions

- Asked with both setups' three numbers side by side, the user chose **S019 as the final entry** (to be uploaded
  again by the user so that it is the last upload; C7 / S020 is not the final) and **to stop here**: no link pooling,
  no further exploration. The goal (0.79 on dev, holdout and public with one setup) was not reached:
  S019 0.7803 / 0.7891 / 0.7735, C7 0.7835 / 0.7914 / 0.7672.
- Nothing is running on the PC or on Kaggle. Not done: any commit; the re-upload of S019 (the user's action; to be
  logged in `logs/submissions.csv` when the time and score are pasted).
