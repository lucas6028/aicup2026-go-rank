# rank-032: three new inputs for the strength stack (opponent-side CNN, opponent-side humanSL, 20 × 128 per-move)

- **Date:** 2026-11-19 (plan and pre-registration written 21:30, before any new input exists)
- **Track:** rank (競賽二)
- **Ask (user goal, 2026-11-19):** dev / holdout validation and public all ≥ 0.79 with the same setup; no overfitting,
  no hyperparameter over-tuning, no data leakage. User's Kaggle decision of 2026-11-19 ~20:10: from the 2026-11-21 08:00
  quota reset, the per-move chain of rank-028 (22.6 h) and the opponent-side humanSL kernel of rank-014 (about 1.6 h).
- **Python:** `ai-cup-go\.venv\Scripts\python.exe -X utf8`, run from `Task2_Project/`.
- **Status:** tooling written and checked as far as it can be without the inputs. Nothing fitted, nothing read.

## 1. Why the stack

- rank-031 (2026-11-19): both recognition encoders were made clearly better (held-out identity NLL −0.16 each) and
  the score on calib moved by +0.003 ± 0.003. Naming the same opponents more surely does not change answers.
- What can change an answer is evidence that is independent of the recognised opponents: the reading of playing
  strength. The frozen stack has it from the player's own moves (cnn, humanSL, engine, per-move) and from the
  opponents' moves through two sources only (per-move, engine). When opponent-move sources were added in rank-017 /
  rank-019 they were the largest single step (+0.024 on dev, +0.028 on public): an average over many different
  opponents carries less personal bias than the player's own average (rank-021).
- Size, honestly: the stack adds about 0.03 to direction A alone (calib 0.744 → 0.775). A stack that is 0.02 better
  alone moved the total by about +0.003 in every estimate I can make. **Expected for all three inputs together:
  +0.002 to +0.006 on the final score.** This does not by itself reach 0.79 on dev (0.7803 now).

## 2. The inputs

| input | what | where it comes from | cost |
|---|---|---|---|
| `cnn_opp` | the two rank-013 CNNs (`cnn_v2`, `cnn_v2b`; unchanged weights) rendered with the colours swapped, so each reads the OPPONENT's level in the question games; 8 symmetries | `src/cnn_v2/infer_opp.py` (new), games = the gid lists of the existing `permove_pc_opp_{dev,holdout,calib,test}.npz`; new stacker source `cnn_opp` (a `logp` source without own aggregation, like `permove_opp`) | PC GPU, about 15 min |
| `humansl_opp` | rank-014's humanSL recipe on the opponent's moves (6 profiles, 20 moves) | `kaggle/humansl_opp/` (prepared 2026-11-09, never pushed); stacker source `humansl_opp` exists since rank-017 | Kaggle, about 1.6 h on 2 T4s |
| `permove_d20` | rank-028's 20 × 128 per-move model, third member of `permove` and `permove_opp` | `kaggle/permove/chain_d20.sh` | Kaggle, 22.6 h |

- Leak view: every model here was trained on train_v2 without the calib, dev and holdout players; the opponent of a
  question game may be a train_v2 player the network has seen, on dev as on test (rank-011 section 5 already says so
  for `permove_opp`). No label of dev / holdout / test enters an input file.

## 3. Variants (`spec.py`) and tooling

- `v2a` = frozen sources + `cnn_opp`; `v2b` = + `humansl_opp`; `v2c` = + `permove_d20` members. (`v2d` = `humansl_opp`
  only and `v2e` = `permove_d20` only exist in `spec.py` for diagnosis; they are not read on dev unless section 4 says so.)
- `refit2.sh <variant> all` = rank-028's `refit.sh` with the source list from `spec.py`: question features, 5-fold
  devcv (ord_tau, same folds, same inner lambda selection), final fit on dev + calib, dev-only fit applied to calib,
  the final model applied to the holdout draws (label-free file).
- `r32.py <variant> <A form> dev|calib|holdout|test` = setup C6 with that stack: two weights from the other labelled
  set, the label-free level-mix rule, expected-score decoding. `r32.py frozen e2dp calib` reproduces rank-030 (0.7754).
- Not testable before the inputs exist: `refit2.sh` end to end. Its steps are rank-028's, which were dry-run there.

## 4. Pre-registration (fixed now)

- **Direction A form used in every read below:** e2dp (S019's) unless rank-031's dev read 9 passes, in which case
  e2dp+r31s2. Decided by that one read, before any read here.
- **Dev reads of this trial, three at most, one per variant, each the first and only read of that variant:**
  `refit2.sh <v> combine` (the stack alone, out-of-fold) together with `r32.py <v> <A form> dev`.
  v2a when `cnn_opp` exists (PC, 2026-11-20), v2b when `humansl_opp` is merged (2026-11-21), v2c when the chain is
  done (2026-11-22).
- **Pass test of a variant (rank-028 section 3, in C6's form):** `(variant × A) − (frozen × A)` paired on dev at
  least one paired standard error, AND the same difference on calib above zero (`r32.py <v> <A form> calib`;
  calib is outside every stack fit of that line: the stack is fitted on dev only there).
- **What is used:** the largest variant that passed. If v2b fails where v2a passed, v2a stays; if v2a fails and v2b
  passes as a whole, v2b. No variant outside `spec.py`, no feature dropped or re-weighted after a read.
- **Candidate:** `r32.py <variant> <A form> test` for the variant in use. **Holdout:** one read
  (`HOLDOUT_FINAL=1 r32.py <variant> <A form> holdout`) for the setup that is proposed as the final upload, after its
  candidate file exists; nothing is chosen from it.
- If no variant passes, S019 (or rank-031's C7, if dev read 9 passed) stays.

## 5. Results

### 5a. `cnn_opp` and variant v2a (2026-11-19 22:52 – 23:30, between two encoder jobs of rank-031; `insert_v2a.sh`)

- `src/cnn_v2/infer_opp.py`: `cnn_v2_opp_*`, `cnn_v2b_opp_*` for dev (14,091 opponent sides), holdout (13,471), calib
  (11,490), test (10,000); about 2.7 min per 13,000 sides on the GTX 1660 Ti (logs `cnn_v2_opp_infer.txt`,
  `cnn_v2b_opp_infer.txt`). The models' training games do not overlap (asserted).
- `refit2.sh v2a all` ran end to end in 12 min (logs `v2a_*.log`): 110 features (99 + 11), devcv, final (lambda 1e-4,
  alpha 0.0354), dev-only fit applied to calib, holdout file. The tooling works.
- **Stack alone (the first half of v2a's one dev read):**

| | dev, out-of-fold, 200 draws: balanced / expected score | calib, stack fitted on dev only, 200 draws: balanced |
|---|---|---|
| frozen stack | 0.6762 / 0.6747 | 0.6809 |
| v2a = + `cnn_opp` | 0.6738 / 0.6729 (lambda 0.01 in four of five folds) | 0.6824 |

  **The opponent-side CNN adds nothing** (dev −0.002, calib +0.002, both inside the noise). The stack already reads
  the opponents through the per-move models and the engine; the CNN's view of the same games is not new evidence.
- The second half of the read (`r32.py v2a <A form> dev` and `calib`, the pass test) waits for rank-031's dev read 9,
  which fixes the A form (section 4). With the stack alone unchanged it cannot pass by more than chance.
- Consequence for expectations: `humansl_opp` is the same kind of input (one more reading of the opponents' strength).
  I now expect it to add little as well; it is cheap (1.6 h, approved) and is run as planned. The per-move chain is a
  better own-move AND opponent-move model, which is a different thing from one more view.


### 5b. v2a, second half of its one dev read (2026-11-20 08:00; `r32_v2a_e2dp+r31s2_dev.txt`, `..._calib.txt`)

- rank-031's dev read 9 passed (+0.0032 ± 0.0019), so the A form of every read here is e2dp+r31s2 (section 4).

| C6 rules, A = mean(e2dp, r31s2) | dev (weights from calib) | calib (weights from dev) |
|---|---|---|
| frozen stack | 0.7835 (stack alone 0.6774) | 0.7792 (stack alone 0.6749) |
| v2a = + `cnn_opp` | 0.7800 (stack alone 0.6711) | 0.7812 (stack alone 0.6802) |
| paired v2a − frozen | **−0.0036 ± 0.0024** | +0.0021 ± 0.0014 |

- **Pass test: FAIL** (dev below zero). `cnn_opp` is not used. The frozen stack stays for now.
- `r32.py` reproduces rank-031's dev read 9 line for the frozen stack (0.7835).


## 4b. Amendment to section 4 (2026-11-20 08:20; `humansl_opp` and `permove_d20` do not exist yet, nothing of them has been seen)

- Section 4 planned the nested variants v2a ⊂ v2b ⊂ v2c. v2a failed, and on dev `cnn_opp` costs 0.0036. Carrying a
  failed input into the next variants would judge the two remaining inputs with a handicap that has nothing to do
  with them.
- **`cnn_opp` is out of every later variant.** The remaining reads, one each, same pass test (dev paired gain over the
  frozen stack at least one paired standard error and calib paired gain above zero, A form e2dp+r31s2):
  1. 2026-11-21: **v2d** = frozen sources + `humansl_opp`.
  2. 2026-11-22: **v2f** = + `humansl_opp` + `permove_d20` if v2d passed; **v2e** = + `permove_d20` only if v2d failed.
- What is used: the last variant that passed; if none, the frozen stack. v2b and v2c are not fitted.


## 4c. Second amendment (2026-11-20 23:25; `humansl_opp` and `permove_d20` still do not exist)

- C7 (A = mean(e2dp, r31s2)) was uploaded as S020 and lost 0.0063 on public against S019 (rank-031 section 15), with a
  level shift on test that dev does not have. **Candidates of this trial are therefore built with A = e2dp (S019's
  direction A).** The pass test of a stack variant is read with A = e2dp as well (`r32.py <v> e2dp dev|calib`); the
  e2dp+r31s2 line is printed next to it for the record and decides nothing.
- v2a re-read in that form is not needed: its stack-alone numbers and its failure do not depend on the A form.


## 4d. Explore: own-side style embedding as a level source (2026-11-21 00:50, calib only) — nothing

- `explore/p1_probe.py`: logistic probe on the two symmetry-trained validation-gallery encoders' own-side embeddings
  (512-d), fitted on the encoders' 28,045 held-out games of gallery players, read on the calib pool like a `logp`
  source (2-fold by player for the scale).
- Alone 0.528 ± 0.015 (per-game top-1 0.252; the rank CNNs: 0.595, top-1 0.271). CNN + probe −0.0012 ± 0.0020.
  **Frozen stack + probe +0.0005 ± 0.0022.** The style embedding holds no level information the stack lacks, so an
  identity-pretrained rank model is not worth a GPU day either. Not pursued.


## 5c. Kaggle runs started (2026-11-21)

- 08:05 `at_0805.sh` fired. Per-move chain: dataset `aicup2026-go-permove-src` ready 08:08, `aicup2026-go-permove-d20-s1`
  version 1 pushed 08:08, RUNNING at 08:10 (rank-028's `chain_d20.sh`; log `kaggle_chain.log`).
- 08:16 `aicup2026-go-humansl-opp` version 3 pushed, RUNNING at 08:18 (log `kaggle_hsl.log`).

- 10:00 `humansl_opp` back (1.7 h): `data/humansl/humansl_opp_{dev,holdout,calib,test}.npz`, same games as the own-side
  files, all finite, same 14 features (mean top-1 per profile 0.50–0.57, as on the own side).

## 5d. v2d = frozen list + `humansl_opp`: the one pre-registered read (2026-11-21 10:03–10:15) — FAIL

- `refit2.sh v2d all` (6 min; log `refit2_v2d.log`), then `r32.py v2d e2dp dev` and `calib` (`read_v2d_e2dp_*.txt`).
  A = e2dp as amended in 4c. The e2dp+r31s2 lines were not run (they decide nothing; one look fewer at dev).

| | frozen stack | v2d | paired |
|---|---|---|---|
| stack alone, dev-CV (balanced / expected-score) | 0.6762 / 0.6747 | **0.6888 / 0.6886** | about +0.013 |
| stack × A (C6 rules), dev, weights from calib | 0.7803 ± 0.0094 (CE 0.8125) | 0.7799 ± 0.0097 (CE 0.8028) | **−0.0004 ± 0.0036** |
| stack × A, calib, weights from dev | 0.7754 ± 0.0102 (CE 0.7843) | 0.7768 ± 0.0099 (CE 0.7731) | +0.0014 ± 0.0028 |
| dev by size n = 5 / 10 / 15 / 20 | 0.714 / 0.776 / 0.816 / 0.820 | 0.720 / 0.781 / 0.811 / 0.817 | |

- **Pass test (dev ≥ 1 paired SE and calib > 0): FAIL.** The opponent-side humanSL reading is real information for
  the stack (+0.013 alone, the largest single addition since the opponent-side per-move model, and the cross-entropy
  with A falls by 0.010 on both sets), but next to direction A it changes as many answers for the worse as for the
  better (3.6% each way on dev). Direction A already reads the opponent; a second, weaker reading of the same person
  adds likelihood and no answers.
- **No candidate from v2d.** Per 4b the 11-22 read is **v2e** (the 20 × 128 per-move member alone). After v2a, v2d
  and the probe of 4d I expect the same picture from it.

## 5e. v2e is queued behind the chain (2026-11-21 12:45)

- `after_chain.sh` (detached) waits for `chain done` in `kaggle_chain.log` (and stops if the chain warns or fails),
  then runs rank-028's `post_calib.sh permove_d20 data/preds/permove/d20` (no dev label), `refit2.sh v2e all` and the
  one pre-registered read `r32.py v2e e2dp dev` / `calib` → `read_v2e_e2dp_{dev,calib}.txt`. Same pass test as v2a and
  v2d (dev ≥ 1 paired SE and calib > 0). Nothing is chosen by the script; a candidate is written by hand only if it passes.

- Chain: session 1 COMPLETE at 18:46 (10.6 h); session 2 (`aicup2026-go-permove-d20-s2`, version 1) pushed 18:47 and
  still **QUEUED at 21:53** (Kaggle's own queue; nothing was pushed twice). `chain_d20.sh` waits 13 h from the push;
  if the session starts late it will give up before the end and `chain_d20.sh wait2` plus `after_chain.sh` have to be
  started again by hand.
- Session 2 left the queue: **RUNNING at 22:39** (3.8 h queued). Expected end about 09:00 on 11-22, after
  `chain_d20.sh` stops waiting (07:50). `rescue.sh` (detached, 22:45) then runs `chain_d20.sh wait2` (status polling
  and download, no push) and the same follow-up as `after_chain.sh`; if the chain ends by itself it does nothing.

## 5f. v2e = frozen list + the 20 × 128 per-move member: the one pre-registered read (2026-11-22 08:45–08:52) — FAIL

- Chain: session 2 ran 22:39–08:40 (about 10 h); `chain_d20.sh` gave up waiting at 07:50 as expected, `rescue.sh`
  waited again (`kaggle_chain_wait2.log`: `chain done` 08:44, no warning: the schedule completed, final calibration
  rank CE 1.9737; the 10 × 128 member ended at 1.9759). `post_calib.sh`: `ALL OK` twice. `refit2.sh v2e all`,
  then `r32.py v2e e2dp dev` / `calib` (`read_v2e_e2dp_*.txt`). Kaggle quota used this week: about 22.4 h of 30.

| | frozen stack | v2e | paired |
|---|---|---|---|
| stack alone, dev-CV (balanced) | 0.6762 | 0.6773 | about +0.001 |
| stack × A (C6 rules), dev, weights from calib | 0.7803 ± 0.0094 (CE 0.8125) | 0.7809 ± 0.0095 (CE 0.8110) | **+0.0006 ± 0.0019** |
| stack × A, calib, weights from dev | 0.7754 ± 0.0102 (CE 0.7843) | 0.7785 ± 0.0100 (CE 0.7802) | +0.0032 ± 0.0018 |

- **Pass test (dev ≥ 1 paired SE and calib > 0): FAIL.** Twice the depth and the same number of samples left the
  per-move model where it was (rank CE 1.976 → 1.974), so the stack hardly moves; rank-028's slope had flattened.
- v2f (humanSL-opp and the per-move member together) was registered for the case that v2d passed; it did not, so
  v2f is not read. **This trial ends without a candidate: the frozen L1 stack stays.**

## 6. Summary of rank-032

| variant | new input | stack alone (dev-CV) | with direction A: dev | calib | verdict |
|---|---|---|---|---|---|
| v2a | opponent-side CNN | – | −0.0036 ± 0.0024 | +0.0021 ± 0.0014 | fail |
| v2d | opponent-side humanSL | 0.6762 → 0.6888 | −0.0004 ± 0.0036 | +0.0014 ± 0.0028 | fail |
| v2e | 20 × 128 per-move member | 0.6762 → 0.6773 | +0.0006 ± 0.0019 | +0.0032 ± 0.0018 | fail |
| probe (4d) | own-side style embedding | – | not read | +0.0005 ± 0.0022 (stack alone) | dropped |

Reading strength from the moves is saturated for this task: sources that add up to +0.013 to the stack alone add
nothing once the opponents' identities are in.
