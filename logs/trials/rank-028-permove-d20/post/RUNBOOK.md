# rank-028 post-run runbook (2026-11-22): add the 20 × 128 model as a third stack member

Scope: start after `kaggle/permove/chain_d20.sh` ends with "chain done", with the features in
`data/preds/permove/d20/feats/` and `data/preds/permove/d20/feats_opp/`. The runbook then:

1. builds the member files;
2. refits the L1 stack under a NEW tag;
3. scores the new stack against the frozen stack on dev and calib;
4. applies the pre-registered pass test (notes.md section 3);
5. writes candidate C7.

Nothing here overwrites a frozen product. Every output path contains the tag, and every step refuses to run when its
outputs already exist.

The whole chain was dry-run on 2026-11-16 with a fake member: copies of the 10 × 128 feature files, member
`permove_d20dry`, stack tag `d20dry`. Its logs are `post/dry_*.log` and its scores are in `post/dry_score.txt`. The
dry products were deleted afterwards; `post/dry_products_sha256.txt` and `post/dry_deleted.txt` record what they were.

Names on the day: member **`permove_d20`** (files `data/preds/permove/permove_d20_*.npz`), stack tag **`d20`**.

## Rules for the day

- Git Bash, from `Task2_Project/`: `cd /c/Users/ttsh1/code/ai-cup/aicup2026-go/Task2_Project`.
- CPU only: the scripts set `CUDA_VISIBLE_DEVICES=""`. Run ONE Python process at a time (team protocol A9): one
  command after the other, never two terminals.
- One line below = one command. Every one took under 9 min in the dry run (times in brackets).
  - Dry-run speed matched the original pipeline: `final` took 269 s against 4.5 min for rank-017's build_final_l1.
    Once, rank-020's s7 fit was 10× slower on a throttled CPU (920 s against 90 s here). So budget about 30 min,
    and expect more only on a hot, throttled day.
  - If a command runs past your tool's timeout, run it in the background. Nothing can be split further without
    changing the procedure.
- Dev labels are read only by `combine` (step 2f) and by `score.py` (step 3). Together they are the one
  pre-registered dev read.
  - `post_calib.sh` runs calib.py with `--score-dev 0`, so it reads no dev labels.
  - rank-015's postrun also scored the member alone on dev. That read is left out on purpose.
- If a step fails, fix the cause and re-run THAT step. The guards refuse a step whose outputs exist, so first move
  that step's tagged outputs aside, e.g. `mv X X.bad`. Never touch an untagged file.
  - `devcv` chunks write their partial file only at the end, so a crashed chunk leaves nothing behind.
  - `final` writes `final_l1_ord_tau_full_d20.npz` before `test_qlogp_d20.npz`. If it dies between the two, move the
    model file aside before re-running.
- Do NOT re-run `combine` after it succeeded: each run appends one row to rank-017's `dev_evals.tsv`.
- Two outputs carry no tag:
  - `dev_evals.tsv` (the one row above).
  - 7 hash-named question-feature caches in `data/stack/featcache/` (about 430 MB, content-addressed; existing
    entries are never changed).

## Step 0: preconditions (no Python except the sha script)

```bash
cat logs/trials/rank-028-permove-d20/s2/run_choice.json        # model check (no dev): final_rce vs 10x128's 1.9759
ls -la data/preds/permove/d20/feats data/preds/permove/d20/feats_opp   # 4 files each: feat_{dev,test,holdout,calib}.npz
ls data/preds/permove/d20/run/INCOMPLETE.json 2>/dev/null && echo "STOP: schedule incomplete"
bash logs/trials/rank-028-permove-d20/post/sha_protected.sh d20 > logs/trials/rank-028-permove-d20/post/sha256_before_d20.txt
```

Check before going on:
- chain_d20.sh did not exit 3.
- `run_choice.json` exists. Write its `final_rce` / `use` into notes.md (the pre-registered model check).

## Step 1: member files [dry 2.3 min]

```bash
bash logs/trials/rank-028-permove-d20/post/post_calib.sh permove_d20 data/preds/permove/d20
```

Log: `post/permove_d20_post_calib.log`.

Check:
- `ALL OK` twice (own, opp) and `post_calib.sh done`.
- Game counts:
  - own: dev 52,748 / holdout 44,062 / test 10,000 / calib 43,337
  - opp: dev 14,091 / holdout 13,471 / test 10,000 / calib 11,490
- `calib fit both ... ce=` is the in-sample calib question CE. The 10 × 128 gave 1.2867; a better member should be
  lower.

Dry run: the fake member reproduced the frozen `permove_*` / `permove_opp_*` files exactly. The calibrator was
identical and the max |logp diff| was 0 (`dry_compare_member.log`).

## Step 2: stack refit (one command each, in this order)

```bash
R=logs/trials/rank-028-permove-d20/post/refit.sh
bash $R d20 permove_d20 feat_a      # 2a [6.2 min] question features dev, n5, n10 (cache only)
bash $R d20 permove_d20 feat_b      # 2b [5.0 min] n15, n20
bash $R d20 permove_d20 feat_c      # 2c [2.6 min] calib, test
bash $R d20 permove_d20 cv_a        # 2d [4.3 min] devcv outer folds 0,1,2 (stored, nothing scored)
bash $R d20 permove_d20 cv_b        # 2e [2.6 min] folds 3,4
bash $R d20 permove_d20 combine     # 2f [0.6 min] THE DEV READ: out-of-fold dev score, one dev_evals.tsv row
bash $R d20 permove_d20 final       # 2g [4.5 min] fit (c) on dev+calib, freeze, test_qlogp_d20.npz
bash $R d20 permove_d20 dev2calib   # 2h [1.8 min in the dry run at the 500 cap; now up to 2000 iterations: allow
                                    #     up to ~1 h on a throttled CPU, so run it in your own terminal or in the
                                    #     background, not under a 9-min tool timeout]
```

Logs: `post/d20_<step>.log`.

Check after every step:
- The last line reads `--- <step>: exit 0`.
- The member lines (`A3 members …` in 2a–2f, `members …` in 2g and 2h) list 3 members for permove and permove_opp,
  with `permove_d20` / `permove_d20_opp` last, and 2 for cnn (`cnn_v2`, `cnn_v2b`).

Per step:
- **2a-2c:** `finite True` and 99 features on every set:
  - (76000, 99) for dev and each n set
  - (80000, 99) for calib
  - (800, 99) for test
- **2d / 2e:** `stored folds [0, 1, 2]` / `[3, 4]` in `partial_ord_tau__..__d20.npz`.
- **2f:** the devcv block. Frozen reference: balanced 0.6762 / expscore 0.6747. The dry run gave 0.6750 / 0.6737.
  `dev_evals.tsv` gains exactly one row, stage `R28`, note ending `[out-tag d20]`.
- **2g:**
  - `manifest check OK: frozen records unchanged, added [...]`
  - λ and α, against the frozen 1e-4 / 0.0352 (dry run: 1e-4 / 0.0352)
  - three `OUT ... sha256` lines
  - The balanced stack-alone csv `candidates/candidate_l1_ord_tau_full_d20.csv` is NOT a submission.
- **2h:**
  - the calib score; the frozen s7 gave 0.6809 balanced, the dry run 0.6819.
  - the `fit {...}` line must read `ok: True`. dev2calib.py runs to convergence up to 2000 iterations (pre-registered,
    notes 4c; the frozen s7 converged at 479, the dry run before this change stopped at the 500 cap). `ok: False` now
    means no convergence even at 2000: record it in notes.md and treat the calib half of the pass test as unreliable.

## Step 3: score and pass test [dry 0.3 min]

```bash
P=logs/trials/rank-028-permove-d20/post
CUDA_VISIBLE_DEVICES="" /c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe -X utf8 $P/score.py d20 > $P/d20_score.txt 2>&1; cat $P/d20_score.txt
```

Check:
- The last line says `frozen reference ... -> MATCH`: dev 0.6774 / 0.7754, calib 0.6749 / 0.7733. If it says
  MISMATCH, stop; a frozen file changed.
- Read the `PASS TEST` line: stack × A paired gain on dev ≥ 1 paired SE AND calib paired gain > 0.
- Record both dev reads (2f and this one) in notes.md "dev reads".
- **FAIL → S018 stays; stop here** (notes.md section 3). Step 4 runs only after a PASS.

## Step 4: candidate C7 [dry 0.3 min]

```bash
bash logs/trials/rank-028-permove-d20/post/candidate.sh d20
```

It writes `candidates/candidate_<yyyymmdd>_d20.csv`. Log: `post/d20_candidate.log`.

Check:
- `SELF-CHECK PASSED`: the frozen stack through the same adapter + writer equals S018 byte for byte (sha256
  8cd6393b…0df0).
- `aligned ... (identity permutation: True)`.
- The answers per level.
- `vs 2026-11-15_0747_rank_loo-e2dp.csv: differs on N public / M private`. The dry run: 8 / 3, all by one level.

Nothing is uploaded. Holdout (read once after C7 exists) and the upload decision are not part of this pipeline:
leader only, final-upload rule.

## Step 5: after

```bash
bash logs/trials/rank-028-permove-d20/post/sha_protected.sh d20 > logs/trials/rank-028-permove-d20/post/sha256_after_d20.txt
cmp logs/trials/rank-028-permove-d20/post/sha256_before_d20.txt logs/trials/rank-028-permove-d20/post/sha256_after_d20.txt && echo PROTECTED OK
```

- The argument `d20` leaves out every path containing `d20`, i.e. the run's own new files (`permove_d20_*`,
  `final_l1_ord_tau_full_d20.npz`, `test_qlogp_d20.npz`, `partial_..__d20.npz`). No frozen path contains `d20`;
  checked on 2026-11-16, the list is the same 73 files with or without it.
- `PROTECTED OK` is required.
- `dev_evals.tsv` must have exactly one new row: `tail -2 logs/trials/rank-017-stacker/dev_evals.tsv`.
- Then log the trial and any upload in `logs/` (submission copy + `submissions.csv` row).

Total dry-run wall time, steps 1-4: about 31 min of Python.
