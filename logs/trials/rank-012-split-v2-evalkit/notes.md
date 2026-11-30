# rank-012: split v2, test-like draws, scoring library

- **Date:** 2026-11-09. **Owner:** evalkit agent. CPU only. Python: ai-cup-go venv (scipy 1.17.1, pandas; no sklearn).
- **Why:** protocol rank-011 sections 2, 4, 5. All members score through the same split, draws and decoders.

## Commands
```
python -X utf8 src/split_v2.py            # ~9 s, writes data/players_v2.csv and data/pools_v2.csv
python -X utf8 src/evalkit.py selftest    # ~25 s
python -X utf8 src/evalkit.py score data/preds/<model>/<x>_dev.npz --split dev [--curve] [--pool core|full] [--agg meanlogp|sumlogp|meanprob]
```

## Split v2 (data/players_v2.csv)
- SHA-256 `d700699b7605ed8e0a910223f3b4008ced0108c5d4a7986c5d5c36e11a2eb867` (two runs byte-identical).
- pools_v2.csv SHA-256 `44daae928dc9467a27c98f2df17aa3ceeaef7cb398330f1117f460a3a0a05524`.
- dev = rank-010 val (asserted to be the first k per level by rank-007 order); holdout = order k..k+49 per level.
- Players per level (D C B A 1D 2D 3D 4D 5D 6D): dev 45 51 54 97 40 40 42 50 48 48 (515); holdout 50 each (500); train_v2 795 716 944 1435 343 520 526 540 560 613 (6992).
- Games: train_v2 804,199 / dev 105,641 / holdout 90,160. Per-level train_v2 game share 0.76 (1D) to 0.83.
- Asserts passed: 8007 players each in exactly one split and one level; 0 identical move sequences (blake2b over data/train_moves.npy slices) train_v2 vs dev/holdout, and dev vs holdout.

## Pools (data/pools_v2.csv)
- 1015 rows. colour = rank-007 question colour; `qgames` = rank-007 question gids; `core` = qgames + seeded (default_rng(12)) extra same-colour gids up to 30 (mean 28.4); `full` = all same-colour gids (mean 100).
- Games listed in rank-010 train_drop.csv are excluded from the extras and `full` (repeats / nonstandard) unless they are question games.

## evalkit design decisions
- Aggregation: mean of per-game logp, then log-softmax (sumlogp / meanprob optional). Missing gids raise KeyError.
- Decoding: questions are shuffled (fixed seed) before each decoder call, because draws are sorted by level and tied logits in the balanced assignment would otherwise leak the order. Found by the uniform-logp self-test (0.396 before the fix, 0.166 after).
- SE: player-level bootstrap, resampling players within each level (B=300); ratio estimator over draws.
- Draws cached in data/draws_<split>_<pool>_200_0[_n<k>].npz for split dev/holdout, pool core/full, k 5/10/15/20. Draw 0 of dev is canonical = rank-008's 400 questions (players, game counts and gids verified in the self-test). Holdout draw 0 is random; fixed_n draws keep the same players, and do not use the canonical games.
- draws_for_players(...) builds the same draw format for any player set (permove's calibration players).
- Holdout scoring refuses unless final=True / --final.

## Self-test
`python -X utf8 src/evalkit.py selftest` -> last lines:

    ok   holdout scoring refuses without final=True
    ok   player_folds: 515 players, 5 folds, no repeats
    ok   draws are deterministic (regenerated == cached)
    SELFTEST PASSED (25 checks)

Earlier lines of the same run include: oracle one-hot logp -> 1.000 (all decoders); random logp balanced 0.165; uniform
0.166; always-A argmax 0.1736 (= 0.1*(1+2/e)); decode_balanced gives exactly 40 per level; draw 0 == rank-008 players,
game counts (4,980 games) and gids; assert_no_leak fires on a planted dev player id, a planted dev gid and a holdout player.
CLI: `evalkit.py score x.npz --split holdout` without --final prints REFUSED, exit 1.
Not done: a `score` CLI run on a real model npz (none exists yet).
      ok   assert_no_leak fires on planted dev gid
      ok   assert_no_leak fires on a holdout player even with allow_dev
      ok   holdout scoring refuses without final=True
      ok   player_folds: 515 players, 5 folds, no repeats
      ok   draws are deterministic (regenerated == cached)
    SELFTEST PASSED (25 checks)

## Amendment A1 update (2026-11-09, requested by the leader)
- HD source: data/train_hd.csv (SHA-256 4e58dcd3eb6312f9f4d8b1def4f89fcc309d368ab514e992f620a9ff191807d2).
- `python -X utf8 src/split_v2.py` now writes data/pools_v2_preA1.csv (the old file, SHA-256 44daae92...a05524, unchanged) and then data/pools_v2.csv = the same lists minus HD>=2 gids (strict subsets, no re-sampling; asserted). players_v2.csv is unchanged (same SHA-256).
- **New pools_v2.csv SHA-256 `ad83752b9318bb95c76b4026f756b3da6ef014244e48341c26ca2bb7d8dd594d`.** core mean 27.2 games (was 28.4), full mean 95.4 (was 100).
- rank-007 question games with HD>=2: 582 games in 171 of 1,015 dev+holdout questions (dev 271 games / 75 questions; holdout 311 / 96).
- **Side effect, decision needed from the leader:** after the filter, 8 players have no question games left, 7 have an empty core and 6 an empty full pool (14 players have n_core < 5). Dev 1D now has only 38 players with n_core >= 5 (it had exactly 40), holdout 6D 46. So "40 per level" is impossible on dev.
- What I did: draws use only players with n_core >= 5 (the same players for pool core and full) and per_level defaults to the scarcest level's count: **dev 38 per level (380 questions), holdout 46 per level (460)**. The balanced decoder uses n/10 per level of the actual draw. Protocol section 4 says 40 per level, so this is a deviation to ratify or reverse.
- Dev draw 0 = the first 38 eligible rank-008 players per level (rank-008 minus the ineligible ones) with their rank-007 games minus HD>=2: 4,554 games over 380 questions; 14 questions have fewer than 5 games (min 1). The other draws always have n in 5..20.
- Every draw is asserted free of HD>=2 gids at build, load and evaluation (`assert_no_hd2`). Self-test checks that it fires.
- Cache key: each draws_*.npz stores the SHA-256 of pools_v2.csv; make_draws regenerates (and prints a notice) if it differs or is missing. The pre-A1 draw files were moved to data/draws_preA1/ (do not use).
- Also fixed in the self-test: "ok(False)" inside "except AssertionError" could pass vacuously; now uses a flag.
- Self-test after A1: `python -X utf8 src/evalkit.py selftest` -> `SELFTEST PASSED (28 checks)` (includes: draw 0 == rank-008 minus HD>=2, balanced gives 38 per level on 380 questions).
- Cached draws regenerated (20 files). SHA-256 prefixes: b05c8a3f7e05 dev_core, 7f50b323b7bf holdout_core (npz bytes may vary; the content is deterministic and tied to pools SHA ad83752b...).
