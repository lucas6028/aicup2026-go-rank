# rank-016: training v1.1 (HD tags): verify, train_hd.csv, HD analysis

- **Date:** 2026-11-09. **Owner:** datav11. No model trained, nothing uploaded, CPU only.
- **Files:** `src/hd_v11.py` (verify + train_hd.csv), `hd_analysis.py` -> `hd_analysis.txt` (all tables below),
  `verify.txt` (raw verify output). v1.1 data: `ai-cup-go/data/aicup2026-go-dataset-v1.1/training/` (archive in `_dl/`).
- **Archive:** `aicup2026_go_training_v1.1.tar.xz`, SHA-256 `e0880a3e8723f776e931ecce7fbc09eace9a0dd42b18a1d8ebac4a1628d2395e` (matches the announced hash).
- **Output:** `data/train_hd.csv` (gid,hd; 1,000,000 rows in `train_games.csv` gid order), SHA-256
  `4e58dcd3eb6312f9f4d8b1def4f89fcc309d368ab514e992f620a9ff191807d2`.

## 1. Verdict: v1.1 = v1.0 + HD tag only. 0 mismatches over 1,000,000 rows
Per row, v1.1 vs the raw v1.0 CSV (row-aligned) and `train_games.csv`: player_id, game_id, rank, colour, level/row alignment,
SGF string after removing the one `HD[n]` equal to v1.0 (so moves and every other property identical), move count
(`;`-count = n_moves), strict format `(;SZ[19]HD[n];B..;W..)`, no AB/AW, black first. Mismatch counter `{}`, sum 0.
The packed arrays (`train_moves.npy`, `train_cap.npy`, `train_games.csv`) stay valid. Not re-checked: the h64 move hash
(dropped for speed; the exact-string equality with v1.0 plus rank-010's audit of v1.0 covers it).

## 2. HD distribution (training; test for comparison)
| | HD0 | HD1 | HD2 | HD3 | HD4+ |
|---|---|---|---|---|---|
| D | 64.7% | 32.4% | 1.5% | 0.5% | 1.3% |
| B | 77.3% | 21.4% | 0.7% | 0.3% | 0.4% |
| 1D | 82.9% | 14.3% | 0.6% | 0.6% | 1.9% |
| 3D | 86.7% | 8.8% | 1.2% | 1.0% | 2.3% |
| 6D | 75.4% | 16.3% | 4.5% | 1.6% | 2.3% |
| all train | 79.3% | 17.1% | 1.5% | 1.0% | 1.1% |
| test | 77.2% | 22.8% | **0** | 0 | 0 |

- HD runs 0..9. The HD>=1 share is U-shaped in level: 35% at D, 9% at 3D-4D, 24% at 6D.
- **Test has no HD>=2** (7,720 HD0, 2,280 HD1). Its HD>=1 share (22.8%) is above train's 20.7%.

## 3. How handicap games look in the SGF
HD>=2 games have **no setup stones** (no AB/AW anywhere) and black still moves first with strict alternation: the
handicap stones are simply missing from the record. Replaying the moves gives a normal even-game position with the wrong
stones. HD[1] is the same shape (black first, nothing extra).
Implication: for HD>=2 games the position from moves is wrong, and any engine/CNN reading these games sees an
even opening. Only 4.2% of training games are HD>=2 and none of test, so the simplest safe handling is to drop them or
down-weight them for per-move/engine features, not to model them.

## 4. Is the target's colour informative given HD?
- **HD1:** target is black in 48.8% of HD1 games. If HD1 were a real handicap (weaker player black) we would see a lopsided split. It is balanced, and
  per level it is 38-60% black. So colour is almost uninformative given HD[1]; HD[1] looks like a "no komi / first player" tag rather than a real handicap.
- **HD>=2:** target is black 59-69% (HD2-5). Mild, as expected for true handicap, but small and only 4% of games.
- Mean level of the target in HD>=1 games: black 3.84, white 4.12 (HD0: 4.68 / 4.60). Weak colour effect.

## 5. Per-player and per-question HD share vs level
- Per-player HD>=1 share, mean by level: D .385, C .306, B .257, A .222, 1D .218, 2D .215, 3D .199, 4D .175, 5D .219, 6D .293.
  Spearman with level -0.235 over 8,007 players. Non-monotone: both ends are high (weak and 6D).
- **Level signal for a stacker (player-disjoint: fit on `train` players, evaluate on `val`, 3,054 val questions, numpy softmax LR, not tuned):**
  majority class 0.2568; HD1 share alone 0.2564 argmax / 0.2612 expscore decode; + colour and share*black 0.2567 / 0.2629.
  So it carries almost no signal as a classifier. Mean true level by question HD1-share bucket: 0 -> 4.96; (0,.25] -> 4.03; (.25,.5] -> 3.44; (.5,.75] -> 3.45; (.75,1] -> 4.95.
  A monotone feature misses this U shape; at best it could help as one input of a tree/stacker (distinguishes mid-low levels from 0-share questions). Not a lever.
- Rank-010 saw the same direction with S002 CNN answers. Now with real labels: HD1-heavy questions are weaker players, except for the 6D tail.

## 6. Length
HD>=1 vs HD0: mean 221.7 vs 222.0 moves; per level within about 1-2 moves (6D: 208.1 vs 215.3). Test: 222.7 vs 222.1. No length cue.

## 7. Implications
- **Komi (humanSL/KataGo):** the dataset does not state komi. HD[1] games are balanced between colours, so I read them as black-first, no handicap stones; use komi 0 (humansl's current choice) but treat that as an assumption. HD0 -> 7.5 (or 6.5, as already decided). Because HD[1] share depends on level, a wrong komi would bias features in a level-correlated way: consider adding hd as a feature.
- **HD>=2 in dev/holdout:** recommend excluding those games from humanSL feature extraction (stones missing, position wrong, none in test). If a core list needs them, run them with komi 0 and flag them. They are ~4% of games.
- **Model inputs (CNN/permove):** give HD1 as an indicator; do not give hd>=2 a plane (never active in test; training samples with it look like even games). Either drop HD>=2 games from training or treat them as HD0-like.
- **Stacker:** HD1 share per question may be a small extra feature (U-shaped, tiny gain); fit it only on out-of-fold data. Do not use the colour x HD interaction.
- **Balanced decoder:** unaffected.

## Not done
No re-check of h64; no tuning of the classifier; no test of whether HD1 questions need separate calibration; komi is inferred, not read from any source.
