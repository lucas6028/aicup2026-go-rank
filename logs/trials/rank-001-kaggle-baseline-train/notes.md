# rank-001: baseline training on Kaggle

- **Date:** 2026-10-09
- **Track:** rank (競賽二)
- **Where:** Kaggle kernel `haoping6028/aicup2026-go-rank-train`, one T4, 10.1 h. The features came from `haoping6028/aicup2026-go-rank-extract` (CPU, 166 min, 900 train + 100 val shards).
- **What:** the tutorial's settings unchanged: `GoRankResNet` (20 blocks × 256 ch), batch 256, fp32, AdamW lr 1e-3, 5 epochs. Val = first 100k games of `df.sample(frac=1, random_state=42)`, split by game, so its players also appear in training.
- **Result:** `history.csv`. Per-game val accuracy by epoch was 12.5, 21.4, 23.5, **24.4**, 21.6%. Train accuracy reached 26.2%.
- **Output:** `AICup-2026-Tutorial/rank-trained-models/best_model.pth` (epoch 4, 101 MB, not in git). The other epochs' checkpoints stayed on Kaggle.
- **Used by:** rank-002, rank-003.
