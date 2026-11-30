# rank-003: rules for combining a question's games

- **Date:** 2026-11-04
- **Track:** rank (競賽二)
- **Model:** rank-001 `best_model.pth`, unchanged. Only the per-question decision changes.
- **Question:** the tutorial averages per-game probabilities, and rank-002's answers piled up at D and 6D. Can a different combining rule raise the score?
- **Local validation:** 2,000 questions, 200 per level, built from the val split that rank-001 held out. Games are grouped by player, 5–20 per question (9.9 on average; the test set averages 12.5). Those players also have games in training, so use these scores to compare rules, not as leaderboard estimates.
- **Commands:**
  ```
  .venv\Scripts\python.exe -X utf8 tools\rank_logits.py test val --out logs\trials\rank-003-aggregation-rules
  .venv\Scripts\python.exe -X utf8 tools\rank_aggregate.py logs\trials\rank-003-aggregation-rules --compare logs\submissions\2026-11-04_2338_rank_meanprob-argmax.csv --rule logprob-argmax --write <csv>
  ```
  The first command takes about 4 min (test 75–88 s, val 167 s). The second takes seconds.

| Rule | Local score | vs tutorial (± 1 SE) |
|---|---|---|
| `meanprob-argmax` (tutorial) | 0.427 | — |
| `meanprob-expscore` | 0.471 | +0.044 ± 0.008 |
| **`logprob-argmax`** | **0.502** | **+0.075 ± 0.008** |
| `logprob-expscore` | 0.498 | +0.071 ± 0.010 |

`expscore` picks the level k that maximises p_k + (p_{k−1} + p_{k+1})/e, which is the expected score under the metric. It did not beat a plain argmax on averaged log-probabilities.

- **Gain by question size (logprob-argmax vs tutorial):** +0.05 for 5–9 games, +0.13 for 10–14, +0.08 for 15–20.
- **Chosen:** `logprob-argmax`. It changes 346 of 800 test answers.
- **Submission:** S002, public **0.5174**, 34/53. That is +0.063 over S001; the local gain was +0.075, so local val tracked the leaderboard here.
- **Files:**
  - `results.txt`: full output of `rank_aggregate.py`
  - `rank_logits.log`
  - `rank_logits_{test,val}.npz`: per-game logits, so new rules can be tried offline. Not in git (`*.npz`).
- **Caveat:** the notebook's `predict` cell still uses `meanprob-argmax`. Make new test submissions with `tools/rank_aggregate.py`, not the notebook.
