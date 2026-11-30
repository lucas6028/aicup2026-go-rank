# rank-009: averaging the rank CNN over the 8 board symmetries (test-time augmentation)

- **Date:** 2026-11-08
- **Track:** rank (競賽二)
- **Origin:** rank-006 step C, run alongside A and B.
- **Model:** rank-001 `tutorial/rank-trained-models/best_model.pth`, unchanged (the S002/S003 model). Nothing trained, nothing uploaded.
- **Data:**
  - **Local val:** the same 2,000 questions as rank-003 (`load_val`, 200 per level, seed 0, 19,867 games).
  - **Test:** 800 questions, 10,000 games.
- **Python:**
  - Inference: `ai-cup-go\.venv` (torch 2.6.0+cu124), GPU.
  - Scoring: `Task1_Project\.venv`, which has scipy.
- **Question:** does averaging over the 8 rotations and reflections help? AlphaGo used that average when evaluating its raw network.
- **Expectation, written before the run (rank-006):** a small gain at best. The model was trained without augmentation and has a fully connected head, so averaging could hurt.

## Commands

```
..\..\ai-cup-go\.venv\Scripts\python.exe -I -X utf8 logs\trials\rank-009-symmetry-tta\tta_logits.py     # 12 min GPU (val 8 min, test 235 s)
..\Task1_Project\.venv\Scripts\python.exe -I -X utf8 logs\trials\rank-009-symmetry-tta\score_tta.py      # seconds
```

- **What `tta_logits.py` does:** parses each game once and runs the model on the 8 transforms of all 500 planes. `sym(x, s)` flips when s ≥ 4, then rotates by s mod 4 quarter turns.
- **Unit test (before the run):** the 8 transforms are all distinct, the identity is exact, and composing any two gives one of the 8.
- **Variants:**
  - `sym0`: identity only.
  - `mean8`: mean of log-softmax over the 8 symmetries. This was chosen in advance as the primary variant.
  - `mean8prob`: log of the mean softmax. Secondary.
- **Format:** each variant is saved in `rank_logits.py` format under `<variant>/`, so `src/rank_aggregate.py` can score it directly.
- **Sanity check:** `sym0` reproduces rank-003's val and test logits exactly (same questions, max abs diff 0).

## Results (`results.txt`)

| variant | per-game acc | logprob-argmax | logprob-balanced |
|---|---|---|---|
| `sym0` (= S002/S003) | 23.4% | **0.5016** | **0.5363** |
| `mean8` | 22.7% | 0.4716 (−0.030 ± 0.008) | 0.5285 (−0.008 ± 0.007) |
| `mean8prob` | 22.5% | 0.4755 (−0.026 ± 0.008) | 0.5289 (−0.007 ± 0.007) |

Differences are paired over the 2,000 questions, ±1 SE.

- **Per-symmetry accuracy:** the identity scores 23.4%. Each of the other 7 orientations scores 20.5–21.5%.
- **Per-game answers are unstable.** Each non-identity orientation's argmax agrees with the identity's on only 40–44% of games.
- **On test,** `mean8` would change 297 answers under `logprob-argmax` and 264 under `logprob-balanced`, compared with S002/S003's rules.

## Reading

- **Averaging over symmetries hurts.** Under the S002 rule it costs 0.030, about 4 SE. Under the S003 rule the drop is inside the noise.
- **The model is far from symmetry-invariant.** A rotated board scores 2–3 points lower per game, and in most games the rotated board gets a different answer.
- **Two explanations fit, and this run can't separate them:**
  1. The model learned orientation-specific patterns from never seeing rotated boards, so rotated inputs are partly out of distribution.
  2. Orientation itself carries level information. For example, players habitually open in a particular corner, and that habit could differ by level. Averaging would then erase real signal.
- **Side finding:** a 40–44% agreement rate means individual per-game predictions are very noisy. The per-question score comes from averaging many weak votes. That is consistent with rank-005's finding that the model depends heavily on game length.

## Decision

- **Don't use symmetry averaging** with this checkpoint. S003 (`sym0` + `logprob-balanced`) stays the best submission.
- **For any retraining (rank-006 step D):** augmenting with the 8 symmetries is not automatically safe, because explanation 2 would make it remove signal. Test it as an A/B rather than assuming it helps.
