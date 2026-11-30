# rank-005: does the rank CNN use the move history?

- **Date:** 2026-11-08
- **Track:** rank (競賽二)
- **Model:** rank-001 `tutorial/rank-trained-models/best_model.pth`, unchanged. Nothing trained, nothing uploaded.
- **Data:** the same 2,000 local val questions as rank-003 (`load_val`, 200 per level, seed 0, 19,867 games).
- **Python:** `ai-cup-go\.venv` (torch 2.6.0+cu124), run with `-I -X utf8` from `Task2_Project/`.
- **Question:** the input is the last 250 boards (500 planes). Does the model use that history, or mostly the
  final position? If it mostly reads the final position, the history is wasted. That would favour a model that
  judges each move.

## Planned reading (written before the run)

Blanking creates inputs the model never saw in training. So a small drop is a clear result: the model reads
the final position. A large drop could mean "the history matters" or just "out of distribution", and this probe
cannot tell those apart.

## Commands

```
..\..\ai-cup-go\.venv\Scripts\python.exe -I -X utf8 logs\trials\rank-005-history-ablation\history_ablation.py   # 295 s, GPU
..\..\ai-cup-go\.venv\Scripts\python.exe -I -X utf8 logs\trials\rank-005-history-ablation\score_ablation.py     # seconds
..\..\ai-cup-go\.venv\Scripts\python.exe -I -X utf8 logs\trials\rank-005-history-ablation\length_check.py       # ~1 min, CPU
```

`history_ablation.py` parses each game once and runs the model on five versions of the input:

- `zero_K`: keep the last K boards and set every earlier plane to 0.
- `repeat_1`: all 250 boards replaced by the final board.

## Results (`results.txt`)

The question score uses `logprob-argmax` (the S002 rule). "Retained" is the share of the gain over always
answering "A" (0.174).

| input | per-game acc | question exact | question score | vs normal | retained | per-game answers |
|---|---|---|---|---|---|---|
| `zero_250` (normal) | 23.4% | 36.0% | **0.502** | — | 100% | spread, D/6D heavy |
| `zero_100` | 13.6% | 10.8% | 0.147 | −0.355 ± 0.010 | −8% | 76% D |
| `zero_25` | 10.2% | 10.0% | 0.137 | −0.365 ± 0.010 | −11% | 97% D |
| `zero_1` (final board only) | 9.9% | 10.0% | 0.137 | −0.365 ± 0.010 | −11% | 100% 6D |
| `repeat_1` (final board ×250) | 14.0% | 14.5% | 0.209 | −0.293 ± 0.011 | 11% | 49% 6D |

**Sanity check:** `zero_250` reproduces rank-003's val logits exactly (max abs diff 0, same questions).

**Follow-up: game length (`length_check.txt`).**

| | Spearman with move count |
|---|---|
| true level | −0.09 (median 234 moves at D down to 210 at 6D) |
| model's answer | **−0.32** |

- 46% of 100–150-move games are answered 6D, and 20–25% of games over 200 moves are answered D.
- Per-game accuracy is flat across lengths (21–24%).

## Reading

- **The probe can't answer the question.** Every blanked input collapses to an almost constant answer. Even
  `zero_100` collapses, though it keeps 100 boards of real history. This is the out-of-distribution failure
  planned for above, so "uses the history" and "breaks on unfamiliar input" can't be separated.
- **What it rules out:** the model does not work from the final position alone. Both final-only versions land
  near the always-"A" level (0.137 and 0.209 against 0.174).
- **Side finding:** the model's answers depend on game length 3–4 times more strongly than the true levels do. Short games
  are pushed to 6D and long games to D. This is one source of the D/6D-heavy answers seen since rank-002.
  How the test players' games are distributed by length is not known.

## Decision

- **Don't probe this checkpoint further.** Blanking tells us little, and a clean answer needs a model trained on
  less history, which costs as much as a real change.
- **The choice stays open:** add the player's colour to the current input, or build a per-move model. Today
  `SGFParseRankPrediction` ignores both the training `color` column and the test `color_1..20`, so the model
  can't tell whose level it is predicting. This trial favours neither option.
- Next rank work should be a training change, logged as its own trial.
