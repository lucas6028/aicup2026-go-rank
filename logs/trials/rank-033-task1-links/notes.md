# rank-033: are the rank-test players among the Task 1 test units? (check only)

- **Date:** 2026-11-21 12:20–12:40
- **Track:** rank (競賽二). Nothing trained, nothing fitted, no candidate, no upload. Label-free on both test sets;
  the reference uses player identity of training players only.
- **Why:** more games of the same player is the one thing that would lift a question a lot (stack × A on calib:
  0.69 at 5 games, 0.78 at 10, 0.84 at 20). rank-029 had packed the Task 1 new test set (`data/t1test2`: 1,200
  candidates of 10 games and 800 questions of 1–5 games, 14,200 games). If the Task 2 test players were among those
  candidates, each linked question would gain 10 games.
- **Python:** `ai-cup-go\.venv\Scripts\python.exe -X utf8`, from `Task2_Project/`.
  - `t1_embed.py --run data/sid/sid_all_{d20,w192}_sym` → `data/t1test2/sid/<run>/emb_test_{own,opp}.npy` (GPU, 1 min).
  - `link.py` → `link.txt`, `link.npz`.

## Result: no (about 4% at most)

- No game is shared: 0 move hashes in common between the Task 1 test games, the Task 2 test games and training.
- Style link (own-side prototypes of two symmetry-trained all-players encoders, same colour):

| | nearest candidate is the true one | gap best − second above 0.125 |
|---|---|---|
| reference, true candidate in the pool (505 never-seen training players, question of 5–20 games against candidates of 10 other games) | 73% | 52% of the true matches, 1.5% of the wrong ones |
| **Task 2 questions → Task 1 candidates** | – | **3.7%** |

- Reading the reference back: about 4% of the Task 2 questions have their player among the 1,200 Task 1 candidates.
  The two test sets are different draws of a much larger held-out population. Pooling the linked units would touch
  about 30 questions; worth about +0.001 to +0.002 and not checkable. **Not built.**
- Side fact: Task 1's own questions (1–5 games) find a nearest candidate in their own half 69% of the time with these
  encoders; the encoders are no Task 1 solution.
