# rank-022: where can player recognition still improve? (measurements, no pipeline change)

- **Date:** 2026-11-12
- **Track:** rank (競賽二); one check is in the shape of the player track (競賽一).
- **Ask:** "I want to see any possibility to increase recognize player".
- **Model:** nothing trained, nothing uploaded. Reads rank-020's saved products only.
- **Labels used:** player identity only. No rank label is fitted or scored. No test game, no holdout game or player.
  `unseen.py` uses the dev players' games (identity only). `pairs.py` prints level agreement of recognised pairs as a
  diagnostic (training labels), not used for any choice.
- **Python:** `ai-cup-go\.venv\Scripts\python.exe -I -X utf8`, GPU for `knn.py` (47 s).
- **Shown on:** <https://claude.ai/artifact/R2zfpn7w2BX2zfXwQJawMb> (section "Naming a player from one game…"),
  data files in `datasets/`.

## Commands

```
python -I -X utf8 pairs.py   <Task2_Project> pairs.json     # ~1 min   repeat opponents, harvest counts
python -I -X utf8 knn.py     <Task2_Project> knn.json       # 47 s GPU nearest-training-game matching
python -I -X utf8 localnb.py <Task2_Project> localnb.json   # 286 s    whole-game reply-pattern profile
python -I -X utf8 unseen.py  <Task2_Project>                # ~1 min   encoder on players it never saw -> unseen.json
```

Inputs: `data/oppid/ens_final_lab_poolB.npz` (top-12 candidates of every training opponent side, all-players gallery),
`data/oppid/nnwc_sim_lab_val.npz` + `nb_val.npz` (run1's 28,045 held-out games), `data/sid/run1/emb_train_*.npy`.
Note: `idx` in the `*_lab_*` files is the player index from `g['player_id'].factorize()`, not the class index.

## Baseline being improved (re-counted here, matches rank-020)

Held-out games of gallery players, 6,452 classes: encoder top-1 38.8%, encoder + NB 42.7%, true player in the encoder's
top 50 for 80.1%. By training games of the true player (clean half): 3.1% (5–19), 11.7%, 20.1%, 31.5%, 45.6%,
59.1% (400+). Players with 160+ games hold 71% of the games.

## Tested, identity only, weights chosen on one half of the players and scored on the other

| idea | alone, among the 50 candidates | added to encoder + NB (clean half) |
|---|---|---|
| nearest training GAME of each candidate (max cosine; same-colour max; kernel sums at τ 24 / 48, raw and per game) | 4.2–5.8% | 42.25 → 42.21, **−0.04 ± 0.06 points** |
| whole-game reply profile (offset to the opponent's last move × line × phase; offset to own previous move × phase; NB, α 30/100/300) | 7.2% | 42.25 → 42.26, **+0.01 ± 0.09 points** |

- Nearest game alone over all classes: top-1 3.7%. Two games by one player are not near each other in the embedding;
  identity only appears in the mean over many games. That is the same fact as the size curve above.
- The reply profile carries a little identity (7% against 2% chance) but nothing the encoder lacks.

## Encoder on players it never saw (`unseen.py`; 235 dev players with ≥ 125 HD≤1 games, 100-game centred prototypes)

| query | top-1 | top-5 | exp-decay score |
|---|---|---|---|
| 5 games, one colour | 14.3% | 25.6% | 0.167 |
| 10 games | 23.4% | 34.8% | 0.260 |
| 20 games | 30.9% | 42.5% | 0.336 |

Task 1's NB scores 0.86–0.99 in that shape (its README, 400 candidates). So run1 embeddings are not a way to raise the
player track, and this is why direction B from encoder prototypes found nothing in rank-020.

## Repeat opponents (`pairs.py`; 963,579 HD≤1 training games, top candidate of the opponent side)

- Chance = the same count after shuffling the top candidate among games of the same owner level and colour.
- Top tenth by margin (the likely-correct recognitions): the same candidate is top in another game of the same file for
  52.4% (chance 27.4%); a reverse link (owner is the top candidate in one of the candidate's games) for 41.7% (23.9%).
  Bottom half by margin: 27.5% vs 27.8%, i.e. no excess, those tops are mostly wrong.
- Games in recognised pairs with ≥ 10 games: 3.4% (chance 1.0%); ≥ 20: 0.7% (0.04%).
- Per owner with ≥ 40 games, share of the file against the most frequent top candidate: median 2.6%, 90th pct 5.0%
  (chance 2.0% / 4.0%); top three together 6.5%.
- Reading: recurrence is real but thin. A 5–20 game question rarely holds one opponent twice, so pooling opponent sides
  inside a question cannot add much. Pair support did not turn out to be a usable precision signal either: at a fixed
  margin, "supported" tops agree with the owner's level more often, but that is mostly popularity inside the level.

## Harvest for self-training (`pairs.py`)

Opponent sides in the top tenth by margin, per 100 own games of the attributed player: 0.3 (5–19 games), 1.0, 2.2, 4.9,
9.7, 14.7 (400+). Total 96,358 sides = 9.6% on top of the labelled games.
With the size curve at about +14 points of top-1 per doubling of a player's games, one round is worth roughly +2 points
of top-1 (40 → 42), nearly all of it for players who are already recognised. Not run (needs an encoder retrain).

## Decision

No change. Ranked by expected value per hour, all untested unless marked:
1. Second all-players encoder with another seed, logits averaged (11 h on the PC). Guess +2 to +3 points top-1.
2. Self-training on harvested opponent sides, in the same retrain as 1 (above: about +2 points per round).
3. Turned-board matching for unusual-quadrant test games (rank-020 s18b: about +0.5 points of recognition on test).
Ruled out here: nearest-game matching, reply-pattern profiles, encoder prototypes for unseen players, pooling repeat
opponents inside a question.
Scale: on dev, doubling recognition was worth +0.03 to +0.05; S014's +34% confident recognitions came with +0.036
public. So +5–10% recognition is about +0.005 to +0.01, inside the ±0.02 public noise.

## Not done

- No encoder was trained, so items 1–2 are estimates from the size curve, not measurements.
- The final1 (all-players) encoder was not evaluated here: it has no saved own-side training embeddings.
- A margin loss (ArcFace-style) or a learned pairwise verifier was not tried.
- Nothing was scored on rank; the link from recognition to score is taken from rank-020.
