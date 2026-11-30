# rank-006: which AlphaGo / AlphaZero techniques apply to rank? (desk review, verified)

- **Date:** 2026-11-08
- **Track:** rank (競賽二)
- **Kind:** literature and code review. Nothing trained, nothing uploaded, no GPU used.
- **Question:** the user asked whether any AlphaGo / AlphaZero technique can be applied to Task 2.
- **Process:**
  1. Claude answered in chat with a ranked list of 4 techniques.
  2. A sub-agent checked 12 claims from that answer against the repo, the test CSVs and primary sources. It was told to look for errors, not to confirm.
  3. Claude re-ran the sub-agent's 3 data scripts and got the same numbers (`results.txt`).
  4. This note records the corrected picture. `verification.md` has the full claim-by-claim table.
- **Files:**
  - `count_moves.py`: moves per game and per question in the test set, counting only the `color_k` player's moves
  - `val_players.py`: how many players sit entirely inside the rank-001 val split
  - `hd_check.py`: how the `HD[1]` tag is spread across the test set
  - `results.txt`: output of all three scripts
  - `verification.md`: the sub-agent's claim table, condensed
- **Python:** `ai-cup-go\.venv\Scripts\python.exe -I -X utf8`. Each script takes seconds to about 1 min on CPU.
- **Not kept:** `go.tar.gz` (the SE models, 449 MB) and the downloaded papers and code stay in the session scratchpad, which is temporary.

## What does not transfer

- **MCTS and self-play RL don't transfer.** They make an agent play stronger and carry no rank signal.
- **SE-MCTS doesn't help either.** It comes from the SE paper and adjusts playing strength. The paper's rank prediction uses no search (§4.2).
- **One self-play by-product does transfer.** The value and score networks it produced can score each move, for example point loss from `scoreLead` before and after it. They can do this with one visit or a few.

## Facts established (all verified)

| Fact | Evidence |
|---|---|
| **Level mapping:** D = 10–12k, C = 7–9k, B = 4–6k, A = 1–3k, then 1D–6D. Which server's rank scale this is goes unstated. | `ai-cup-go\AICup-2026-Tutorial\README.md:11,76` (official tutorial). The dataset README has no mapping. |
| **Test-set size:** 12.50 games per question; 222 moves per game (median 229, range 100–367); 111 moves per game by the `color_k` player; 1,389 own moves per question (10th / 50th / 90th percentile 538 / 1,378 / 2,286); **1.11M** own moves in total. | `results.txt` |
| **The current val split can never be made player-disjoint:** 0 of 8,007 players have all their games in it, and 7,463 have at least one. | `results.txt` (`val_players.py`) |
| **What the CNN sees:** 250 boards × 2 planes (black / white). Colour is never read: not the training `color` column and not the test `color_k` columns. | `tutorial/utils.py:53-84`, `tutorial/rank_workers.py:24`, `src/rank_logits.py:41-48` |
| **No symmetry use** in training or inference. rank-004's duplicate check is the only place the 8 orientations appear. | Notebook cells 11, 16 and 20; `rank_logits.py:93-113` |
| **`HD[1]`:** 2,280 of 10,000 test games. Black moves first in every one. The tag is mixed inside 510 questions; 18 questions are all `HD[1]`. Training SGFs have no `HD` tag. | `results.txt` (`hd_check.py`) |

## The techniques, corrected

### 1. KataGo humanSL: a rank-conditioned human move model (the original #1, still the top candidate)

**What it is:** AlphaGo's supervised policy network, with the rank given as an extra input.

- **Released:** KataGo v1.15.0 (2024-07-19) as `b18c384nbt-humanv0`.
- **Rank presets:** set through `humanSLProfile` in `overrideSettings`. There are `rank_20k`…`rank_9d`, `preaz_*`, `proyear_*`, and asymmetric `rank_{BR}_{WR}`. The 20k–9d range covers our whole 12k–6d.
- **Output:** with `includePolicy: true`, the result carries a `humanPolicy` field.

**Corrections to the chat answer:**

- **It can run alone.** The engine can load it as the only `-model`; it doesn't need to sit beside a main network.
- **It can run in Python.** A raw PyTorch checkpoint `b18c384nbt-humanv0.ckpt` (324 MB) is published "for experimentation or for finetuning". `python/humanslnet_server.py` loads it, but one position at a time, so batching needs our own wrapper.
- **The presets assume KGS.** They hard-code source = KGS (`sgfmetadata.cpp:218-235`), so `rank_10k` means a KGS-scale 10k. Don't map one profile to each class. Feed the log-likelihoods for about 15k–9d into a small classifier and let it learn the offset. In Python the metadata source can also be set to Fox.
- **Training data source:** no official statement was found.
- **Throughput on our GPUs:** unknown. The only number found is an RTX 4070 running the main b18c384 net: 1,011 evals/s with OpenCL and 2,627 with TensorRT.
- **Cost on test:**
  - 1.11M own moves × 10 profiles ≈ 11M forward passes, about 1–3 h at 4070 speed and slower on a 1660 Ti or T4.
  - Calibration on about 2,000 training questions costs about 2.5× that.
  - Sampling about 30 own moves per game cuts the cost about 4×.
- **Caveat for high dans:** KataGo's docs warn that the 1-visit human policy "might start to fall short" at mid-to-high dan. 6 of our 10 classes are dan.

### 2. Fine-tune a pretrained Go network instead of retraining from scratch (missed in the chat answer)

- **Option A:** fine-tune the humanSL `.ckpt` on AI CUP labels. Remap its rank input to our 10 classes, or add a rank head or a Bradley-Terry strength head.
- **Option B:** train our own rank-conditioned policy, P(move | position, class), on the 1M AI CUP games, then classify by the summed log-likelihood.
- **Why this beats retraining from scratch:** either option fixes the rank-scale mismatch at its source.

### 3. AlphaZero-style per-move inputs (the original #2, now the fallback if retraining)

- **Input:** use player-relative planes (8 own + 8 opponent boards) plus a side-to-move plane. Score only the `color_k` player's moves.
- **Correction:** side to move is already recoverable from the current input. The real gap is that the model is never told which side the label belongs to.
- **Weaker evidence for an extra policy head than the chat answer implied.** AlphaGo Zero's joint policy+value network *lost* a little move-prediction accuracy. It only regularised the shared representation.
- **Budget:** a new feature-extraction kernel (166 min last time), about 100× more samples than per-game training, and the 12 h Kaggle cap. That leaves realistically 1–2 runs before 2026-11-24.

### 4. Averaging over the 8 symmetries at inference, with the current checkpoint (the original #3; cheap, may not help)

- **Correction:** the chat answer said "AlphaGo evaluates positions under the 8 rotations and reflections". That is wrong as written. What AlphaGo actually did:
  - augmented the training data with all 8 symmetries;
  - picked one random symmetry per evaluation during search;
  - averaged over all 8 only when testing the bare network.
- **Expected gain is small.** That 8-way average raised AlphaGo's policy accuracy only from 55.9% to 57.0%, and that network had been trained *with* augmentation. Ours was trained without it, and its fully connected head doesn't respect symmetry, so the average may even hurt.
- **Cost:** about 22 min on val and 12 min on test.

### 5. Move quality from an engine (was "low priority"; now a credible extra input)

- **Signals:**
  - point loss per move, from the raw network or a few visits;
  - how often the player's move matches the engine's top move;
  - signals KataGo's docs list as rank-sensitive, such as how the human-policy probability of the played move changes between the current rank and a few ranks higher.
- **Use:** extra inputs to a combined model.
- **`HD[1]` games need a komi decision** before KataGo can evaluate them.

### 6. The SE pretrained model (the original #4, downgraded)

- **What the archive is:** `go.tar.gz` holds 5 TorchScript files (`se_go.pt`, `se_infty_go*.pt`, `sl_go.pt`) and no README. Each is 20 blocks × 256 channels with 18 input planes, and outputs a policy, a value, β and an extra "weight" head.
- **Not loaded:** loading TorchScript runs code embedded in the file. The sub-agent only listed the archive and read its plain-text parts.
- **Coverage is the main problem.** It was trained on Fox ranks 3–5k…9d, so D (10–12k) and C (7–9k) are outside its range and B is only partly inside.
- **Encoding:** we would also have to reproduce MiniZero's Go features exactly, from `go.cpp:291-319`. The official way to run it is a Linux container plus a C++ build.

## Corrections to the chat answer's reasoning

- **The SE paper's "80% at 15 games vs 49% at 100" can't be compared with our task, for a different reason than the chat gave.**
  - *What the chat said:* the paper's classifier baseline (SLsum) sums probabilities, like our `meanprob-argmax`, so the gap overstates our gain.
  - *Weak reason:* SLsum does sum probabilities (paper and `evaluator.cpp`). But SLsum classifies individual positions, and over 1,000+ near-flat per-position outputs, summing probabilities and summing log-probabilities pick nearly the same answer. Our +0.075 came from per-game outputs that were peaked.
  - *Stronger reasons:*
    - The evaluator draws the N games **at random from every player of that rank**, with replacement. "15 games" is not one player's games.
    - The score is exact match on 11 Fox ranks, against our 10 classes with 1/e partial credit.
    - SE predicts by the nearest calibrated rank average; the SL baseline takes a plain argmax.
    - Whether the paper's split is player-disjoint is never stated.
- **"rank-004 showed the val split leaks" was overstated.** rank-004 showed that players can be identified from their games: 29.5% top-1 among 8,007 candidates. It never measured whether the CNN's val score is inflated. Local val (0.502) is in fact below public (0.517), but val questions are shorter (9.9 vs 12.5 games).
- **Move counts:** the chat said 240 / 120 / 1,500 / 1.2M. The measured numbers are 222 / 111 / 1,389 / 1.11M.

## Validation consequences

- **New feature sources can be validated honestly.** Hold out whole players from the training CSVs. humanSL and SE never saw AI CUP data, so only the small calibration classifier needs that split.
- **Anything combined with the current CNN cannot be validated honestly.** Every player has games in the CNN's training data. The public leaderboard is the only check, with about ±0.02 noise.
- **The bar a new method must clear:** S003 is public 0.528 and S002 is 0.517; the CNN's local val is 0.502.
- **Keep `logprob-balanced`** on top of whatever produces the probabilities.

## Candidate next steps (for the user to choose; none started)

| Step | Cost | What it decides |
|---|---|---|
| A. Build a player-disjoint evaluation set from the training CSVs (whole players held out; same game-count mix as the test set) | under 1 h, CPU | Needed by B, D and any later combined model |
| B. humanSL pilot: 200–300 held-out-player questions, about 30 own moves per game, 10–15 profiles from 15k to 9d. Measure evals/s; fit a small classifier on the summed log-likelihoods | half a day; GPU at a size we choose | Whether to scale humanSL up (worth it only if it clearly beats about 0.50 on held-out players), and whether to use the engine or the Python `.ckpt` |
| C. 8-symmetry averaging, A/B on the current val | about 30 min, GPU | A small and uncertain gain; independent of the others |
| D. Fine-tune humanSL, or train a rank-conditioned policy on AI CUP data | 1–2 Kaggle runs | Only if B shows promise |
| E. Engine move-quality features | similar to B | A candidate extra input; only after B |

**Recommended order:** A → B, with C run alongside since it is independent. **Decision: pending the user.**

## Sources

- SE paper: <https://arxiv.org/abs/2502.17109>, <https://arxiv.org/html/2502.17109v2>
- SE project page and models: <https://rlg.iis.sinica.edu.tw/papers/strength-estimator/>
- SE code: <https://github.com/rlglab/strength-estimator> (`iclr2025`: `strength/misc/evaluator.cpp`, `strength/trainer/st_data_loader.cpp`, `cfg/se_go.cfg`, `cfg/sl_sum_go.cfg`)
- MiniZero Go features: <https://github.com/rlglab/minizero/blob/main/minizero/environment/go/go.cpp>
- KataGo Analysis Engine docs: <https://github.com/lightvector/KataGo/blob/master/docs/Analysis_Engine.md>
- KataGo v1.15.0 release: <https://github.com/lightvector/KataGo/releases/tag/v1.15.0>
- KataGo code: `cpp/neuralnet/sgfmetadata.cpp`, `cpp/command/writetrainingdata.cpp`, `python/humanslnet_server.py`
- Throughput reference: <https://www.lifein19x19.com/viewtopic.php?p=278149>
- AlphaGo Zero: <https://discovery.ucl.ac.uk/id/eprint/10045895/1/agz_unformatted_nature.pdf>
- AlphaGo: <https://storage.googleapis.com/deepmind-media/alphago/AlphaGoNaturePaper.pdf>
- Maia-2 (chess analogue): <https://arxiv.org/abs/2409.20553>
- Organiser tutorial (level mapping): <https://github.com/AILAB-NDHU/AICup-2026-Tutorial>

Any external model or data used must be cited in the final report, along with its contribution.

## Not checked

- How humanSL or SE actually score on AI CUP data (neither was run).
- How fast KataGo's Python feature code is.
- Whether AI CUP's games come from Fox.
- Maia-2's exact conditioning inputs.
