# Final report: rank-011 team protocol (skeleton written 2026-11-09 ~20:35, before stage F and before holdout)

Fill-in rules (fixed now):
- Success means **holdout primary ≥ 0.7000**, from one `--final` run of the frozen pipeline.
- The dev number is the stage-F dev-CV primary of the selected variant. A dev − holdout gap above 0.03 is flagged as overfitting.
- If holdout is below 0.70, this report says "below target". No further lever is added after holdout has been seen.
- Timing (A10, 2026-11-09 23:3x): holdout is deferred to a fixed trigger. It runs at the earlier of 24 h after lever L1 lands or is dropped, or 2026-11-20 23:59. It never runs on a dev threshold.

## 1. Headline
| | primary (balanced) | secondary (expscore) |
|---|---|---|
| dev (stage F, dev-CV, selected variant V3 ord_tau) | 0.6762 ± 0.0089 | 0.6747 ± 0.0092 |
| dev (stage F, calib→dev, V3) | 0.6752 ± 0.0088 | 0.6746 |
| holdout (single `--final` run) | _ | _ |
| gap dev − holdout | _ | |

## 2. Pipeline (frozen)
Final source list (fixed 2026-11-09 23:21, before stage F):

| source | members | entry form |
|---|---|---|
| cnn | cnn_v2, plus cnn_v2b if it passes A4 (own dev ≥ 0.573) | per-game logp averaged over members, renormalised; centred mean + sd per question |
| humanSL | 6 profiles, 20 own moves | `feat` [14], n_scored-weighted question mean |
| engine | kata1-b18, 1 visit, own + opp, 2 × 41 positions | `feat` [20], question mean |
| permove | rank-015 (Kaggle 10×128) + rank-019 (PC 6×96), own moves | per-game logp averaged over members, renormalised; centred mean + sd |
| permove_opp | the same 2 models on the non-target colour's moves | as permove |
| hand | handfeat.py | question mean |
| spread | spreadfeat.py, 26 robust/tail statistics (A8) | question level |

- Dropped: humansl_opp (A6 lever 1). It never ran: the broken v1 sat in the Kaggle queue and blocked the fixed push, and the retry loop was reaped for low memory at ~23:20, so it missed the 23:30 start rule.
- engine and spread's engine member are the 8-visit versions (L1, A12; A13.1 PASS).
- Combiner: V3 ord_tau (proportional odds, n-scaled), chosen by rank-017's rule (highest dev-CV among V1/V2/V3; S1 check vs the no-fit pool +0.082 on calib→dev). Final fit (c) on dev + calib: 156,000 rows, 909 players, λ 1e-4 (grid floor), α 0.035, F = 99.
- Frozen model: data/stack/final_l1_ord_tau_full_20261110.npz, SHA-256 b46107af7f8e6d984dd41222f5401c09e54431a9259f287b4a228200c34dcffd (A13.2 freeze: all 4 splits recorded for all 7 sources).
  - Stage-F ablations are descriptive only. Fit (c) uses the full list above even if a source ablates negative.
- Decoding: balanced assignment, n/10 per level, separately for public and private on test.

## 3. Where the score comes from (dev progress reads, all logged)

| step | dev balanced | gain |
|---|---|---|
| cnn alone | 0.5943 | |
| + humanSL + hand | 0.6191 | +0.025 |
| + engine | 0.6479 | +0.029 |
| + permove | 0.6490 | +0.001 |
| + permove_opp (rank-019) | 0.6726 | +0.024 |
| permove_opp as 2 members (A6) | 0.6772 ± 0.0090 | +0.005 |
| + spread (A8) | 0.6758 ± 0.0089 | −0.001 |
| + cnn_v2b as 2nd cnn member (A4, #27) | 0.6769 ± 0.0088 | +0.001 |
| engine → 8 visits, incl. spread's member (A12 L1, #28) | 0.6762 ± 0.0089 | −0.0007 ± 0.0022 paired (noise); kept, inclusion unconditional per A12 |
| stage F (V3, selected) | 0.6762 ± 0.0089 (calib→dev 0.6752 ± 0.0088) | |

Stage-F selection set (A13.4, run once, dev_evals #29–#44):

| variant | dev-CV bal / exp | calib→dev bal / exp |
|---|---|---|
| **V3 ord_tau** | **0.6762 ± 0.0089** / 0.6747 | **0.6752 ± 0.0088** / 0.6746 |
| V1 lr_tau | 0.6289 ± 0.0096 / 0.6309 | 0.6408 ± 0.0097 / 0.6386 |
| V2 pool_tau | 0.6285 ± 0.0102 / 0.6298 | 0.6439 ± 0.0094 / 0.6404 |
| no-fit pool (cnn + permove) | 0.5934 ± 0.0120 / 0.5906 | same |

V3 games-per-question curve (dev-CV), n = 5/10/15/20: 0.612 / 0.676 / 0.702 / 0.716.

Ablations of V3, descriptive only (fit (c) uses the full list, A9): cnn alone 0.603, humanSL alone 0.551, engine8 alone 0.540, permove alone 0.568, permove_opp alone 0.617, hand alone 0.315, spread8 alone 0.599; all minus hd1 0.679, all minus hand 0.677.

Oddities, reported and not acted on: V2's calib→dev weights have permove −3.49 next to permove_opp +11.45 (collinearity); the no-fit pool scores below cnn_v2b alone (permove's sharp sumlogp dominates); permove alone through V3 0.568 vs its Kaggle member's direct 0.593; hd1 and hand add nothing to the full stack (+0.003 / +0.001 when removed) but stay in.

## 4. Per level and games-per-question curve (holdout, final run)
_

## 5. Leakage and overfitting controls
- Split by player.
- No shared games: 0 identical move sequences across splits; 0 test games in train.
- Every model fitted on train_v2 only, with the calib players held out.
- The stacker is fitted only by dev player-grouped CV, or on calib.
- Holdout is used once.
- Every amendment (A1–A6) was written before the result it governs.
- Independent audit (leak_audit.md, 2026-11-10 ~01:10): no leak that inflates dev or holdout.
  - PASS: player and game disjointness, including all 8 board symmetries.
  - PASS: the training sets of cnn_v2, rank-015 and rank-019 were recomputed and contain 0 calib, dev or holdout players.
  - PASS: label-free feature code, stacker CV hygiene, and holdout untouched.
  - Minor FAIL: holdout 6D player 29170afa shares 40–79-move openings with two train_v2 6D players (estimated ≤ 0.002). This is a caveat only; holdout membership is unchanged.
  - Mild selection effects: pre-split tuning (rank-003/005/009/010) touched holdout players' games, but no fitted parameter carried over. The A11 pilot used calib labels.
- Count of dev evaluations before stage F: 37 reads in total, 34 of them distinct (3 dev_evals.tsv rows repeat model pilot reads), each logged in its own trial's notes. The audit lists 3 after-the-fact choices (V3 adopted from pilot reads; #23–#24 labelled as progress reads; the opponent-view direction chosen after #23); none was marginal.
  - stacker: 26 (rank-017 `dev_evals.tsv`)
  - cnn: 4 (2 pilot, 2 full; rank-013)
  - permove: 5 (pilot, rank-019, rank-019 on opponent moves, rank-015, rank-015 on opponent moves)
  - humanSL: 2 (rank-014 LR check, two values of C)
  - engine: 0
  - Plus after the audit: cnn_v2b's A4 eval, stacker #27, #28 (L1), and stage F #29–#44 (16 rows; #29 repeats #28 for the curve). Total: 56 dev reads, 55 distinct.
- Caveats:
  - Opponent identity is unknown. An opponent may be a train_v2 player; this is bounded by the small train-vs-calib rank-CE gap.
  - The calib games were in cnn's ival sample, used for epoch choice only.

## 6. Not done / limits
- **Target gap.** No dev-CV configuration reached 0.70. The best is 0.6772 ± 0.0090, 0.023 short (about 2.5 SE), and the last two levers gave +0.005 and −0.001. More dev reads aimed at that gap would be selection on dev, so none were run.
- **humansl_opp dropped**, as described in §2.
  - The broken v1 is still QUEUED. If it ever leaves the queue it fails on missing inputs and burns a little quota, so the user should cancel it in the Kaggle web UI.
- **Komi assumption.** humanSL used komi 0.0 for HD1 games (7.5 for HD0); 0.0 is an assumption. HD ≥ 2 games are excluded (A1).
- **λ at the grid floor.** In stage-F reads, λ landed on the grid minimum 1e-4 in 2–3 of 5 folds. The grid was kept as pre-registered rather than widened after seeing that.
  - Fit (c) trains on about twice the players a dev-CV fold sees, so a holdout a little above dev-CV would not be a red flag. Only dev − holdout > 0.03 is flagged.
- **Opponent-view transfer risk.** The opponent-move sources agree with cnn about 0.003–0.005 less (Spearman rho) on test than on dev. Holdout cannot detect this; only the public LB can.
- **Public offset.** Public − dev ≈ −0.035 from rung t2 on (Appendix), so a local 0.70 would be roughly 0.665 public.
- **Compute.** At ~22:15 and ~23:20, Claude Code stopped every background waiter for low memory (4 GB free of 16). They were not restarted. The leader checked by hand and resumed agents by message.
- **Not tried; options for the user to decide, not pre-registered:**
  - (Done later as L1, A11–A12: engine analysis with 8 visits. It sharpened the per-game loss features on calib (A11 pilot Δ|rho| +0.076) but gave no stacker gain: #28 0.6762 vs #27 0.6769, paired −0.0007 ± 0.0022. After L1, dev reads number 40: the 37 above plus cnn_v2b's own A4 eval (rank-013 row 5, 0.6055), stacker #27 and stacker #28.)
  - A model trained to predict the target's level directly from the opponent's moves. Today's opponent sources predict the opponent's own level.

## 7. Test candidate
- The file is `logs/trials/rank-017-stacker/candidates_final/candidate_l1_ord_tau_full_20261110.csv`, SHA-256 65b856ec0a61d9784bec8ddfde506fafb311616558e6e64579dc685c64fcb851. It is not uploaded (the user uploads).
- verify_candidates (leader re-run): ALL OK; agreement with candidate_a10_v3_full_20261110.csv (1-visit engine) 0.917.
- 800 rows, decoded separately for public and private, 40 per level each.

## Appendix: public leaderboard ladder (A7, uploaded by the user 2026-11-09 21:47–21:48)
| rung | config | dev (balanced) | public | public − dev |
|---|---|---|---|---|
| S004 t1 | cnn alone | 0.5943 | 0.5427 | −0.052 |
| S005 t2 | + humanSL + hand | 0.6191 | 0.5848 | −0.034 |
| S006 t3 | + engine + permove | 0.6490 | 0.6143 | −0.035 |
| S007 t4 | full − hand | — | 0.6345 | — |
| S008 t5 | full | 0.6772 | 0.6418 (38/106) | −0.035 |
| S009 (2026-11-10 20:53) | final frozen L1 pipeline (engine8, spread8, cnn_v2b) | 0.6762 | 0.6312 (47/114) | −0.045 |
| S010 (2026-11-10 23:29) | A10 candidate (1-visit engine, spread, cnn_v2b); not the frozen final | 0.6769 | 0.6436 (44/115) | −0.033 |

- Every block's gain transfers: the opponent block gives +0.028 on public and +0.028 on dev, and the engine block gives +0.029 vs +0.030.
- From t2 on, the level offset is a near-constant −0.035.
- S009 vs S008: −0.011 public. The two files differ on only 45 of the 400 public questions, so this is about 1 SE of the paired difference and is not evidence either way. The final file is not switched on a public read (A7).
- S010 vs S009: +0.012 public on 34 differing public questions (about 1.3 SE by the same estimate); vs S008: +0.002 on 37 differing. Also not evidence either way. S010 is the last upload, so the leaderboard entry is now the A10 file and not the frozen final (S009).
- All five share the same 400 public questions, so their noise is correlated: the offset is partly one draw (SE ≈ 0.02) and partly a real dev → test shift. These data cannot separate the two.
