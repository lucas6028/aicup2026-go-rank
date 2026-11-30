"""Claim 4: games per question, moves per game, own moves per question, from the Task 2 test CSVs."""
import re
import sys

import numpy as np
import pandas as pd

D = r"C:\Users\ttsh1\code\ai-cup\aicup2026-go\Go_Dataset\task2_tests"
mv = re.compile(r";([BW])\[([a-s]{0,2})\]")
tot_games = 0
all_moves, all_own, all_own_nopass, q_own, q_games, hd1 = [], [], [], [], [], 0
other_tags = {}
color_counts = {}
for split in ("public", "private"):
    d = pd.read_csv(f"{D}\\rank_prediction_test_{split}.csv", keep_default_na=False)
    for _, r in d.iterrows():
        n = int(r["num_games"])
        own_q = 0
        ng = 0
        cols = set()
        for i in range(1, 21):
            s = r[f"sgf_{i}"]
            c = r[f"color_{i}"]
            if not str(s).strip():
                assert i > n
                continue
            ng += 1
            cols.add(c)
            color_counts[c] = color_counts.get(c, 0) + 1
            ms = mv.findall(s)
            if "HD[1]" in s:
                hd1 += 1
            for t in re.findall(r"([A-Z]{1,2})\[", s):
                other_tags[t] = other_tags.get(t, 0) + 1
            own = [m for m in ms if m[0] == c.upper()]
            own_np = [m for m in own if m[1] not in ("", "tt")]
            all_moves.append(len(ms))
            all_own.append(len(own))
            all_own_nopass.append(len(own_np))
            own_q += len(own)
        assert ng == n, (r["question_id"], ng, n)
        assert len(cols) == 1, (r["question_id"], cols)
        q_own.append(own_q)
        q_games.append(n)
    tot_games += 0

q_games = np.array(q_games); q_own = np.array(q_own)
all_moves = np.array(all_moves); all_own = np.array(all_own)
print("questions", len(q_games), "games", q_games.sum(), "games/question mean %.3f median %d" % (q_games.mean(), np.median(q_games)))
print("moves/game mean %.1f median %.0f min %d max %d" % (all_moves.mean(), np.median(all_moves), all_moves.min(), all_moves.max()))
print("own moves/game mean %.1f median %.0f" % (all_own.mean(), np.median(all_own)))
print("own moves/question mean %.0f median %.0f min %d max %d" % (q_own.mean(), np.median(q_own), q_own.min(), q_own.max()))
print("total own moves %d (non-pass %d); total moves %d" % (all_own.sum(), np.sum(all_own_nopass), all_moves.sum()))
print("own moves/question pctl 10/50/90:", np.percentile(q_own, [10, 50, 90]).round())
print("colour counts per game:", color_counts)
print("HD[1] games:", hd1)
print("SGF tags:", other_tags)
