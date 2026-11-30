import os, re, collections
import pandas as pd

D = r"C:\Users\ttsh1\code\ai-cup\aicup2026-go\Go_Dataset\task2_tests"
c = collections.Counter(); first = collections.Counter(); colhd = collections.Counter()
qmix = collections.Counter()
for s in ("public", "private"):
    d = pd.read_csv(os.path.join(D, "rank_prediction_test_%s.csv" % s), keep_default_na=False)
    for _, r in d.iterrows():
        hds = []
        for i in range(1, int(r.num_games) + 1):
            g = r["sgf_%d" % i]
            hd = re.search(r"HD\[(\d+)\]", g).group(1)
            c[hd] += 1; hds.append(hd)
            m = re.search(r";([BW])\[", g)
            first[(hd, m.group(1))] += 1
            colhd[(hd, r["color_%d" % i])] += 1
        qmix["all0" if set(hds) == {"0"} else "all1" if set(hds) == {"1"} else "mixed"] += 1
print("HD values", dict(c))
print("first mover by HD", dict(first))
print("target colour by HD", dict(colhd))
print("questions", dict(qmix))
