"""Check the vectorised tokenizer against Task1 features.game_tokens on random games."""
import collections
import numpy as np
from common2 import load_index, load_moves

src = open("nb_rank.py", encoding="utf-8").read()
ns = {}
exec(src.split("# ---------------- data, held-out questions")[0], ns)
tokenize = ns["tokenize"]
from features import game_tokens  # noqa: E402

idx = load_index(); mv = load_moves()
rng = np.random.default_rng(1)


def conv(f, t):
    if f == "op": j, p = map(int, t[1:].split("_")); return j * 362 + p
    if f == "bg": p, q = map(int, t[1:].split("_")); return p * 362 + q
    if f == "rs":
        a = t[1:].split("_"); ph = int(a[0])
        return ph * 82 + 81 if a[1] == "far" else ph * 82 + (int(a[1]) + 4) * 9 + int(a[2]) + 4
    if f == "ln": ph, v = map(int, t[1:].split("_")); return ph * 6 + v - 1
    if f == "sf": ph, d = map(int, t[1:].split("_")); return ph * 9 + d
    if f == "len": return min(int(t[3:]), 23)


bad = 0
for r in rng.choice(len(idx), 200, replace=False):
    row = idx.iloc[r]
    g = np.asarray(mv[row.start: row.start + row.n_moves])
    mine = tokenize(g, np.array([0]), np.array([len(g)]), np.array([int(row.color == "W")]))
    ref = game_tokens(list(g), row.color)
    for f in mine:
        if collections.Counter(mine[f][1].tolist()) != collections.Counter(conv(f, t) for t in ref[f]):
            bad += 1; print("MISMATCH", r, f, len(mine[f][1]), len(ref[f])); break
print("games checked 200, mismatching games:", bad)
