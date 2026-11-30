"""E1: per-GAME accuracy of own-move view vs opponent-move view (same frozen permove models) on dev/calib.
If the opponent view predicts the TARGET's level better per game than the own view, the model is not just
reading strength: it recognises opponents (memorised training players)."""
import numpy as np, pandas as pd
D = r"C:\Users\ttsh1\code\ai-cup\aicup2026-go\Task2_Project\data"
LV = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
tg = pd.read_csv(D + r"\train_games.csv", usecols=["gid", "level", "player_id", "color"]).set_index("gid")
lvidx = tg["level"].map({l: i for i, l in enumerate(LV)})

for name in ["permove", "permove_pc"]:
    for split in ["dev", "calib", "holdout"] if False else ["dev", "calib"]:
        own = np.load(D + rf"\preds\permove\{name}_{split}.npz", allow_pickle=True)
        opp = np.load(D + rf"\preds\permove\{name.replace('permove', 'permove') }_opp_{split}.npz".replace("permove_pc_opp", "permove_pc_opp"), allow_pickle=True)
        if name == "permove" and split == "dev":
            print("keys own:", {k: own[k].shape for k in own.files})
            print("keys opp:", {k: opp[k].shape for k in opp.files})
        go, lo = own["gid"], own["logp"]
        gp, lp = opp["gid"], opp["logp"]
        common = np.intersect1d(go, gp)
        io = pd.Index(go).get_indexer(common); ip = pd.Index(gp).get_indexer(common)
        y = lvidx.loc[common].to_numpy()
        lo, lp = lo[io], lp[ip]
        def stats(l):
            p = np.exp(l - l.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
            pred = p.argmax(1)
            acc = (pred == y).mean(); adj = (np.abs(pred - y) == 1).mean()
            ce = -np.log(p[np.arange(len(y)), y] + 1e-12).mean()
            return acc, adj, acc + adj / np.e, ce, p.max(1).mean()
        a = stats(lo); b = stats(lp)
        print(f"{name:11s} {split:6s} games {len(common):6d} | own: acc {a[0]:.3f} adj {a[1]:.3f} score {a[2]:.3f} CE {a[3]:.3f} maxp {a[4]:.3f}"
              f" | opp: acc {b[0]:.3f} adj {b[1]:.3f} score {b[2]:.3f} CE {b[3]:.3f} maxp {b[4]:.3f}")
        # by target level
        if name == "permove" and split == "dev":
            for k, l in enumerate(LV):
                m = y == k
                po = np.exp(lo[m] - lo[m].max(1, keepdims=True)); pp = np.exp(lp[m] - lp[m].max(1, keepdims=True))
                print(f"   {l:3s} n {m.sum():5d} own acc {(lo[m].argmax(1) == k).mean():.3f}  opp acc {(lp[m].argmax(1) == k).mean():.3f}"
                      f"  own E {lo[m].argmax(1).mean():.2f} opp E {lp[m].argmax(1).mean():.2f}")
