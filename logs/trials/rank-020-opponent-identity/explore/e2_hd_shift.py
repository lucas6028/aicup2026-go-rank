"""E2: does the opponent view shift with HD x colour (HD1: black is the weaker side)?"""
import numpy as np, pandas as pd
D = r"C:\Users\ttsh1\code\ai-cup\aicup2026-go\Task2_Project\data"
LV = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
tg = pd.read_csv(D + r"\train_games.csv", usecols=["gid", "level", "player_id", "color"]).set_index("gid")
hd = pd.read_csv(D + r"\train_hd.csv").set_index("gid")["hd"]
tg["hd"] = hd
tg["y"] = tg["level"].map({l: i for i, l in enumerate(LV)})
print("train HD share by level x colour (HD<=1 games only): P(hd=1)")
t1 = tg[tg.hd <= 1]
print(t1.groupby(["level", "color"])["hd"].mean().unstack().reindex(LV).round(3).to_string())
print("HD>=2 share by level:", tg.assign(h2=tg.hd >= 2).groupby("level")["h2"].mean().reindex(LV).round(3).to_dict())

def E(l):
    p = np.exp(l - l.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    return p @ np.arange(10)

for split in ["dev", "calib"]:
    own = np.load(D + rf"\preds\permove\permove_{split}.npz", allow_pickle=True)
    opp = np.load(D + rf"\preds\permove\permove_opp_{split}.npz", allow_pickle=True)
    common = np.intersect1d(own["gid"], opp["gid"])
    io = pd.Index(own["gid"]).get_indexer(common); ip = pd.Index(opp["gid"]).get_indexer(common)
    df = tg.loc[common].copy()
    df["Eown"] = E(own["logp"][io]); df["Eopp"] = E(opp["logp"][ip])
    df["d"] = df["Eopp"] - df["Eown"]
    df["band"] = np.where(df.y <= 3, "kyu", "dan")
    print(f"\n{split}: mean (Eopp - Eown) per game, by band x hd x target colour  [n]")
    g = df.groupby(["band", "hd", "color"])["d"].agg(["mean", "sem", "size"]).round(3)
    print(g.to_string())
    print("by level (hd=1 only), colour B / W:")
    g2 = df[df.hd == 1].groupby(["level", "color"])["d"].mean().unstack().reindex(LV).round(2)
    print(g2.to_string())
