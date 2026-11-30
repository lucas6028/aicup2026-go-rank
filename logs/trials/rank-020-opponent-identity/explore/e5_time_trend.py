"""E5: is there a within-player trend of perceived strength along file order / game_id order?
Also: autocorrelation of per-game perceived strength vs lag in file order (drift => positive, decaying)."""
import numpy as np, pandas as pd
D = r"C:\Users\ttsh1\code\ai-cup\aicup2026-go\Task2_Project\data"
LV = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
tg = pd.read_csv(D + r"\train_games.csv", usecols=["gid", "level", "row", "player_id", "game_id", "color"]).set_index("gid")
tg["y"] = tg["level"].map({l: i for i, l in enumerate(LV)})
tg["gnum"] = tg["game_id"].str[2:].astype(int)
print("game_id vs gid monotone within file:", (tg["gnum"].diff().dropna() > 0).mean().round(4), "| gnum range", tg.gnum.min(), tg.gnum.max(), "| unique", tg.gnum.nunique())
print(tg.head(3).to_string())
# is each player's set of rows contiguous / interleaved?
sp = tg.groupby("player_id")["row"].agg(["min", "max", "size"])
print("player row span / n_games quantiles:", ((sp["max"] - sp["min"] + 1) / sp["size"]).quantile([.1, .5, .9]).round(1).to_dict())

def E(l):
    p = np.exp(l - l.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    return p @ np.arange(10)

def load(path):
    z = np.load(D + path, allow_pickle=True)
    return pd.Series(E(z["logp"]), index=z["gid"])

for split in ["dev", "calib"]:
    cn = load(rf"\preds\cnn_v2\cnn_v2_{split}.npz"); po = load(rf"\preds\permove\permove_{split}.npz"); pp = load(rf"\preds\permove\permove_opp_{split}.npz")
    g = pp.index
    df = tg.loc[g].copy()
    df["e"] = (cn.reindex(g).values / 0.56 + po.reindex(g).values / 0.375 + pp.values / 0.372) / 3   # rough level units
    df["opp"] = pp.values / 0.372; df["own"] = po.reindex(g).values / 0.375
    df = df.sort_values(["player_id", "gnum"])
    df["r"] = df.groupby("player_id")["gnum"].rank(pct=True)
    df["ec"] = df["e"] - df.groupby("player_id")["e"].transform("mean")
    cnt = df.groupby("player_id")["e"].transform("size")
    d2 = df[cnt >= 15]
    print(f"\n{split}: players with >=15 scored games: {d2.player_id.nunique()}")
    print(" centred perceived level by within-player order decile:", d2.groupby(pd.cut(d2["r"], 10))["ec"].mean().round(3).tolist())
    corr = d2.groupby("player_id").apply(lambda x: np.corrcoef(x["r"], x["e"])[0, 1])
    print(f" within-player corr(order, perceived level): mean {corr.mean():+.3f} median {corr.median():+.3f} share>0 {(corr > 0).mean():.2f}")
    # lag autocorrelation of centred values (by order within player)
    for lag in [1, 2, 5, 10]:
        a = d2.groupby("player_id")["ec"].apply(lambda x: pd.Series(x.values[:-lag] * x.values[lag:]).mean() if len(x) > lag else np.nan)
        v = d2.groupby("player_id")["ec"].var()
        print(f"   lag {lag:2d} autocorr (mean over players) {np.nanmean(a / v):+.3f}")
    # own-opp game-level correlation within player
    d2 = d2.assign(oc=d2["own"] - d2.groupby("player_id")["own"].transform("mean"), pc=d2["opp"] - d2.groupby("player_id")["opp"].transform("mean"))
    print(f" within-player game-level corr(own, opp): {np.corrcoef(d2.oc, d2.pc)[0, 1]:+.3f}")
    pm = d2.groupby("player_id")[["own", "opp", "y"]].mean()
    pm["own_r"] = pm["own"] - pm.groupby("y")["own"].transform("mean"); pm["opp_r"] = pm["opp"] - pm.groupby("y")["opp"].transform("mean")
    print(f" between-player (within level) corr of mean own vs mean opp: {np.corrcoef(pm.own_r, pm.opp_r)[0, 1]:+.3f}  (raw, not noise-corrected)")
    print(" between-player SD of mean perceived level by level:", d2.groupby(["y", "player_id"])["e"].mean().groupby("y").std().round(2).tolist())
