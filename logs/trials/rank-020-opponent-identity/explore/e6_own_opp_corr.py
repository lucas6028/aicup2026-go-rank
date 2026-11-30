"""E6: are own-side and opponent-side quality measures correlated per game / per player for the engine features?"""
import numpy as np, pandas as pd
D = r"C:\Users\ttsh1\code\ai-cup\aicup2026-go\Task2_Project\data"
LV = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
tg = pd.read_csv(D + r"\train_games.csv", usecols=["gid", "level", "player_id", "color", "n_moves"]).set_index("gid")
tg["y"] = tg["level"].map({l: i for i, l in enumerate(LV)})
hd = pd.read_csv(D + r"\train_hd.csv").set_index("gid")["hd"]
z = np.load(D + r"\engine8\engine8_dev.npz", allow_pickle=True)
names = [str(x) for x in z["feat_names"]]
F = pd.DataFrame(z["feat"], columns=names, index=z["gid"])
df = tg.loc[F.index].join(F)
df["hd"] = hd.reindex(df.index)
cnt = df.groupby("player_id")["y"].transform("size"); df = df[cnt >= 15]
print("players", df.player_id.nunique(), "games", len(df))
for f in ["loss_mean", "loss_median", "frac_gt1", "frac_gt3", "logprior_mean", "top1_rate"]:
    o, p = df["own_" + f], df["opp_" + f]
    oc = o - o.groupby(df.player_id).transform("mean"); pc = p - p.groupby(df.player_id).transform("mean")
    pm = df.groupby("player_id")[["own_" + f, "opp_" + f, "y"]].mean()
    orr = pm["own_" + f] - pm.groupby("y")["own_" + f].transform("mean"); prr = pm["opp_" + f] - pm.groupby("y")["opp_" + f].transform("mean")
    print(f"{f:14s} game-level within-player corr(own,opp) {np.corrcoef(oc, pc)[0,1]:+.3f} | player-level within-level corr {np.corrcoef(orr, prr)[0,1]:+.3f}"
          f" | level-mean corr(own, y) {np.corrcoef(pm['own_'+f], pm.y)[0,1]:+.3f} corr(opp, y) {np.corrcoef(pm['opp_'+f], pm.y)[0,1]:+.3f}")
# does the last mover / game length explain the shared factor?
print("corr(n_moves, own_loss_median) within player:", np.corrcoef(df.n_moves - df.groupby('player_id').n_moves.transform('mean'), df.own_loss_median - df.groupby('player_id').own_loss_median.transform('mean'))[0, 1].round(3))
# final score lead proxy: mean score at the last scored positions from target's view
sc = pd.DataFrame(z["score"], index=z["gid"]).loc[df.index]
print("score array sample row:", np.round(sc.iloc[0].values[:10], 1), "...", np.round(sc.iloc[0].values[-10:], 1))
print("turns sample:", z["turns"][0][:10], "...", z["turns"][0][-10:])
