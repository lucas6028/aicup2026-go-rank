"""E3: variance decomposition of per-game expected level: between-player (within level) vs within-player.
Tells what limits each view at n games: d'(n) = slope / sqrt(Vb + Vw/n)."""
import numpy as np, pandas as pd
D = r"C:\Users\ttsh1\code\ai-cup\aicup2026-go\Task2_Project\data"
LV = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
tg = pd.read_csv(D + r"\train_games.csv", usecols=["gid", "level", "player_id", "color"]).set_index("gid")
tg["y"] = tg["level"].map({l: i for i, l in enumerate(LV)})

def E(l):
    p = np.exp(l - l.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    return p @ np.arange(10)

def load(path):
    z = np.load(path, allow_pickle=True)
    return pd.Series(E(z["logp"]), index=z["gid"])

srcs = {
    "cnn_v2": r"\preds\cnn_v2\cnn_v2_dev.npz",
    "cnn_v2b": r"\preds\cnn_v2b\cnn_v2b_dev.npz",
    "permove own": r"\preds\permove\permove_dev.npz",
    "permove opp": r"\preds\permove\permove_opp_dev.npz",
    "permove_pc own": r"\preds\permove\permove_pc_dev.npz",
    "permove_pc opp": r"\preds\permove\permove_pc_opp_dev.npz",
}
z = np.load(D + srcs["cnn_v2"], allow_pickle=True); print("cnn keys", {k: z[k].shape for k in z.files})
opp_g = np.load(D + srcs["permove opp"], allow_pickle=True)["gid"]
ser = {k: load(D + v) for k, v in srcs.items()}
# combined own+opp per-game mean for permove
ser["permove own+opp"] = (ser["permove own"].reindex(opp_g) + ser["permove opp"].reindex(opp_g)) / 2
ser["cnn+pm own+pm opp"] = (ser["cnn_v2"].reindex(opp_g) + ser["permove own"].reindex(opp_g) + ser["permove opp"].reindex(opp_g)) / 3
print(f"{'source':20s} games  slope  Vb(player) Vw(game)  d'(n=5) d'(10) d'(20) d'(inf)  Vb/(Vb+Vw/12.5)")
for k, s in ser.items():
    s = s.reindex(opp_g).dropna()
    df = tg.loc[s.index].assign(e=s.values)
    # slope of level means on level index
    lm = df.groupby("y")["e"].mean()
    slope = np.polyfit(lm.index, lm.values, 1)[0]
    vb_l, vw_l = [], []
    for y, d in df.groupby("y"):
        g = d.groupby("player_id")["e"]
        n_i = g.size(); m_i = g.mean(); k_ = len(n_i); N = n_i.sum()
        msw = ((d["e"] - d["player_id"].map(m_i)) ** 2).sum() / (N - k_)
        msb = (n_i * (m_i - d["e"].mean()) ** 2).sum() / (k_ - 1)
        n0 = (N - (n_i ** 2).sum() / N) / (k_ - 1)
        vb_l.append(max((msb - msw) / n0, 0)); vw_l.append(msw)
    vb, vw = np.mean(vb_l), np.mean(vw_l)
    dp = lambda n: slope / np.sqrt(vb + vw / n)
    print(f"{k:20s} {len(s):5d}  {slope:.3f}  {vb:.4f}     {vw:.4f}    {dp(5):.2f}    {dp(10):.2f}   {dp(20):.2f}   {slope/np.sqrt(vb):.2f}     {vb/(vb+vw/12.5):.2f}")
