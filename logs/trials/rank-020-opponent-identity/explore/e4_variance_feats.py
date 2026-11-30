"""E4: same decomposition for the hand-made per-game features (engine, engine8, humanSL) and for
linear combinations (LDA-like direction fitted on calib, evaluated on dev)."""
import numpy as np, pandas as pd
D = r"C:\Users\ttsh1\code\ai-cup\aicup2026-go\Task2_Project\data"
LV = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
tg = pd.read_csv(D + r"\train_games.csv", usecols=["gid", "level", "player_id", "color"]).set_index("gid")
tg["y"] = tg["level"].map({l: i for i, l in enumerate(LV)})


def decomp(df):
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
    return slope, np.mean(vb_l), np.mean(vw_l)


def show(name, s, gids):
    s = pd.Series(np.asarray(s), index=gids).dropna()
    df = tg.loc[s.index].assign(e=s.values)
    slope, vb, vw = decomp(df)
    a = abs(slope)
    dp = lambda n: a / np.sqrt(vb + vw / n)
    print(f"{name:34s} {len(s):6d} slope {slope:+.4f} sdB {np.sqrt(vb)/a:5.2f} sdW {np.sqrt(vw)/a:5.2f} (levels) | d'5 {dp(5):.2f} d'12 {dp(12.5):.2f} d'20 {dp(20):.2f} d'inf {a/np.sqrt(vb) if vb>0 else np.inf:.2f}")


for src, path, cpath in [("engine", r"\engine\engine_dev.npz", r"\engine\engine_calib.npz"),
                         ("engine8", r"\engine8\engine8_dev.npz", r"\engine8\engine8_calib.npz"),
                         ("humansl", r"\humansl\humansl_dev.npz", r"\humansl\humansl_calib.npz")]:
    z = np.load(D + path, allow_pickle=True); c = np.load(D + cpath, allow_pickle=True)
    print(f"\n== {src}: keys", {k: z[k].shape for k in z.files})
    names = [str(x) for x in z["feat_names"]] if "feat_names" in z.files else [f"f{i}" for i in range(z["feat"].shape[1])]
    F = z["feat"].astype(float); g = z["gid"]
    ok = np.isfinite(F).all(1)
    for j, nme in enumerate(names):
        show(f"{src}.{nme}", F[ok, j], g[ok])
    # linear direction fitted on calib (ridge on level index), evaluated on dev
    Fc = c["feat"].astype(float); gc = c["gid"]; okc = np.isfinite(Fc).all(1)
    yc = tg.loc[gc[okc], "y"].to_numpy().astype(float)
    mu, sd = Fc[okc].mean(0), Fc[okc].std(0) + 1e-9
    Xc = (Fc[okc] - mu) / sd
    w = np.linalg.solve(Xc.T @ Xc + 10 * np.eye(Xc.shape[1]), Xc.T @ (yc - yc.mean()))
    show(f"{src}  ridge(all feats) calib->dev", ((F[ok] - mu) / sd) @ w, g[ok])
    half = Xc.shape[1] // 2
