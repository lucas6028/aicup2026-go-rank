import numpy as np, pandas as pd
R = r"C:/Users/ttsh1/code/ai-cup/aicup2026-go/Task2_Project/"
g = pd.read_csv(R+"data/train_games.csv", usecols=["gid","level","row","player_id","game_id","color","n_moves"])
hd = pd.read_csv(R+"data/train_hd.csv"); g = g.merge(hd, on="gid")
for lv, d in g.groupby("level", sort=False):
    d = d.sort_values("row")
    pid = d.player_id.values; col = (d.color.values == "B").astype(int)
    same = (pid[1:] == pid[:-1]).mean()
    cnt = d.player_id.value_counts().values; chance = ((cnt/len(d))**2).sum()
    # lag-k same player
    lags = [ (pid[k:] == pid[:-k]).mean() for k in (1,2,3,5,10,100)]
    colrun = (col[1:] == col[:-1]).mean()
    nm = d.n_moves.values.astype(float); ac = np.corrcoef(nm[1:], nm[:-1])[0,1]
    h = d.hd.values; hac = np.corrcoef(h[1:]==1, h[:-1]==1)[0,1]
    # first index of each player vs count: are players' rows spread uniformly? KS-like: mean normalized position std
    pos = d.groupby("player_id").row.agg(["mean","std","size"])
    big = pos[pos["size"]>=50]
    print(lv, "same-player adj %.5f chance %.5f | lags %s | colour same-adj %.3f | n_moves ac %.4f | hd1 ac %.4f | big players: mean pos sd %.0f (uniform expects %.0f), within sd mean %.0f (uniform 28868)" % (same, chance, np.round(lags,5).tolist(), colrun, ac, hac, big["mean"].std(), 28868/np.sqrt(big["size"]).mean() if len(big) else 0, big["std"].mean()))
    assert (d.game_id.str[2:].astype(int).values == d.row.values + 1).all()
