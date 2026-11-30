import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
iv = [l.strip() for l in open(R+"data/preds/cnn_v2/run/ival_players.txt") if l.strip()]
p = pd.read_csv(R+"data/players_v2.csv", dtype={"player_id": str}); part = oppid.split_players(); p["part"] = p.player_id.map(part)
g = pd.read_csv(R+"data/train_games.csv", usecols=["gid","player_id","color"], dtype={"player_id": str})
hd = pd.read_csv(R+"data/train_hd.csv"); g = g.merge(hd, on="gid"); g = g[g.hd <= 1]
c = g.groupby(["player_id","color"]).size().unstack(fill_value=0)
p["mx"] = np.maximum(c["B"], c["W"]).reindex(p.player_id).fillna(0).values
p["b"] = pd.cut(p.mx, [0,5,10,15,20,40,80,5000], right=False)
q = p[p.player_id.isin(iv)]
print(len(iv), len(set(iv)), "found", len(q)); print(q.part.value_counts().to_dict()); print(q.split.value_counts().to_dict())
print(pd.crosstab(q.b, q.level)[LV].to_string()); print(q.b.value_counts().sort_index().to_string())
tr = np.load(R+"data/preds/cnn_v2/run/train_gids.npy"); gg = pd.read_csv(R+"data/train_games.csv", usecols=["gid","player_id"], dtype={"player_id": str})
trp = set(gg.player_id.values[tr]); print("ival players in cnn training:", len(trp & set(iv)), "| calib in training:", len(trp & set(p[p.part=='calib'].player_id)))
tr2 = np.load(R+"data/preds/cnn_v2b/run/train_gids.npy"); print("v2b same train gids:", len(tr2), len(tr), (np.sort(tr2) == np.sort(tr)).all() if len(tr2)==len(tr) else False)
