import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
p = pd.read_csv(R+"data/players_v2.csv", dtype={"player_id": str})
part = oppid.split_players()
p["part"] = p.player_id.map(part)
g = pd.read_csv(R+"data/train_games.csv", usecols=["gid","player_id","color"], dtype={"player_id": str})
hd = pd.read_csv(R+"data/train_hd.csv"); g = g.merge(hd, on="gid"); g = g[g.hd <= 1]
c = g.groupby(["player_id","color"]).size().unstack(fill_value=0)
p["mx"] = np.maximum(c["B"], c["W"]).reindex(p.player_id).fillna(0).values
p["b"] = pd.cut(p.mx, [0,5,10,15,20,40,80,5000], right=False)
print(pd.crosstab(p.part, p.b).to_string())
print(pd.crosstab(p.part, p.level)[LV].to_string())
print(pd.crosstab([p.part, p.b], p.level)[LV].loc[["calib","dev","holdout"]].to_string())
pools = pd.read_csv(R+"data/pools_v2.csv", dtype={"player_id": str})
print(pools.groupby("split").agg(n=("n_full","size"), full_med=("n_full","median"), full_min=("n_full","min"), core_min=("n_core","min"), nq_mean=("n_q","mean")).to_string())
print(pools.groupby("split").n_q.value_counts().unstack(fill_value=0).to_string())
