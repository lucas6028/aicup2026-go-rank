import numpy as np, pandas as pd
R = r"C:/Users/ttsh1/code/ai-cup/aicup2026-go/Task2_Project/"
g = pd.read_csv(R+"data/train_games.csv", usecols=["gid","level","player_id","color","n_moves"])
hd = pd.read_csv(R+"data/train_hd.csv"); g = g.merge(hd, on="gid")
g["last"] = ((g.n_moves % 2 == 1) == (g.color == "B")).astype(float)
g["hd1"] = (g.hd == 1).astype(float); g["hd2"] = (g.hd >= 2).astype(float)
g["isB"] = (g.color=="B").astype(float)
LV = ["D","C","B","A","1D","2D","3D","4D","5D","6D"]
p = g.groupby("player_id").agg(level=("level","first"), n=("gid","size"), last=("last","mean"), hd1=("hd1","mean"), hd2=("hd2","mean"), isB=("isB","mean"), nm=("n_moves","mean")).reset_index()
print("players", len(p), "hd dist", g.hd.value_counts().to_dict())
bins = [0,5,10,15,20,30,40,80,160,400,5000]
p["b"] = pd.cut(p.n, bins, right=False)
t = p.groupby("b", observed=True).agg(players=("n","size"), games=("n","sum"), last=("last","mean"), last_sd=("last","std"), hd1=("hd1","mean"), hd2=("hd2","mean"), isB=("isB","mean"), nm=("nm","mean"))
print(t.round(3).to_string())
# level mix per bin
ct = pd.crosstab(p.b, p.level)[LV]
print(ct.to_string())
# single-colour? share of players whose all games are one colour, by bin
p["mono"] = ((p.isB==0)|(p.isB==1))
print(p.groupby("b", observed=True).mono.mean().round(3).to_string())
# histogram of n for small
print(np.bincount(p.n.clip(0,60))[:61].tolist())
# test
tg = pd.read_csv(R+"data/test_games.csv", usecols=["gid","question_id","test_split","num_games","color","n_moves","hd"])
tg["last"] = ((tg.n_moves % 2 == 1) == (tg.color == "B")).astype(float)
tg["hd1"] = (tg.hd==1).astype(float); tg["isB"]=(tg.color=="B").astype(float)
q = tg.groupby("question_id").agg(n=("num_games","first"), split=("test_split","first"), last=("last","mean"), hd1=("hd1","mean"), isB=("isB","mean"), nm=("n_moves","mean")).reset_index()
print(q.groupby("n").agg(q=("n","size"), last=("last","mean"), last_sd=("last","std"), hd1=("hd1","mean"), isB=("isB","mean"), nm=("nm","mean")).round(3).to_string())
# expected binomial sd of last share for n games: sqrt(.25/n)
for n in (5,10,15,20): print(n, "binomial sd", round((.25/n)**.5,3))
