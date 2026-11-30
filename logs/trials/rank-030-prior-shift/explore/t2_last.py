import numpy as np, pandas as pd
R = r"C:/Users/ttsh1/code/ai-cup/aicup2026-go/Task2_Project/"
g = pd.read_csv(R+"data/train_games.csv", usecols=["gid","level","player_id","color","n_moves"])
hd = pd.read_csv(R+"data/train_hd.csv"); g = g.merge(hd, on="gid")
g["last"] = ((g.n_moves % 2 == 1) == (g.color == "B")).astype(float)
g["hdc"] = g.hd.clip(0,2)
print("TRAIN last share by color x hd (games)")
print(g.pivot_table(index="color", columns="hdc", values="last", aggfunc=["mean","size"]).round(3).to_string())
LV = ["D","C","B","A","1D","2D","3D","4D","5D","6D"]
print("TRAIN hd1 share & black-in-hd1 share by level")
x = g.groupby("level").apply(lambda d: pd.Series({"hd1":(d.hd==1).mean(),"hd2+":(d.hd>=2).mean(),"B|hd1":(d[d.hd==1].color=="B").mean(),"B|hd0":(d[d.hd==0].color=="B").mean(),"last":d["last"].mean(), "lastB_hd0":d[(d.hd==0)&(d.color=="B")]["last"].mean(),"lastW_hd0":d[(d.hd==0)&(d.color=="W")]["last"].mean(),"lastB_hd1":d[(d.hd==1)&(d.color=="B")]["last"].mean(),"lastW_hd1":d[(d.hd==1)&(d.color=="W")]["last"].mean()})).loc[LV]
print(x.round(3).to_string())
tg = pd.read_csv(R+"data/test_games.csv", usecols=["gid","question_id","test_split","num_games","color","n_moves","hd"])
tg["last"] = ((tg.n_moves % 2 == 1) == (tg.color == "B")).astype(float)
print("TEST last share by n x color x hd")
print(tg.pivot_table(index=["num_games","color"], columns="hd", values="last", aggfunc=["mean","size"]).round(3).to_string())
print(tg.pivot_table(index=["color"], columns="hd", values="last", aggfunc=["mean","size"]).round(3).to_string())
# per question: count of hd1 games distribution vs binomial
q = tg.groupby("question_id").agg(n=("num_games","first"), c=("color","first"), h=("hd","sum"), l=("last","sum"))
for n in (5,10,15,20):
    d = q[q.n==n]
    print(n, "hd1 count hist", np.bincount(d.h, minlength=n+1).tolist())
    print(n, "last count hist", np.bincount(d.l.astype(int), minlength=n+1).tolist())
