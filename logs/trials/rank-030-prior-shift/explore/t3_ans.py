import numpy as np, pandas as pd
R = r"C:/Users/ttsh1/code/ai-cup/aicup2026-go/Task2_Project/"
LV = ["D","C","B","A","1D","2D","3D","4D","5D","6D"]
a = pd.read_csv(R+"logs/submissions/2026-11-15_0747_rank_loo-e2dp.csv")
tg = pd.read_csv(R+"data/test_games.csv", usecols=["question_id","num_games","color","hd","n_moves"])
tg["last"] = ((tg.n_moves % 2 == 1) == (tg.color == "B")).astype(float)
q = tg.groupby("question_id").agg(n=("num_games","first"), c=("color","first"), hd1=("hd","mean"), last=("last","mean")).reset_index()
a = a.merge(q, on="question_id")
a["split"] = a.question_id.str[:3]
print(pd.crosstab(a.n, a.pred_rank)[LV].to_string())
print(pd.crosstab([a.split,a.n], a.pred_rank)[LV].to_string())
a["lv"] = a.pred_rank.map({l:i for i,l in enumerate(LV)})
print(a.groupby("n").agg(lv=("lv","mean"), last=("last","mean"), hd1=("hd1","mean")).round(3))
print(a.groupby("pred_rank").agg(k=("lv","size"), last=("last","mean"), hd1=("hd1","mean")).loc[LV].round(3))
print(a.groupby(["n","pred_rank"]).last.mean().unstack()[LV].round(2).to_string())
