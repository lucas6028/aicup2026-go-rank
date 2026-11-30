"""How many players are entirely inside the rank-001 val split (first 100k of sample(frac=1, random_state=42))?
Mirrors src/rank_logits.py load_val ordering (sorted glob over train_*.csv, concat, sample)."""
import glob, os
import numpy as np
import pandas as pd

TR = r"C:\Users\ttsh1\code\ai-cup\aicup2026-go\Go_Dataset\training"
files = sorted(glob.glob(os.path.join(TR, "train_*.csv")))
parts = [pd.read_csv(f, usecols=["player_id", "rank"]) for f in files]
small = pd.concat(parts, ignore_index=True)
order = small.sample(frac=1.0, random_state=42).index.to_numpy()
is_val = np.zeros(len(small), bool)
is_val[order[:100_000]] = True
small["val"] = is_val
g = small.groupby("player_id")["val"].agg(["sum", "count"])
print("players", len(g), "| players with any val game", int((g["sum"] > 0).sum()))
only_val = g[(g["sum"] == g["count"])]
print("players with ALL games in val:", len(only_val), "| of them with >=5 games:", int((only_val["count"] >= 5).sum()))
print("val games whose player has no training game:", int(only_val["sum"].sum()))
