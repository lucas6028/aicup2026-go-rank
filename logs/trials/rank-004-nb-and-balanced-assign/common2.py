"""Shared loaders for the Task 2 NB experiments (scratch, read-only on repo data)."""
import csv, os, sys
import numpy as np
import pandas as pd

TEAM = r"C:\Users\ttsh1\code\ai-cup\aicup2026-go"
T1 = os.path.join(TEAM, "Task1_Project")
sys.path.insert(0, os.path.join(T1, "src"))
from sgf_utils import parse_sgf, SYM_TABLE  # noqa: E402

RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
R2I = {r: i for i, r in enumerate(RANKS)}
SYM = np.array(SYM_TABLE, dtype=np.int16)  # 8 x 362
csv.field_size_limit(10**8)


def load_index():
    return pd.read_csv(os.path.join(T1, "data", "index.csv"))


def load_moves():
    return np.memmap(os.path.join(T1, "data", "moves.bin"), dtype=np.int16, mode="r")


def load_tests():
    """-> list of (qid, color, [moves arrays], [hd flags])"""
    out = []
    for split in ("public", "private"):
        p = os.path.join(TEAM, "Go_Dataset", "task2_tests", f"rank_prediction_test_{split}.csv")
        for r in csv.DictReader(open(p, newline="", encoding="utf-8")):
            n = int(r["num_games"])
            games, hd, cols = [], [], set()
            for i in range(1, n + 1):
                s = r[f"sgf_{i}"]
                pts, colors, info = parse_sgf(s)
                assert colors[0] == "B" and info["alternating"], r["question_id"]
                games.append(np.array(pts, dtype=np.int16))
                hd.append("HD[1]" in s)
                cols.add(r[f"color_{i}"])
            assert len(cols) == 1
            out.append((r["question_id"], cols.pop(), games, hd))
    return out


def task2_score(pred, truth):
    pred, truth = np.asarray(pred), np.asarray(truth)
    d = np.abs(pred - truth)
    return float(np.where(d == 0, 1.0, np.where(d == 1, np.exp(-1), 0.0)).mean())
