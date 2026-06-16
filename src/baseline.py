"""Popularity baseline: train 인기도 상위 아이템을 추천(이미 본 것 제외). 비교 기준선."""
import pickle

import numpy as np

from src import config as C
from src import metrics as M


def run():
    with open(C.ART / "data.pkl", "rb") as f:
        d = pickle.load(f)
    rank = list(np.argsort(-d["pop"]))  # 인기도 내림차순 아이템
    recs = {}
    for u in d["test_pos"]:
        seen = d["train_pos_by_user"].get(u, set())
        recs[u] = [i for i in rank if i not in seen][:C.TOPK]
    r = M.mean_metric(M.recall_at_k, recs, d["test_pos"], C.TOPK)
    n = M.mean_metric(M.ndcg_at_k, recs, d["test_pos"], C.TOPK)
    print(f"[TEST popularity] Recall@{C.TOPK}={r:.4f}  NDCG@{C.TOPK}={n:.4f}")
    return r, n


if __name__ == "__main__":
    run()
