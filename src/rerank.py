"""③ Reranking 단계: MMR 로 장르 다양성을 보정.

MMR(item) = λ·relevance − (1−λ)·max_sim(item, 이미 선택된 것)
λ=1.0 이면 순수 정확도(랭킹 그대로), λ를 낮추면 다양성↑·정확도 약간↓ 트레이드오프.
"""
import pickle

import numpy as np

from src import config as C
from src import metrics as M


def _cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if na and nb else 0.0


def mmr(ranked, genre_vec, k, lam, pool=50):
    cands = ranked[:pool]
    rel = {it: 1.0 / (pos + 1) for pos, it in enumerate(cands)}  # 위치 기반 관련도
    selected = []
    while len(selected) < k and cands:
        best, best_score = None, -1e9
        for it in cands:
            div = max((_cos(genre_vec[it], genre_vec[s]) for s in selected), default=0.0)
            score = lam * rel[it] - (1 - lam) * div
            if score > best_score:
                best, best_score = it, score
        selected.append(best)
        cands.remove(best)
    return selected


def run():
    with open(C.ART / "data.pkl", "rb") as f:
        d = pickle.load(f)
    with open(C.ART / "ranked_test.pkl", "rb") as f:
        ranked = pickle.load(f)
    gvec = {i: d["item_genres"][i] for i in range(d["n_items"])}

    print(f"{'lambda':>8} {'Recall@10':>10} {'NDCG@10':>9} {'Diversity':>10}")
    for lam in (1.0, 0.8, 0.6):
        recs = {u: mmr(list(r), gvec, C.TOPK, lam) for u, r in ranked.items()}
        rr = M.mean_metric(M.recall_at_k, recs, d["test_pos"], C.TOPK)
        nn = M.mean_metric(M.ndcg_at_k, recs, d["test_pos"], C.TOPK)
        div = float(np.mean([M.intra_list_diversity(r, gvec, C.TOPK)
                             for r in recs.values()]))
        print(f"{lam:>8.1f} {rr:>10.4f} {nn:>9.4f} {div:>10.4f}")


if __name__ == "__main__":
    run()
