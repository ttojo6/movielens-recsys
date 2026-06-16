"""추천 오프라인 평가 지표: Recall@K, NDCG@K, Intra-List Diversity."""
import itertools
import numpy as np


def recall_at_k(recommended, relevant, k):
    if not relevant:
        return None
    hits = len(set(recommended[:k]) & relevant)
    return hits / len(relevant)


def ndcg_at_k(recommended, relevant, k):
    if not relevant:
        return None
    dcg = sum(
        1.0 / np.log2(idx + 2)
        for idx, item in enumerate(recommended[:k])
        if item in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def mean_metric(fn, recs_by_user, relevant_by_user, k):
    vals = []
    for u, recs in recs_by_user.items():
        rel = relevant_by_user.get(u)
        v = fn(recs, rel, k) if rel else None
        if v is not None:
            vals.append(v)
    return float(np.mean(vals)) if vals else 0.0


def intra_list_diversity(recommended, genre_vectors, k):
    """추천 리스트 내 장르 다양성 = 1 - 평균 쌍별 코사인 유사도."""
    vecs = [genre_vectors[i] for i in recommended[:k] if i in genre_vectors]
    if len(vecs) < 2:
        return 0.0
    sims = []
    for a, b in itertools.combinations(vecs, 2):
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        sims.append(float(np.dot(a, b) / (na * nb)) if na and nb else 0.0)
    return 1.0 - float(np.mean(sims))
