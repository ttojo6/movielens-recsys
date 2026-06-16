"""② Ranking 단계: Retrieval 후보에 피처를 붙여 LightGBM(LambdaRank)으로 정밀 재순위.

누수 방지: valid 구간 후보+라벨로 랭커를 '학습', test 구간에서 '평가'.
피처: Two-Tower 점수, 인기도, 평균평점, 연도, 유저 활동량, 장르 친화도, retrieval 순위.
"""
import pickle
import warnings

import lightgbm as lgb
import numpy as np

warnings.filterwarnings("ignore", category=UserWarning)  # LGBM feature-name 경고 억제

from src import config as C
from src import metrics as M

FEATURE_NAMES = [
    "tt_score", "pop_norm", "avg_rating", "year",
    "user_n_pos", "genre_affinity", "retrieval_rank",
]


def _load():
    with open(C.ART / "data.pkl", "rb") as f:
        d = pickle.load(f)
    user_vecs = np.load(C.ART / "user_vecs.npy")
    item_vecs = np.load(C.ART / "item_vecs.npy")
    return d, user_vecs, item_vecs


def user_genre_pref(d):
    pref = np.zeros((d["n_users"], d["item_genres"].shape[1]), dtype=np.float32)
    for u, items in d["train_pos_by_user"].items():
        if items:
            pref[u] = d["item_genres"][list(items)].mean(0)
    return pref


def build_features(d, user_vecs, item_vecs, pref, u, cands):
    c = np.asarray(cands)
    tt = item_vecs[c] @ user_vecs[u]
    feats = np.column_stack([
        tt,
        d["pop_norm"][c],
        d["avg_rating"][c],
        d["item_year"][c],
        np.full(len(c), len(d["train_pos_by_user"].get(u, ())), dtype=np.float32),
        d["item_genres"][c] @ pref[u],
        np.arange(len(c), dtype=np.float32),
    ])
    return feats


def make_dataset(d, user_vecs, item_vecs, pref, cand_map, pos_map, only_with_pos):
    X, y, groups = [], [], []
    for u, cands in cand_map.items():
        rel = pos_map.get(u, set())
        labels = np.array([1 if i in rel else 0 for i in cands])
        if only_with_pos and labels.sum() == 0:
            continue
        X.append(build_features(d, user_vecs, item_vecs, pref, u, cands))
        y.append(labels)
        groups.append(len(cands))
    return np.vstack(X), np.concatenate(y), groups


def evaluate(scored_recs, relevant, tag):
    recs = {u: r[:C.TOPK] for u, r in scored_recs.items()}
    rr = M.mean_metric(M.recall_at_k, recs, relevant, C.TOPK)
    nn = M.mean_metric(M.ndcg_at_k, recs, relevant, C.TOPK)
    print(f"[{tag}] Recall@{C.TOPK}={rr:.4f}  NDCG@{C.TOPK}={nn:.4f}")
    return rr, nn


if __name__ == "__main__":
    d, user_vecs, item_vecs = _load()
    pref = user_genre_pref(d)
    with open(C.ART / "candidates_valid.pkl", "rb") as f:
        cand_valid = pickle.load(f)
    with open(C.ART / "candidates_test.pkl", "rb") as f:
        cand_test = pickle.load(f)

    print("building ranker training set (valid)...")
    Xtr, ytr, gtr = make_dataset(d, user_vecs, item_vecs, pref,
                                 cand_valid, d["valid_pos"], only_with_pos=True)
    print(f"  train rows={len(ytr)}  groups={len(gtr)}  positives={int(ytr.sum())}")

    ranker = lgb.LGBMRanker(
        objective="lambdarank", metric="ndcg", n_estimators=300,
        learning_rate=0.05, num_leaves=31, min_child_samples=50,
        importance_type="gain", random_state=C.SEED, verbose=-1,
    )
    ranker.fit(Xtr, ytr, group=gtr)

    # test 평가: 후보를 랭커 점수로 재정렬
    scored = {}
    for u, cands in cand_test.items():
        f = build_features(d, user_vecs, item_vecs, pref, u, cands)
        order = np.argsort(-ranker.predict(f))
        scored[u] = [cands[i] for i in order]

    print("\n=== Ranking 단계 결과 (TEST) ===")
    evaluate(scored, d["test_pos"], "TEST two-tower+LightGBM")

    print("\nfeature importance (gain):")
    for name, imp in sorted(zip(FEATURE_NAMES, ranker.feature_importances_),
                            key=lambda x: -x[1]):
        print(f"  {name:16s} {imp:.0f}")

    ranker.booster_.save_model(str(C.ART / "ranker.txt"))
    np.save(C.ART / "user_pref.npy", pref)
    with open(C.ART / "ranked_test.pkl", "wb") as f:
        pickle.dump(scored, f)
    print("saved ranking artifacts.")
