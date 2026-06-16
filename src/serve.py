"""FastAPI 서빙: user_id → Retrieval → Ranking → Reranking → Top-N 추천 (제목 반환).

실행:  uvicorn src.serve:app --reload
호출:  GET /recommend/{user_id}?k=10&lam=0.8
"""
import pickle

import faiss
import lightgbm as lgb
import numpy as np
from fastapi import FastAPI, HTTPException

from src import config as C
from src.ranking import FEATURE_NAMES, build_features
from src.rerank import mmr

app = FastAPI(title="MovieLens RecSys")

with open(C.ART / "data.pkl", "rb") as f:
    D = pickle.load(f)
USER_VECS = np.load(C.ART / "user_vecs.npy")
ITEM_VECS = np.load(C.ART / "item_vecs.npy")
PREF = np.load(C.ART / "user_pref.npy")
RANKER = lgb.Booster(model_file=str(C.ART / "ranker.txt"))
INDEX = faiss.IndexFlatIP(ITEM_VECS.shape[1])
INDEX.add(ITEM_VECS)
GVEC = {i: D["item_genres"][i] for i in range(D["n_items"])}


def recommend(user_id: int, k: int = C.TOPK, lam: float = 0.8):
    if user_id not in D["umap"]:
        raise HTTPException(404, f"user_id {user_id} not in train (cold-start 미지원)")
    u = D["umap"][user_id]
    # ① Retrieval
    _, idx = INDEX.search(USER_VECS[u:u + 1], C.RETRIEVE_N + 300)
    seen = D["train_pos_by_user"].get(u, set())
    cands = [int(i) for i in idx[0] if int(i) not in seen][:C.RETRIEVE_N]
    # ② Ranking
    feats = build_features(D, USER_VECS, ITEM_VECS, PREF, u, cands)
    order = np.argsort(-RANKER.predict(feats))
    ranked = [cands[i] for i in order]
    # ③ Reranking
    final = mmr(list(ranked), GVEC, k, lam)
    return [{"movie_idx": i, "title": D["titles"].get(i, "?")} for i in final]


@app.get("/recommend/{user_id}")
def recommend_api(user_id: int, k: int = C.TOPK, lam: float = 0.8):
    return {"user_id": user_id, "recommendations": recommend(user_id, k, lam)}


@app.get("/health")
def health():
    return {"status": "ok", "users": D["n_users"], "items": D["n_items"]}
