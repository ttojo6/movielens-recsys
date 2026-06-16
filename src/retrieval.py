"""① Retrieval 단계: Two-Tower 를 BPR 로 학습 → FAISS 로 후보 검색 → Recall/NDCG 평가.

산출물(artifacts):
- two_tower.pt        학습된 모델 가중치
- user_vecs.npy       전체 유저 벡터
- item_vecs.npy       전체 아이템 벡터
- candidates_valid.pkl / candidates_test.pkl  (랭킹 단계 입력)
"""
import pickle

import faiss
import numpy as np
import torch

from src import config as C
from src import metrics as M
from src.two_tower import TwoTower


def _load():
    with open(C.ART / "data.pkl", "rb") as f:
        return pickle.load(f)


def _tensors(d):
    return dict(
        gender=torch.tensor(d["user_gender"]),
        age=torch.tensor(d["user_age"]),
        occ=torch.tensor(d["user_occ"]),
        genres=torch.tensor(d["item_genres"]),
        year=torch.tensor(d["item_year"]),
    )


def train(d, epochs=15, batch=8192, lr=3e-3, seed=C.SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)
    t = _tensors(d)
    model = TwoTower(d["n_users"], d["n_items"], d["n_age"], d["n_occ"],
                     d["item_genres"].shape[1], C.EMB_DIM)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    pos = d["train_pos"]
    all_item = torch.arange(d["n_items"])
    for ep in range(epochs):
        perm = np.random.permutation(len(pos))
        total = 0.0
        for s in range(0, len(pos), batch):
            idx = perm[s:s + batch]
            u = torch.tensor(pos[idx, 0])
            pi = torch.tensor(pos[idx, 1])
            ni = torch.tensor(np.random.randint(0, d["n_items"], size=len(idx)))
            uv = model.user_vec(u, t["gender"][u], t["age"][u], t["occ"][u])
            piv = model.item_vec(pi, t["genres"][pi], t["year"][pi])
            niv = model.item_vec(ni, t["genres"][ni], t["year"][ni])
            loss = model.bpr_loss(uv, piv, niv)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(idx)
        print(f"  epoch {ep + 1:2d}/{epochs}  bpr_loss={total / len(pos):.4f}")

    model.eval()
    with torch.no_grad():
        item_vecs = model.item_vec(all_item, t["genres"], t["year"]).numpy()
        all_u = torch.arange(d["n_users"])
        user_vecs = model.user_vec(all_u, t["gender"], t["age"], t["occ"]).numpy()
    return model, user_vecs.astype("float32"), item_vecs.astype("float32")


def build_index(item_vecs):
    index = faiss.IndexFlatIP(item_vecs.shape[1])
    index.add(item_vecs)
    return index


def candidates(index, user_vecs, users, train_pos_by_user, n=C.RETRIEVE_N):
    """유저별 후보 n개 (학습에서 이미 본 아이템은 제외)."""
    q = user_vecs[np.asarray(users)]
    _, idx = index.search(q, n + 300)
    out = {}
    for row, u in enumerate(users):
        seen = train_pos_by_user.get(u, set())
        out[u] = [int(i) for i in idx[row] if int(i) not in seen][:n]
    return out


def evaluate(cands, relevant, tag):
    recs = {u: c[:C.TOPK] for u, c in cands.items()}
    r = M.mean_metric(M.recall_at_k, recs, relevant, C.TOPK)
    n = M.mean_metric(M.ndcg_at_k, recs, relevant, C.TOPK)
    print(f"[{tag}] Recall@{C.TOPK}={r:.4f}  NDCG@{C.TOPK}={n:.4f}")
    return r, n


if __name__ == "__main__":
    d = _load()
    print("training Two-Tower (BPR)...")
    model, user_vecs, item_vecs = train(d)
    np.save(C.ART / "user_vecs.npy", user_vecs)
    np.save(C.ART / "item_vecs.npy", item_vecs)
    torch.save(model.state_dict(), C.ART / "two_tower.pt")

    index = build_index(item_vecs)
    test_users = list(d["test_pos"].keys())
    valid_users = list(d["valid_pos"].keys())
    cand_test = candidates(index, user_vecs, test_users, d["train_pos_by_user"])
    cand_valid = candidates(index, user_vecs, valid_users, d["train_pos_by_user"])

    print("\n=== Retrieval-only (Two-Tower order) ===")
    evaluate(cand_test, d["test_pos"], "TEST retrieval")

    with open(C.ART / "candidates_valid.pkl", "wb") as f:
        pickle.dump(cand_valid, f)
    with open(C.ART / "candidates_test.pkl", "wb") as f:
        pickle.dump(cand_test, f)
    print("saved retrieval artifacts.")
