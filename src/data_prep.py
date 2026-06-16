"""MovieLens-1M 로드 → 전역 시간분할(train/valid/test) → 피처 생성 → artifacts 저장.

워밍스타트 평가: id 매핑은 train 구간에만 등장한 user/item 기준으로 만든다.
valid/test 의 미등장 user/item 상호작용은 제외한다(콜드스타트는 범위 밖).
"""
import pickle
import re

import numpy as np
import pandas as pd

from src import config as C

GENRES = [
    "Action", "Adventure", "Animation", "Children's", "Comedy", "Crime",
    "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical",
    "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
]
GENRE_IDX = {g: i for i, g in enumerate(GENRES)}
AGE_BUCKETS = [1, 18, 25, 35, 45, 50, 56]  # ML-1M 고정 버킷
AGE_IDX = {a: i for i, a in enumerate(AGE_BUCKETS)}


def load_raw():
    rd = dict(sep="::", engine="python", encoding="latin-1")
    ratings = pd.read_csv(C.DATA_DIR / "ratings.dat",
                          names=["userId", "movieId", "rating", "ts"], **rd)
    users = pd.read_csv(C.DATA_DIR / "users.dat",
                        names=["userId", "gender", "age", "occupation", "zip"], **rd)
    movies = pd.read_csv(C.DATA_DIR / "movies.dat",
                         names=["movieId", "title", "genres"], **rd)
    return ratings, users, movies


def _pos_by_user(df, umap, imap):
    out = {}
    pos = df[df.rating >= C.POS_THRESHOLD]
    for u, m in zip(pos.userId.values, pos.movieId.values):
        if u in umap and m in imap:
            out.setdefault(umap[u], set()).add(imap[m])
    return out


def build():
    ratings, users, movies = load_raw()
    ratings = ratings.sort_values("ts").reset_index(drop=True)

    t_train = ratings.ts.quantile(C.TRAIN_Q)
    t_valid = ratings.ts.quantile(C.VALID_Q)
    train = ratings[ratings.ts <= t_train]
    valid = ratings[(ratings.ts > t_train) & (ratings.ts <= t_valid)]
    test = ratings[ratings.ts > t_valid]

    # train 구간 등장 user/item 으로만 인덱스 매핑 (워밍스타트)
    umap = {u: i for i, u in enumerate(sorted(train.userId.unique()))}
    imap = {m: i for i, m in enumerate(sorted(train.movieId.unique()))}
    n_users, n_items = len(umap), len(imap)

    # train positives (BPR 학습용)
    tp = train[train.rating >= C.POS_THRESHOLD]
    train_pos = np.array(
        [(umap[u], imap[m]) for u, m in zip(tp.userId.values, tp.movieId.values)],
        dtype=np.int64,
    )
    train_pos_by_user = {}
    for u, i in train_pos:
        train_pos_by_user.setdefault(int(u), set()).add(int(i))

    valid_pos = _pos_by_user(valid, umap, imap)
    test_pos = _pos_by_user(test, umap, imap)

    # ---- 유저 피처 ----
    users_idx = users[users.userId.isin(umap)].copy()
    user_gender = np.zeros(n_users, dtype=np.float32)
    user_age = np.zeros(n_users, dtype=np.int64)
    user_occ = np.zeros(n_users, dtype=np.int64)
    for _, r in users_idx.iterrows():
        ui = umap[r.userId]
        user_gender[ui] = 1.0 if r.gender == "M" else 0.0
        user_age[ui] = AGE_IDX.get(int(r.age), 0)
        user_occ[ui] = int(r.occupation)

    # ---- 아이템 피처 ----
    item_genres = np.zeros((n_items, len(GENRES)), dtype=np.float32)
    item_year = np.zeros(n_items, dtype=np.float32)
    movies_idx = movies[movies.movieId.isin(imap)]
    for _, r in movies_idx.iterrows():
        ii = imap[r.movieId]
        for g in str(r.genres).split("|"):
            if g in GENRE_IDX:
                item_genres[ii, GENRE_IDX[g]] = 1.0
        m = re.search(r"\((\d{4})\)", str(r.title))
        item_year[ii] = (int(m.group(1)) - 1900) / 100.0 if m else 0.7

    # 인기도/평균평점 (train 기준)
    pop = np.zeros(n_items, dtype=np.float32)
    avg_rating = np.zeros(n_items, dtype=np.float32)
    g = train.groupby("movieId")
    for m, cnt in g.size().items():
        if m in imap:
            pop[imap[m]] = cnt
    for m, mean in g.rating.mean().items():
        if m in imap:
            avg_rating[imap[m]] = mean
    pop_norm = pop / (pop.max() + 1e-9)

    titles = {imap[r.movieId]: r.title for _, r in movies_idx.iterrows()}

    bundle = dict(
        n_users=n_users, n_items=n_items,
        umap=umap, imap=imap,
        train_pos=train_pos, train_pos_by_user=train_pos_by_user,
        valid_pos=valid_pos, test_pos=test_pos,
        user_gender=user_gender, user_age=user_age, user_occ=user_occ,
        n_age=len(AGE_BUCKETS), n_occ=int(users.occupation.max()) + 1,
        item_genres=item_genres, item_year=item_year,
        pop=pop, pop_norm=pop_norm, avg_rating=avg_rating,
        titles=titles,
    )
    with open(C.ART / "data.pkl", "wb") as f:
        pickle.dump(bundle, f)

    print(f"users={n_users}  items={n_items}")
    print(f"train_pos pairs={len(train_pos)}")
    print(f"valid users(eval)={len(valid_pos)}  test users(eval)={len(test_pos)}")
    print("saved -> artifacts/data.pkl")
    return bundle


if __name__ == "__main__":
    build()
