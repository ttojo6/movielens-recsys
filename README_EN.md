# MovieLens Two-Stage Recommender (Retrieval → Ranking → Reranking)

> A two-stage recommendation pipeline: **PyTorch Two-Tower** candidate generation +
> **LightGBM (LambdaRank)** re-ranking + **MMR** diversity reranking. Evaluated with a
> **leakage-free global temporal split (train→valid→test)**, served via **FastAPI**.

MovieLens-1M · Python 3.13 · PyTorch / FAISS / LightGBM / FastAPI

---

## 1. Problem

> "Out of thousands of candidate movies, which **10 fit this user right now**?"

Scoring every item precisely is wasteful, so — like a real service — the system is split into
two stages: a fast **Retrieval** step narrows the pool, a heavier **Ranking** step sorts precisely,
and a **Reranking** step adjusts for user experience (diversity).

Core hypothesis: *recommendation quality comes less from a single fancy model and more from good
features and a trustworthy evaluation setup.*

## 2. Architecture

```
[3,662 movies]
   │  ① Retrieval  — Two-Tower (PyTorch) embeddings + FAISS inner-product search
   ▼     200 candidates / user
[200 candidates]
   │  ② Ranking    — 7 features + LightGBM LambdaRank
   ▼     sorted by score
[Top-N]
   │  ③ Reranking  — MMR (genre diversity)
   ▼
[Final Top-10]  →  FastAPI serving
```

## 3. Data & Evaluation (leakage-free)

- **Data:** MovieLens-1M (1M ratings). Uses user demographics + movie genres.
- **Global temporal split:** oldest 80% = `train`, next 10% = `valid`, last 10% = `test` —
  mimics predicting the future from the past (random splits leak future info).
- **Warm-start:** id maps built from `train` users/items only.
- **No leakage:** Two-Tower trained on `train`, LightGBM ranker on `valid` candidates/labels,
  final metrics on `test` only.
- **Positive:** rating ≥ 4. Items already seen in train are excluded from recommendations.
- **Metrics:** Recall@10, NDCG@10, Intra-List Diversity.

> After processing: 5,400 users · 3,662 items · 463,021 train-positive pairs · 992 test users.

## 4. Results — stage-by-stage gains

| Model | Recall@10 | NDCG@10 |
|---|---|---|
| Popularity (baseline) | 0.0374 | 0.1514 |
| ① Two-Tower retrieval | 0.0488 | 0.1592 |
| ② + LightGBM ranking | **0.0625** | **0.1737** |

→ **+67% Recall@10, +15% NDCG@10** vs baseline; monotonic improvement per stage.

**LightGBM feature importance (gain):** `year` > `genre_affinity` > `retrieval_rank` >
`user_n_pos` > `tt_score` > `pop_norm` > `avg_rating`.

### ③ Reranking — accuracy vs diversity trade-off

| λ (relevance weight) | Recall@10 | NDCG@10 | Diversity |
|---|---|---|---|
| 1.0 | 0.0625 | 0.1737 | 0.716 |
| 0.8 | 0.0608 | 0.1684 | 0.804 |
| 0.6 | 0.0556 | 0.1596 | 0.831 |

→ At λ=0.8, **~3% accuracy cost buys +12% diversity** — a tunable knob per business goal.

## 5. Trade-offs & rationale

- **Two-Tower alone wasn't enough** (Recall@10 0.0488); adding content/context features via
  LightGBM raised it to 0.0625 — confirming the value of separating candidate generation from
  precise ranking.
- **Low absolute numbers are expected and not hidden:** the strict temporal + warm-start setup is
  much harder than random splits; relative improvement under identical conditions is the honest
  comparison.
- **Negative sampling is uniform** (approximation); hard-negative mining is a clear next step.

## 6. Run

```bash
python -m venv .venv && .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
# place MovieLens-1M under data/ml-1m/
python run_all.py
uvicorn src.serve:app --reload   # GET /recommend/635?k=10&lam=0.8
```

## 7. Limitations & next steps

Offline evaluation on a single machine; **online A/B is designed only** (no real users).
Next: sequence models (e.g., SASRec), hard-negative mining, feature store (Redis) + distributed
training, fairness/popularity-debiasing metrics.
