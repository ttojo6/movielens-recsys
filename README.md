# MovieLens 2단계 추천 시스템 (Retrieval → Ranking → Reranking)

> PyTorch Two-Tower 후보 생성 + LightGBM(LambdaRank) 정밀 재순위 + MMR 다양성 보정으로 구성한
> **2단계 추천 파이프라인**. 누수 없는 **전역 시간 분할(train→valid→test)** 오프라인 평가로
> 각 단계의 기여를 정량 검증하고, FastAPI 로 서빙까지 구현했다.

MovieLens-1M · Python 3.13 · PyTorch / FAISS / LightGBM / FastAPI

---

## 1. 문제 정의

> "수천 개 후보(영화) 중, **지금 이 유저에게 가장 적합한 10개**는 무엇인가?"

전체 아이템을 한 번에 정밀 채점하는 것은 비효율적이다. 그래서 실제 서비스처럼 **2단계**로 나눴다.
빠른 **Retrieval** 로 후보를 좁히고, 무거운 **Ranking** 으로 정밀 정렬한 뒤, **Reranking** 으로 사용자 경험(다양성)을 보정한다.

핵심 가설: *"추천 품질은 단일 모델의 화려함보다, 좋은 피처와 신뢰할 수 있는 평가 체계에서 나온다."*

---

## 2. 아키텍처

```
[전체 영화 3,662편]
   │  ① Retrieval  — Two-Tower(PyTorch) 임베딩 + FAISS 내적 검색
   ▼     유저당 후보 200개
[후보 200]
   │  ② Ranking    — 피처 7종 + LightGBM LambdaRank
   ▼     점수순 정렬
[Top-N]
   │  ③ Reranking  — MMR(장르 다양성 보정)
   ▼
[최종 Top-10]  →  FastAPI 서빙
```

---

## 3. 데이터 & 평가 방법론 (누수 방지)

- **데이터:** MovieLens-1M (평점 100만, 유저 6,040, 영화 3,900). 유저 인구통계 + 영화 장르 활용.
- **전역 시간 분할:** 오래된 80% = `train`, 다음 10% = `valid`, 마지막 10% = `test`.
  과거로 학습하고 미래를 예측하는 실제 서비스 상황을 모사한다 (랜덤 분할은 미래 정보 누수).
- **워밍스타트:** id 매핑은 `train` 등장 유저/아이템 기준 (콜드스타트는 범위 밖으로 명시).
- **누수 차단:** Two-Tower 는 `train`, LightGBM 랭커는 `valid` 후보·라벨로 학습, 최종 평가는 `test` 에서만.
- **선호 정의:** rating ≥ 4 를 positive. 추천 시 학습에서 이미 본 아이템은 제외.
- **지표:** Recall@10, NDCG@10, Intra-List Diversity.

> 처리 후: 유저 5,400 · 아이템 3,662 · train positive 463,021쌍 · 평가 유저(test) 992명

---

## 4. 결과 — 단계별 성능 향상 ⭐

| 모델 | Recall@10 | NDCG@10 |
|---|---|---|
| Popularity (baseline) | 0.0374 | 0.1514 |
| ① Two-Tower retrieval | 0.0488 | 0.1592 |
| ② + LightGBM ranking | **0.0625** | **0.1737** |

→ baseline 대비 **Recall@10 +67%, NDCG@10 +15%**. 단계를 더할수록 일관되게 개선.

**LightGBM 피처 중요도(gain):** `year` > `genre_affinity` > `retrieval_rank` > `user_n_pos` > `tt_score` > `pop_norm` > `avg_rating`
→ Two-Tower 점수 단독이 아니라, 콘텐츠/맥락 피처가 함께 기여함을 확인.

### ③ Reranking — 정확도 vs 다양성 트레이드오프

| λ (relevance 비중) | Recall@10 | NDCG@10 | Diversity |
|---|---|---|---|
| 1.0 (순수 정확도) | 0.0625 | 0.1737 | 0.716 |
| 0.8 | 0.0608 | 0.1684 | 0.804 |
| 0.6 | 0.0556 | 0.1596 | 0.831 |

→ λ=0.8 에서 **정확도 약 3% 손실로 다양성 +12%** 확보. 서비스 목표에 따라 조절 가능한 손잡이 제공.

---

## 5. 시행착오 & 판단 근거

- **Two-Tower 단독으로는 부족했다.** retrieval-only Recall@10 은 0.0488 로, 인기도보다는 낫지만
  콘텐츠/맥락 피처를 더한 LightGBM 랭킹을 거쳐서야 0.0625 로 올랐다. → "후보 생성"과 "정밀 랭킹"의
  역할 분리가 실제로 유효함을 수치로 확인.
- **절대 수치가 낮은 이유를 숨기지 않았다.** 전역 시간 분할 + 워밍스타트는 랜덤 분할보다 훨씬 박한 설정이라
  Recall 절대값이 낮게 나온다. 대신 **동일 조건에서의 상대 개선**으로 각 단계 기여를 정직하게 비교했다.
- **negative sampling 은 균일 추출로 근사**했다(유저 positive 와의 충돌은 드물어 허용). 향후 hard-negative
  도입이 개선 포인트.

---

## 6. 실행 방법

```bash
python -m venv .venv && .venv\Scripts\activate      # (또는 uv venv)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# MovieLens-1M 을 data/ml-1m/ 에 위치 (ratings.dat, users.dat, movies.dat)
python run_all.py                                    # 전체 파이프라인 실행
uvicorn src.serve:app --reload                       # 서빙
# GET /recommend/635?k=10&lam=0.8
```

---

## 7. 한계 & 다음 단계

- 단일 머신·오프라인 평가까지 구현. **온라인 A/B 테스트는 설계만**(실유저 부재) — interleaving 기반
  오프라인 대용 평가 후, 실서비스에서는 CTR/구매전환을 1차 지표로 A/B 설계.
- 확장 방향: 세션/시퀀스 모델(SASRec 등), hard-negative mining, 피처 스토어(Redis)·분산 학습,
  공정성(인기 편향 완화) 지표 추가.

---

## 8. 구조

```
src/
  config.py      설정값
  data_prep.py   로드·시간분할·피처 생성
  metrics.py     Recall@K · NDCG@K · Diversity
  two_tower.py   PyTorch Two-Tower 모델
  retrieval.py   ① 학습·FAISS 검색·평가
  ranking.py     ② LightGBM LambdaRank
  rerank.py      ③ MMR 다양성
  serve.py       FastAPI 서빙
run_all.py       파이프라인 오케스트레이터
```
