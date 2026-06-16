"""중앙 설정값. 모든 모듈이 여기서 경로/하이퍼파라미터를 읽는다."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "ml-1m"
ART = ROOT / "artifacts"
ART.mkdir(exist_ok=True)

# 전역 시간 분할 (누수 방지): 오래된 80% = train, 다음 10% = valid, 마지막 10% = test
TRAIN_Q = 0.80
VALID_Q = 0.90

POS_THRESHOLD = 4     # rating >= 4 를 positive(선호)로 간주
RETRIEVE_N = 200      # Retrieval 단계가 만들 후보 수
TOPK = 10             # 최종 평가 cutoff (Recall@K, NDCG@K)
EMB_DIM = 64          # Two-Tower 임베딩 차원
SEED = 42
