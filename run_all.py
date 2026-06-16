"""파이프라인 오케스트레이터: 데이터준비 → baseline → retrieval → ranking → rerank.

각 단계를 독립 모듈로 분리해 순서대로 실행한다(Airflow DAG 의 task 분리와 동일한 구조).
실행:  python run_all.py
"""
import subprocess
import sys

STAGES = [
    ("데이터 준비 (시간분할·피처)", "src.data_prep"),
    ("Baseline (popularity)", "src.baseline"),
    ("① Retrieval (Two-Tower + FAISS)", "src.retrieval"),
    ("② Ranking (LightGBM LambdaRank)", "src.ranking"),
    ("③ Reranking (MMR 다양성)", "src.rerank"),
]

if __name__ == "__main__":
    for title, mod in STAGES:
        print(f"\n{'=' * 60}\n>> {title}\n{'=' * 60}", flush=True)
        subprocess.run([sys.executable, "-m", mod], check=True)
    print("\n[DONE] 파이프라인 완료. 서빙:  uvicorn src.serve:app --reload", flush=True)
