"""Where every benchmark script reads its data and writes its results.

    benchmarks/data/      downloaded and converted datasets   (override: TVR_BENCH_DATA)
    benchmarks/results/   result JSON + logs                  (override: TVR_BENCH_RESULTS)
      emb_cache/          cached embeddings and reranker scores, reused between scripts

Both folders are created on first use and are ignored by git.
"""
from __future__ import annotations

import os
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("TVR_BENCH_DATA", BENCH_DIR / "data")).resolve()
RESULTS_DIR = Path(os.environ.get("TVR_BENCH_RESULTS", BENCH_DIR / "results")).resolve()
CACHE_DIR = RESULTS_DIR / "emb_cache"

for _folder in (DATA_DIR, RESULTS_DIR, CACHE_DIR):
    _folder.mkdir(parents=True, exist_ok=True)
