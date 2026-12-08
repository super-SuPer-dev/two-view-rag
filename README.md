# Two Views of a Chunk (`two-view-rag`)

**Bounded Context (`naive` + `N2`) for RAG without LLMs or Fine-Tuning**  
*สองมุมมองของ chunk: เติมบริบทจำกัดให้ระบบ RAG โดยไม่ใช้ LLM และไม่ fine-tune*

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](#quick-start)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Retrieval-Augmented Generation (RAG) embeds individual chunks independently, so chunks missing entity names, document titles, or neighboring table headers fail to match queries. Full-document **Late Chunking** fixes incomplete chunks (e.g. ConTEB `football`: `26.0 → 53.6`), yet severely dilutes self-contained chunks within documents (Thai `NitiBench`: `0.688 → 0.291`).

This repository provides a **training-free, LLM-free** dual-view framework:
1. **Stage-1 Retrieval — `z(naive, N2)` (`z-max`):** Encode each chunk in two views — **(1) `naive`** (chunk alone) and **(2) `N2`** (document head `128` tokens + local neighbor window `±32` tokens, mean-pooling *only* the chunk's own tokens) — then fuse per-query z-normalized similarity scores with `max(z_naive, z_N2)`.
2. **Stage-2 Reranking — `zsum(c, n2)`:** In standard hybrid RAG (`BM25 + Dense → RRF → Cross-Encoder`), evaluate candidates with both chunk-only (`c`) and bounded-context (`n2`: `head + ±32 + chunk`) views and sum their per-query z-scores.
3. **Pilot Extension — `Auto-Gate + Disk SQ4 mmap`:** Replaces the Cross-Encoder on `6` datasets (`ConTEB 5 + NitiBench`) by using Stage-1's `margin(q) = mean(z_n2[top10] - z_naive[top10])` to route sparse token matching (`Disk SQ4 mmap`, zero token HNSW, `2x` VRAM, `3.1–4.5 ms/q`), surpassing an `8B` fine-tuned `SitEmb-v1.5-Qwen3` model (`78.11–78.65` vs `77.39–77.81`) using a frozen `0.57B` encoder (`jina-v3`).

---

## Architecture

```text
Document ──▶ Tokenize chunks
               ├── View 1 (naive): [CLS] instr + chunk [SEP]            ──▶ E_naive (1x)
               └── View 2 (N2)   : [CLS] instr + head(128) [SEP] +-32   ──▶ E_n2    (1x)  (pool chunk tokens only)
                                                                              │
Query ──▶ Stage-1: z-max(Q·E_naive, Q·E_n2)  ─────────────────────────────────┤
            │                                                                 │
            ├─▶ [Standard Production] BM25 + z(naive,N2) → RRF top-50 → Cross-Encoder zsum(c, n2)
            │
            └─▶ [Pilot Extension] Auto-Gate margin(q) > 0 ? N2Tok : NaiveTok ─▶ Disk SQ4 mmap MaxSim (3–4.5 ms)
```

---

## Headline Verified Results

All numbers below are backed directly by `benchmarks/std_rag_bench/results/*.json` (cross-checked by `tools/docs.py check`).

### Core Framework (22 Datasets, 2 Rerankers, 17 Chunking Setups, End-to-End LLM)

| Setup / Evaluation | Baseline | Proposed Method | Key Outcome | Ref |
|---|---|---|---|---|
| **Dense Retrieval (22 sets, `jina-v3`)** | `D-naive`: `56.7` | **`z(naive, N2)`**: **`68.1`** (`Recall@5`: `80.6%`) | **`+11.4` nDCG@10** without BM25 or Reranker | [R48](benchmarks/std_rag_bench/docs_src/RESULTS/R048.md) |
| **Std Pipeline (`bge-reranker-v2-m3`, 22 sets)** | `STD`: `69.7` | **`STD+ours`** (light): `70.6` / **`STD+ours+zsumN2`**: **`78.7`** | **`+8.9` nDCG@10** (`STD+ours`: `+0.3 ms` median overhead) | [R48](benchmarks/std_rag_bench/docs_src/RESULTS/R048.md), [R66](benchmarks/std_rag_bench/docs_src/RESULTS/R066.md) |
| **Std Pipeline (`gte-multilingual-reranker`, 22 sets)** | `STD`: `~68` | **`STD+ours+zsumN2`**: **`+10.9` vs STD** | **16 significant wins / 0 losses** out of 22 datasets | [R53](benchmarks/std_rag_bench/docs_src/RESULTS/R053.md) |
| **Chunking Robustness (6 sets × 17 configs)** | `STD` fails incomplete splits | **`STD+ours+zsumN2`** (`1024`-tok CE) | **17 / 17 pass** locked robustness threshold | [R65](benchmarks/std_rag_bench/docs_src/RESULTS/R065.md) |
| **E2E LLM Answers (`insurance` numeric, 120 Qs)** | `STD`: `19%` | **`STD+ours+zsumN2` + `±32` to LLM**: **`99%`** | `+80 pts` numeric accuracy (`covid-qa` 572 Qs: `-0.003`, ns) | [R52](benchmarks/std_rag_bench/docs_src/RESULTS/R052.md) |

### Pilot Comparison vs 2025–2026 SOTA & Cross-Encoder Alternative (`ConTEB 5 + NitiBench`, `jina-v3`, `R67–R72`)

| Method | Training / Model | ConTEB 5 | All-6 Mean | VRAM / Disk | Retrieval `p50` |
|---|---|---|---|---|---|
| `Naive` (`jina-v3`) | Training-free (`0.57B`) | `43.94` | `48.08` | `1x` / `0` | `<1 ms` |
| `Frag_MultiRep_zmax` ([Aloteibi 2026]) | Training-free (`0.57B`) | `51.1` | `53.6` | `2x` / `0` | `<1 ms` |
| `BeyondFinal SQ4` ([Luo et al. 2026]) | Training-free (`0.57B`) | `52.0` | `56.4` | `21–45x` (`80–180x` FP16) | `~0.4–1.9 ms` |
| `SitEmb-v1.5-Qwen3` (`res0.5` / `zmax`) | LoRA-trained `8B` (4-bit) | `77.1` / `77.6` | `77.4` / `77.8` | `8B` + `2x` (`2.4h` index) | Heavy (`8B`) |
| **`z(naive, N2)` (Core Stage-1)** | Training-free (`0.57B`) | **`73.43`** | **`72.56`** | `2x` / `0` | `<1 ms` |
| **`Auto-Gate + Disk SQ4 mmap` (`K=50`/`100`)** | Training-free (`0.57B`, pilot) | **`78.65` / `79.11`** | **`78.11` / `78.65`** | **`2x`** + Disk flat `SQ4` | **`3.13–4.54 ms`** |
| **`Auto-Gate Online BF16 K=20`** (`ConfGate τ=0.5`) | Training-free (`0.57B`, Zero-Disk) | `78.09` | `77.52` (`77.01`, skip `34.4%`) | **`2x`** / **`0`** | `195.1–207.5 ms` |

---

## Repository Structure

```text
two-view-rag/
├── src/two_view_rag/          # Clean standalone Python library
│   ├── context.py             # N2 bounded-context token & text builders
│   ├── fusion.py              # zmax_full, zmax_sampled, rerank_fuse (zsum/zmax), RRF
│   ├── autogate.py            # Auto-Gate router, Per-Dim SQ4 pack/mmap, sparse MaxSim
│   └── encoder.py             # HuggingFace / Jina-v3 TwoViewEncoder
├── examples/
│   ├── demo_synthetic.py      # Fast zero-download CPU walkthrough of the full pipeline
│   └── demo_jina_local.py     # Real offline demo with cached jina-embeddings-v3
├── tests/
│   └── test_two_view_rag.py   # Unit tests for context, z-max/z-sum, Auto-Gate, SQ4 mmap
├── docs/                      # Complete thesis reports (ABSTRACT, REPORT, RESULTS, REPRODUCE)
└── benchmarks/
    ├── paper_repro/           # Pinned transformers==4.43.4 env for Jina/Nomic models
    ├── gralc_repro/           # GraLC-RAG reproduction summary referenced by REPORT.md
    └── std_rag_bench/         # Full benchmark suite (R1–R72 scripts, tools/, docs_src/, results/*.json)
```

---

## Quick Start

### 1. Run Unit Tests & Synthetic Demo (CPU, zero downloads)

```bash
pip install -e .
python -m unittest discover -s tests -v
python examples/demo_synthetic.py
```

*(Without `pip install -e .`, run with `PYTHONPATH=src`.)*

### 2. Minimal Python Usage

```python
from two_view_rag import TwoViewEncoder, zmax_full, autogate_margin, rerank_fuse

enc = TwoViewEncoder("jinaai/jina-embeddings-v3")
corpus = enc.encode_corpus_two_views(docs, chunk_char_spans_per_doc, head_tokens=128, margin_tokens=32)
q_embs = enc.encode_queries(queries)

# Stage-1: Parameter-free z-max fusion (for huge corpora use zmax_sampled(..., sample_k=1000, pool_n=100))
s_naive = q_embs @ corpus["naive_embs"].T
s_n2 = q_embs @ corpus["n2_embs"].T
stage1_scores = zmax_full(s_naive, s_n2)

# Optional Stage-2a (Cross-Encoder): zsum(chunk_only_logits, n2_context_logits)
ce_scores = rerank_fuse([chunk_logits, n2_logits], mode="zsum")

# Optional Stage-2b (Pilot Token Rerank): route each query to N2Tok or NaiveTok
margins, use_n2_tokens = autogate_margin(s_naive_z, s_n2_z, top_m=10)
```

### 3. Run Real Offline Model Demo (`jina-embeddings-v3`)

Requires HuggingFace weights cached locally and `transformers==4.43.4` (`benchmarks/paper_repro` env):

```bash
HF_HUB_OFFLINE=1 PYTHONPATH=src python examples/demo_jina_local.py
```

---

## Full Reproduction Guide (Matching All Reported Numbers `R1–R72`)

### A. Offline Integrity Check (0 GPU, <5 seconds)

Every number in `docs/REPORT.md` and `docs/RESULTS.md` is programmatically linked to `benchmarks/std_rag_bench/results/*.json`. Verify 100% consistency immediately:

```bash
cd benchmarks/std_rag_bench
python tools/docs.py check
```

Expected output: `✓ ตรงทั้งหมด` (exit code 0).

### B. Python Environments for Full GPU Re-runs

Two [`uv`](https://docs.astral.sh/uv/) environments are separated intentionally because `jina-v2`/`jina-v3`/`nomic-embed` rely on `trust_remote_code` APIs compatible with `transformers==4.43.4`, whereas `bge-reranker` / `SitEmb-Qwen3` / `bm25s` require `transformers>=4.48`:

```bash
# 1. Core + reranker + SitEmb environment
cd benchmarks/std_rag_bench
uv sync

# 2. Embedding model environment (jina-v2, jina-v3, nomic-v1.5)
cd ../paper_repro
uv sync
```

> **Hardware used in the report:** NVIDIA RTX 5070 Ti (16 GB VRAM, CUDA 12.8 PyTorch index) and LM Studio serving `qwen3.8-27b` on `localhost:1234` (temperature `0`, reasoning disabled) for End-to-End LLM evaluations (`R26`, `R37`, `R48`, `R52`, `R58`, `R66`).

### C. Step-by-Step Benchmark Execution

Run all commands from `benchmarks/std_rag_bench/` (using `../paper_repro/.venv/Scripts/python.exe` on Windows or `../paper_repro/.venv/bin/python` on Linux for the embedding env, and `.venv/...` for the std env):

#### Step 1 — Download & Build Verified Datasets (`data/`)
```bash
.venv/bin/python exp/01_baseline/run_bench.py          # Qasper, NitiBench, WangchanX parquets
.venv/bin/python exp/01_baseline/prep_chunk_data.py    # qasper_chunk.json, niti_chunk.json
.venv/bin/python tools/build_data.py                   # ConTEB + CRAwLeR + held-out splits
.venv/bin/python tools/data_manifest.py check          # Verify SHA-256 against data_manifest.txt
```

#### Step 2 — Core `N2` + `z-max` Retrieval & Validation (`R18–R47`)
```bash
# Build N2 & z-max embeddings + scores across ConTEB A/B/C/D, CRAwLeR-DK, and strong models
../paper_repro/.venv/bin/python exp/03_conteb_fusion/head_local.py
../paper_repro/.venv/bin/python exp/03_conteb_fusion/fusion3.py
../paper_repro/.venv/bin/python exp/03_conteb_fusion/fusion_topn.py
../paper_repro/.venv/bin/python exp/05_rule_extend/zpool.py
../paper_repro/.venv/bin/python exp/05_rule_extend/groupD.py
../paper_repro/.venv/bin/python exp/05_rule_extend/crawler_eval.py
../paper_repro/.venv/bin/python exp/05_rule_extend/strong_models.py
```

#### Step 3 — Standard Hybrid + Cross-Encoder Pipeline (`R48–R56`)
```bash
../paper_repro/.venv/bin/python exp/07_std_pipeline/std_pipeline_prep.py   # Cache chunk, head, +-32, dense top-100
.venv/bin/python exp/07_std_pipeline/std_pipeline.py                        # bge-reranker-v2-m3 (22 sets)
.venv/bin/python exp/07_std_pipeline/rerank_long.py                         # 1024-token truncation fix
.venv/bin/python exp/07_std_pipeline/rerank_fusion.py 1024                  # zsum(c, n2) = 78.7 (+8.9 vs STD)
.venv/bin/python exp/07_std_pipeline/rerank_confirm.py                      # gte-multilingual confirmation (+10.9)
.venv/bin/python exp/07_std_pipeline/dense_ablation.py                      # Dense N2 ablation
.venv/bin/python exp/07_std_pipeline/dense_confirm_gte.py                   # Confirmed on gte reranker
```

#### Step 4 — Chunking Robustness, E2E LLM & Latency (`R37`, `R52`, `R58`, `R63–R66`)
```bash
../paper_repro/.venv/bin/python exp/08_chunking/chunk_robust.py             # 17 chunking methods (dense)
.venv/bin/python exp/08_chunking/chunk_rerank.py --maxlen 1024              # 17/17 pass with 1024-tok reranker
# Requires LM Studio running qwen3.8-27b at localhost:1234:
../paper_repro/.venv/bin/python exp/04_e2e/e2e_more.py                      # Insurance 19% -> 99%, covid-qa 572 Qs
.venv/bin/python exp/07_std_pipeline/latency_bench.py                       # Full STD vs z-2view latency
.venv/bin/python exp/07_std_pipeline/latency_light.py                       # Light mode (+0.3 ms median)
```

#### Step 5 — 2025–2026 SOTA & `Auto-Gate Disk SQ4 mmap` Pilot (`R67–R72`)
```bash
.venv/bin/python exp/05_rule_extend/sitemb_eval.py                          # SitEmb-v1.5-Qwen3 8B (4-bit)
../paper_repro/.venv/bin/python exp/06_analysis/frag_repro.py               # Evidence Fragmentation (2026)
../paper_repro/.venv/bin/python exp/05_rule_extend/beyondfinal_eval.py      # Beyond the Final Embedding (2026)
../paper_repro/.venv/bin/python exp/05_rule_extend/n2_beyondfinal.py        # Method A & N2-BF hybrids
../paper_repro/.venv/bin/python exp/05_rule_extend/n2_upgrades.py           # Sub-Chunk N2, Auto-Gate, Pruned SQ4
../paper_repro/.venv/bin/python exp/05_rule_extend/autogate_fast.py         # 5 Stage-2 acceleration benchmarks
```

#### Step 6 — Regenerate Reports & Measurements
```bash
.venv/bin/python tools/docs.py refresh
.venv/bin/python tools/docs.py check
```

Full experiment index (`R1–R72` → scripts & JSONs) is listed in [`benchmarks/std_rag_bench/exp/README.md`](benchmarks/std_rag_bench/exp/README.md) and [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

---

## Context & License

Developed for **CP413203 Special Topic in Advanced Computing (RAG)**, Artificial Intelligence Program, College of Computing, Khon Kaen University (2026).  
Released under the [MIT License](LICENSE).
