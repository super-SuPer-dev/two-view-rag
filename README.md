# Two Views of a Chunk (`two-view-rag`)

**Bounded Context (`naive` + `N2`) for RAG without LLMs or Fine-Tuning**  
*สองมุมมองของ chunk: เติมบริบทจำกัดให้ระบบ RAG โดยไม่ใช้ LLM และไม่ fine-tune*

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](#quick-start)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Retrieval-Augmented Generation (RAG) embeds individual chunks independently, so chunks missing entity names, document titles, or neighboring table headers fail to match queries. Full-document **Late Chunking** fixes incomplete chunks (e.g. ConTEB `football`: `26.0 → 53.6`), yet severely dilutes self-contained chunks within documents (Thai `NitiBench`: `0.688 → 0.291`).

This repository provides a **training-free, LLM-free** dual-view framework:
1. **Stage-1 Retrieval — `z(naive, N2)` (`z-max`):** Encode each chunk in two views — **(1) `naive`** (chunk alone) and **(2) `N2`** (document head `128` tokens + local neighbor window `±32` tokens, mean-pooling *only* the chunk's own tokens) — then fuse per-query z-normalized similarity scores with `max(z_naive, z_N2)`.
2. **Stage-2 Reranking — `zsum(c, n2)`:** In standard hybrid RAG (`BM25 + Dense → RRF → Cross-Encoder`), evaluate candidates with both chunk-only (`c`) and bounded-context (`n2`: `head + ±32 + chunk`) views and sum their per-query z-scores.
3. **Pilot Extension — `Auto-Gate + Disk SQ4 mmap`:** Uses Stage-1's `margin(q) = mean(z_n2[top10] - z_naive[top10])` to route sparse token matching (`Disk SQ4 mmap`, zero token HNSW, `2x` VRAM, `3.1–4.5 ms/q`), surpassing an `8B` fine-tuned `SitEmb-v1.5-Qwen3` model (`78.11–78.65` vs `77.39–77.81`) using a frozen `0.57B` encoder (`jina-v3`) on 6 benchmark datasets.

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

## Experiment Suite Overview (`Group 1 – Group 7`)

All experiments are organized thematically by research objective in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md):

| Group | Focus | Summary Headline Result | Details |
|---|---|---|---|
| **Group 1** | Diagnosis of Late Chunking (`RQ1–RQ2`) | Within-doc cosine jumps `0.755 → 0.976` (self-contained collapse) vs `+27.6` gain on missing-head chunks | [EXPERIMENTS.md](docs/EXPERIMENTS.md#group-1-diagnosis-of-late-chunking) |
| **Group 2** | Bounded Context (`N2`) & `z-max` (`RQ3`) | `z(naive, N2)` hits `63.4` (tuning) / `65.6` (unseen Group D, worst `-2.0` vs naive); rescues `CRAwLeR-DK` (`10.4 → 19.5`) | [EXPERIMENTS.md](docs/EXPERIMENTS.md#group-2-bounded-context-n2-and-dual-view-z-max) |
| **Group 3** | Standard Hybrid + Cross-Encoder (`22` sets) | `STD+ours+zsum(c, n2)`: **`+8.9`** (`bge-reranker-v2-m3`) & **`+10.9`** (`gte-multilingual`, **`16/0` wins/losses**) | [EXPERIMENTS.md](docs/EXPERIMENTS.md#group-3-standard-hybrid-and-cross-encoder-pipeline) |
| **Group 4** | Chunking Robustness (`17` splits × `6` sets) | **17 / 17 pass** locked robustness bar (`1024`-tok reranker); RL boundary ceiling `QES-cv` yields `-0.2` to `-0.6` (ns) | [EXPERIMENTS.md](docs/EXPERIMENTS.md#group-4-chunking-strategy-robustness-and-boundary-ceiling) |
| **Group 5** | End-to-End LLM Answers (`qwen3.8-27b`) | `insurance` numeric accuracy **`19.2% → 99.2%`**; `football` unknown drops `48% → 23%`; `covid-qa` 572 Qs `-0.003` (ns) | [EXPERIMENTS.md](docs/EXPERIMENTS.md#group-5-end-to-end-llm-answer-quality) |
| **Group 6** | System Cost & Latency (`RTX 5070 Ti`) | Light mode (`STD+ours`): **`+0.3 ms`** retrieval / `+0.1%` E2E; full 2-view rerank `+16.9%` E2E; `2x` index storage | [EXPERIMENTS.md](docs/EXPERIMENTS.md#group-6-system-cost-and-real-world-latency) |
| **Group 7** | 2025–2026 SOTA & Pilot `Auto-Gate` (`6` sets) | **`Auto-Gate + Disk SQ4 mmap`** (`0.57B`): **`78.11–78.65`** in **`3.13–4.54 ms`** (`2x` VRAM), beating trained `SitEmb-8B` (`77.4–77.8`) | [EXPERIMENTS.md](docs/EXPERIMENTS.md#group-7-2025-2026-sota-comparisons-and-pilot-auto-gate-extension) |

### Detailed Comparison Table (`Group 7`, `ConTEB 5 + NitiBench`, `jina-v3`)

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
├── docs/                      # Thesis-ready reports & guides
│   ├── ABSTRACT.md            # Bilingual abstract (TH / EN)
│   ├── EXPERIMENTS.md         # Consolidated results grouped by Group 1 – Group 7
│   ├── REPORT.md              # Full technical report
│   └── REPRODUCE.md           # Step-by-step reproduction guide (Group 1 – Group 7)
└── benchmarks/
    ├── paper_repro/           # Pinned transformers==4.43.4 env for Jina/Nomic models
    ├── gralc_repro/           # GraLC-RAG reproduction summary referenced by REPORT.md
    └── std_rag_bench/         # Complete experiment scripts, tools/, docs_src/, results/*.json
├── pyproject.toml             # uv / PEP 621 project config (extras: [hf], [jina], [dev])
└── requirements.txt           # Standard pip fallback dependencies
```

---

## Quick Start

### 1. Setup & Run Unit Tests / Synthetic Demo (CPU, zero downloads)

#### Option A — Using `uv` (Recommended)

```bash
uv sync
uv run python -m unittest discover -s tests -v
uv run python examples/demo_synthetic.py
```

#### Option B — Standard Python (`venv` + `pip`)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -e .                   # or: pip install -r requirements.txt
python -m unittest discover -s tests -v
python examples/demo_synthetic.py
```

*(Without editable install, prefix commands with `PYTHONPATH=src`.)*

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

Requires HuggingFace weights cached locally and `transformers==4.43.4` (`[jina]` extra):

```bash
# Using uv:
uv sync --extra jina
HF_HUB_OFFLINE=1 uv run python examples/demo_jina_local.py

# Or with standard pip/venv:
pip install -e ".[jina]"
HF_HUB_OFFLINE=1 python examples/demo_jina_local.py
```

---

## Full Reproduction Guide (`Group 1 – Group 7`)

### Step 0: Environments & Verified Datasets

Two environments are separated intentionally because `jina-v2`/`jina-v3`/`nomic-embed` rely on `trust_remote_code` APIs compatible with `transformers==4.43.4`, whereas `bge-reranker` / `SitEmb-Qwen3` / `bm25s` require `transformers>=4.48`:

#### Primary Setup with `uv` (Recommended)
```bash
cd benchmarks/std_rag_bench && uv sync
cd ../paper_repro && uv sync
```

#### Standard `venv` + `pip` Fallback
```bash
cd benchmarks/std_rag_bench
python -m venv .venv && .venv/bin/pip install -r requirements.txt   # Windows: .venv\Scripts\pip install -r requirements.txt
cd ../paper_repro
python -m venv .venv && .venv/bin/pip install -r requirements.txt
```
*(For RTX 50-series Blackwell `sm_120` GPUs with `pip`, add `--extra-index-url https://download.pytorch.org/whl/cu128`.)*

Build and verify datasets from `benchmarks/std_rag_bench/` (with `uv run python ...`, or `.venv/bin/python` / `.venv\Scripts\python.exe`):

```bash
uv run python exp/01_baseline/run_bench.py          # Qasper, NitiBench, WangchanX parquets
uv run python exp/01_baseline/prep_chunk_data.py    # qasper_chunk.json, niti_chunk.json
uv run python tools/build_data.py                   # ConTEB + CRAwLeR-DK + held-out splits
uv run python tools/data_manifest.py check          # Verify SHA-256 against data_manifest.txt
```

> **Hardware used in the report:** NVIDIA RTX 5070 Ti (16 GB VRAM, CUDA 12.8 PyTorch index) and LM Studio serving `qwen3.8-27b` at `localhost:1234` (temperature `0`, reasoning disabled) for Groups 5 and 6.

### Running Each Experiment Group

Run from `benchmarks/std_rag_bench/` (use `uv run python` for the main env and `uv run --project ../paper_repro python` or `../paper_repro/.venv/...` for Jina/Nomic scripts; see [`docs/REPRODUCE.md`](docs/REPRODUCE.md) for the complete script list):

- **Group 1 — Late Chunking Diagnosis:**
  ```bash
  uv run --project ../paper_repro python exp/01_baseline/diag_late_niti.py
  uv run --project ../paper_repro python exp/03_conteb_fusion/conteb_eval.py
  ```
- **Group 2 — `N2` & `z-max` Core Retrieval:**
  ```bash
  uv run --project ../paper_repro python exp/03_conteb_fusion/head_local.py
  uv run --project ../paper_repro python exp/03_conteb_fusion/fusion3.py
  uv run --project ../paper_repro python exp/03_conteb_fusion/fusion_topn.py
  uv run --project ../paper_repro python exp/05_rule_extend/zpool.py
  uv run --project ../paper_repro python exp/05_rule_extend/groupD.py
  uv run --project ../paper_repro python exp/05_rule_extend/crawler_eval.py
  uv run --project ../paper_repro python exp/05_rule_extend/strong_models.py
  ```
- **Group 3 — Standard Hybrid + Cross-Encoder Pipeline (22 sets):**
  ```bash
  uv run --project ../paper_repro python exp/07_std_pipeline/std_pipeline_prep.py
  uv run python exp/07_std_pipeline/std_pipeline.py
  uv run python exp/07_std_pipeline/rerank_long.py
  uv run python exp/07_std_pipeline/rerank_fusion.py 1024
  uv run python exp/07_std_pipeline/rerank_confirm.py
  uv run python exp/07_std_pipeline/dense_ablation.py
  uv run python exp/07_std_pipeline/dense_confirm_gte.py
  ```
- **Group 4 — Chunking Robustness (17 configs) & Boundary Ceiling:**
  ```bash
  uv run --project ../paper_repro python exp/08_chunking/chunk_robust.py
  uv run python exp/08_chunking/chunk_rerank.py
  uv run python exp/08_chunking/chunk_rerank_ext.py
  uv run --project ../paper_repro python exp/06_analysis/qes_chunker.py
  ```
- **Group 5 — End-to-End LLM Answer Quality** *(requires LM Studio `qwen3.8-27b` at `localhost:1234`)*:
  ```bash
  uv run --project ../paper_repro python exp/04_e2e/e2e_rag.py
  uv run --project ../paper_repro python exp/04_e2e/e2e_big.py
  uv run --project ../paper_repro python exp/04_e2e/e2e_more.py
  ```
- **Group 6 — System Cost & Latency:**
  ```bash
  uv run --project ../paper_repro python exp/06_analysis/cost_bench.py
  uv run python exp/07_std_pipeline/latency_bench.py
  uv run python exp/07_std_pipeline/latency_light.py
  ```
- **Group 7 — 2025–2026 SOTA & Pilot `Auto-Gate` Extension:**
  ```bash
  uv run python exp/05_rule_extend/insent_eval.py
  uv run python exp/05_rule_extend/sitemb_eval.py
  uv run --project ../paper_repro python exp/06_analysis/frag_repro.py
  uv run --project ../paper_repro python exp/05_rule_extend/beyondfinal_eval.py
  uv run --project ../paper_repro python exp/05_rule_extend/n2_beyondfinal.py
  uv run --project ../paper_repro python exp/05_rule_extend/n2_upgrades.py
  uv run --project ../paper_repro python exp/05_rule_extend/autogate_fast.py
  ```

### Offline Number Verification (0 GPU, <5 seconds)

```bash
cd benchmarks/std_rag_bench
uv run python tools/docs.py check   # or: .venv/bin/python tools/docs.py check (Expected: ✓ ตรงทั้งหมด)
```

---

## Context & License

Developed for **CP413203 Special Topic in Advanced Computing (RAG)**, Artificial Intelligence Program, College of Computing, Khon Kaen University (2026).  
Released under the [MIT License](LICENSE).
