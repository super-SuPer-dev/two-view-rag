# Two Views of a Chunk (`two-view-rag`)

**`HL-Pool` + `TVR`: Bounded Context for RAG without LLMs or Fine-Tuning**  
*สองมุมมองของ chunk: เติมบริบทจำกัดให้ระบบ RAG โดยไม่ใช้ LLM และไม่ fine-tune*

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](#quick-start)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Standard RAG retrieves chunks in isolation and fails when key entities sit at the document head or in a neighboring passage. Full-document **Late Chunking** solves incomplete chunks (`football`: `26.0 → 53.6`), yet causes within-document collapse on self-contained corpora (Thai `NitiBench`: `0.688 → 0.291`).  
**`two-view-rag`** encodes two views per chunk — **`naive`** (chunk alone) and **`HL-Pool`** (Head-Local Contextual Pooling: head `128` + `±32` window, pooling *only* chunk tokens) — and fuses them per query without LLMs or fine-tuning (**`TVR`** in retrieval, **`TVR-Rerank`** in cross-encoder reranking).

![Two-View RAG Architecture](docs/assets/architecture.png)

---

## Key Results

| Method / Evaluation | Baseline | Our Method | Outcome | Details |
|---|---|---|---|---|
| **Standard Pipeline (`22` datasets, `bge` / `gte`)** | `STD`: `69.7` | **`TVR-Rerank`** | **`+8.9` (`bge`) / `+10.9` (`gte`, `16/0` wins/losses)** | [Group 3](docs/EXPERIMENTS.md#group-3-standard-hybrid-and-cross-encoder-pipeline) |
| **Chunking Robustness (`17` splits × `6` sets)** | `STD` fails incomplete chunks | **`TVR-Rerank`** (`1024`-tok CE) | **17 / 17 pass** locked robustness bar | [Group 4](docs/EXPERIMENTS.md#group-4-chunking-strategy-robustness-and-boundary-ceiling) |
| **End-to-End LLM (`insurance` numeric, `120` Qs)** | `STD`: `19.2%` | **`TVR-Rerank`** (`+±32`) | **`99.2%`** (`+80 pts`; `covid-qa` 572 Qs `-0.003` ns) | [Group 5](docs/EXPERIMENTS.md#group-5-end-to-end-llm-answer-quality) |
| **Light-Mode Latency (`RTX 5070 Ti`)** | `STD`: `213 ms` / `1,159 ms` | **`TVR-Light`** (Dense-only) | **`+0.3 ms`** retrieval / `+0.1%` E2E (`2x` storage) | [Group 6](docs/EXPERIMENTS.md#group-6-system-cost-and-real-world-latency) |
| **Pilot SOTA Check (`6` sets, `jina-v3` `0.57B`)** | `SitEmb-8B` (trained): `77.4` | **`TVR-Gate`** (`Disk SQ4 mmap`) | **`78.11–78.65`** in **`3.13–4.54 ms`** (`2x` VRAM) | [Group 7](docs/EXPERIMENTS.md#group-7-2025-2026-sota-comparisons-and-pilot-tvr-gate-extension) |

---

## Quick Start

### 1. Setup & Run Tests + CPU Demo (zero downloads)

**Using `uv` (Recommended):**
```bash
uv sync
uv run python -m unittest discover -s tests -v
uv run python examples/demo_synthetic.py
```

**Standard Python (`venv` + `pip`):**
```bash
python -m venv .venv
source .venv/bin/activate           # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e .                    # or: pip install -r requirements.txt
python -m unittest discover -s tests -v
python examples/demo_synthetic.py
```

### 2. Use in 4 Lines of Python (`TwoViewRetriever`)

Requires an encoder dependency extra (`uv sync --extra jina` or `--extra hf`, or `pip install -e ".[jina]"`):

```python
from two_view_rag import TwoViewRetriever

retriever = TwoViewRetriever("jinaai/jina-embeddings-v3").index(docs)
hits = retriever.search("What is the windshield deductible in Switzerland?", top_k=3)
```

*(See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for mode selection and [`docs/API.md`](docs/API.md) for the full function reference.)*

---

## Documentation

| Document | Contents |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Decision guide (*which mode to use?*), benchmark overview chart, and offline `jina-v3` demo |
| [`docs/API.md`](docs/API.md) | Complete Python API reference (`TwoViewRetriever`, `HL-Pool`, `TVR`, `DiskSQ4TokenStore`) |
| [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) | Consolidated thesis-ready results across **`Group 1 – Group 7`** + script traceability |
| [`docs/REPRODUCE.md`](docs/REPRODUCE.md) | Full `uv` / `pip` setup & step-by-step commands to reproduce every experiment |
| [`docs/ABSTRACT.md`](docs/ABSTRACT.md) | Bilingual abstract (Thai / English) |
| [`docs/REPORT.md`](docs/REPORT.md) | Archived full technical lab report (original chronological lab notation) |

Verify all reported numbers against JSON artifacts locally (0 GPU, <5s):

```bash
cd benchmarks/std_rag_bench && uv run python tools/docs.py check
```

---

## Repository Structure

```text
two-view-rag/
├── src/two_view_rag/     # Library: TwoViewRetriever, HL-Pool, TVR fusion, TVR-Gate SQ4 mmap
├── examples/             # CPU synthetic demo & offline jina-v3 demo
├── tests/                # Unit tests (unittest)
├── docs/                 # Architecture + Assets, Experiments (Group 1-7), Reproduce, Abstract, Report
├── benchmarks/           # Full benchmark & verification suite (std_rag_bench, paper_repro, gralc_repro)
├── pyproject.toml        # uv / PEP 621 config (extras: [hf], [jina], [dev])
└── requirements.txt      # Standard pip fallback dependencies
```

---

## Citation

Developed for **CP413203 Special Topic in Advanced Computing (RAG)**, Artificial Intelligence Program, College of Computing, Khon Kaen University (2026).

```bibtex
@misc{twoviewrag2026,
  title  = {Two Views of a Chunk: Bounded Context (HL-Pool) and Dual-View Fusion (TVR) for RAG without LLMs or Fine-Tuning},
  year   = {2026},
  note   = {CP413203 Special Topic in Advanced Computing, College of Computing, Khon Kaen University}
}
```

Released under the [MIT License](LICENSE).
