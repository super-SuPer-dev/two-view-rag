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

Compared with a standard RAG pipeline (BM25 + dense retrieval + cross-encoder reranker, called STD below):

| What we measured | STD | With two-view-rag | Mode | Details |
|---|---|---|---|---|
| Retrieval quality on 22 datasets (nDCG@10) | 69.7 | **+8.9** with the bge reranker<br>**+10.9** with the gte reranker (better on 16 sets, worse on 0) | TVR-Rerank | [Group 3](docs/EXPERIMENTS.md#group-3-standard-hybrid-and-cross-encoder-pipeline) |
| Robustness to 17 chunking strategies × 6 datasets | Fails when chunks lack context | **Passes on all 17** strategies (reranker input 1,024 tokens) | TVR-Rerank | [Group 4](docs/EXPERIMENTS.md#group-4-chunking-strategy-robustness-and-boundary-ceiling) |
| LLM answer accuracy, `insurance` (120 numeric questions) | 19.2% | **99.2%**<br>No significant change on `covid-qa` (572 questions) | TVR-Rerank | [Group 5](docs/EXPERIMENTS.md#group-5-end-to-end-llm-answer-quality) |
| Extra time per query (RTX 5070 Ti) | 213 ms retrieval<br>1,159 ms end-to-end | **+0.3 ms** retrieval<br>+0.1% end-to-end (needs 2× index storage) | TVR-Light | [Group 6](docs/EXPERIMENTS.md#group-6-system-cost-and-real-world-latency) |
| Against a trained 8B model, 6 datasets (pilot) | SitEmb-8B: 77.4 | **78.11–78.65** with a 0.57B model, 3.13–4.54 ms | TVR-Gate | [Group 7](docs/EXPERIMENTS.md#group-7-2025-2026-sota-comparisons-and-pilot-tvr-gate-extension) |

Modes: **TVR-Rerank** reranks each chunk twice (chunk alone, chunk with bounded context) and fuses the scores. **TVR-Light** changes only the dense retriever. **TVR-Gate** is a pilot that drops the cross-encoder. See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for which to use.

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

### 3. Offline `jina-embeddings-v3` Demo (real model)

Needs the HuggingFace weights cached locally and `transformers==4.43.4` (the `[jina]` extra):

```bash
uv sync --extra jina
HF_HUB_OFFLINE=1 uv run python examples/demo_jina_local.py     # Windows PowerShell: $env:HF_HUB_OFFLINE="1"; uv run python examples/demo_jina_local.py
# pip: pip install -e ".[jina]"  then  HF_HUB_OFFLINE=1 python examples/demo_jina_local.py
```

---

## Documentation

| Document | Contents |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Decision guide (*which mode to use?*), how each component works, benchmark overview chart |
| [`docs/API.md`](docs/API.md) | Complete Python API reference (`TwoViewRetriever`, `HL-Pool`, `TVR`, `DiskSQ4TokenStore`) + a full low-level pipeline example |
| [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) | Consolidated thesis-ready results across **`Group 1 – Group 7`** + script traceability |
| [`docs/REPRODUCE.md`](docs/REPRODUCE.md) | Full `uv` / `pip` setup & step-by-step commands to reproduce every experiment |
| [`docs/results/`](docs/results/) | Result JSON files behind every reported number (archived from the original runs) |

Reproduce every experiment with one command (step-by-step guide: [`docs/REPRODUCE.md`](docs/REPRODUCE.md)):

```bash
python benchmarks/run_experiments.py all              # downloads the data, then runs Group 1-7 in order
python benchmarks/run_experiments.py all --skip-llm   # no LM Studio: reuse the archived LLM answers
```

---

## Repository Structure

```text
two-view-rag/
├── src/two_view_rag/     # Library: TwoViewRetriever, HL-Pool, TVR fusion, TVR-Gate SQ4 mmap
├── examples/             # CPU synthetic demo & offline jina-v3 demo
├── tests/                # Unit tests (unittest)
├── docs/                 # Architecture, API, Experiments (Group 1-7), Reproduce, figures (assets/)
│   └── results/          # Archived result JSON behind every reported number
├── benchmarks/           # Experiment scripts by group (g0_data … g7_sota_gate) + run_experiments.py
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
