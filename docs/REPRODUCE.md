# คู่มือรันการทดลองซ้ำทั้งชุด (`Group 1 – Group 7`)

ทุกคำสั่งด้านล่างรันจากโฟลเดอร์ `benchmarks/std_rag_bench/` โดยเน้นใช้ **`uv` เป็นหลัก** และรองรับการติดตั้งแบบปกติ (`venv` + `pip`) ด้วย  
สำหรับผลลัพธ์ตัวเลขสรุปทั้งหมดของแต่ละกลุ่ม ดูได้ใน [`docs/EXPERIMENTS.md`](EXPERIMENTS.md)

---

## 0. เตรียม Environment และข้อมูล

แยก Environment เป็น 2 ตัว เพราะโมเดลตระกูล Jina/Nomic (`jina-v2`, `jina-v3`, `nomic-v1.5`) ใช้ `trust_remote_code` บน `transformers==4.43.4` ส่วน Cross-Encoder, BM25 (`bm25s`), และ `SitEmb-Qwen3` ต้องใช้ `transformers>=4.48`:

### วิธีที่ 1: Setup ด้วย `uv` (แนะนำ)

```bash
# 1) Core benchmark + Rerankers + SitEmb-8B
cd benchmarks/std_rag_bench
uv sync

# 2) Jina / Nomic Embedding models (pinned transformers==4.43.4)
cd ../paper_repro
uv sync
```

### วิธีที่ 2: Setup แบบปกติ (`venv` + `pip`)

```bash
# 1) Core benchmark + Rerankers + SitEmb-8B
cd benchmarks/std_rag_bench
python -m venv .venv
# Windows: .venv\Scripts\pip install -r requirements.txt
# Linux/macOS: .venv/bin/pip install -r requirements.txt

# 2) Jina / Nomic Embedding models
cd ../paper_repro
python -m venv .venv
# Windows: .venv\Scripts\pip install -r requirements.txt
# Linux/macOS: .venv/bin/pip install -r requirements.txt
```
*(สำหรับ GPU RTX 50-series `sm_120` หากติดตั้งผ่าน `pip` ให้เติม `--extra-index-url https://download.pytorch.org/whl/cu128`)*

- **GPU ที่ใช้รายงานผล:** RTX 5070 Ti 16 GB (PyTorch CUDA 12.8 index ใน `pyproject.toml`)
- **LLM สำหรับ Group 5 และ Group 6:** เปิด LM Studio ที่ `localhost:1234` โหลด `qwen3.8-27b` (`temperature=0`, ปิด reasoning)

### ดาวน์โหลดและเตรียมข้อมูล (`data/`)

*(หากไม่ได้ใช้ `uv run` ให้เปลี่ยนเป็น `.venv/Scripts/python.exe` บน Windows หรือ `.venv/bin/python` บน Linux/macOS และเปลี่ยน `uv run --project ../paper_repro python` เป็น `../paper_repro/.venv/...`)*

```bash
cd benchmarks/std_rag_bench
uv run python exp/01_baseline/run_bench.py          # ดาวน์โหลด Qasper, NitiBench, WangchanX
uv run python exp/01_baseline/prep_chunk_data.py    # สร้าง qasper_chunk.json, niti_chunk.json
uv run python tools/build_data.py                   # สร้างชุด ConTEB, CRAwLeR-DK, held-out splits
uv run python tools/data_manifest.py check          # ตรวจ SHA-256 กับ data_manifest.txt
```

*(หมายเหตุ: ถ้าแคชโมเดลและข้อมูลไว้ในเครื่องครบแล้ว ให้ตั้งค่า `HF_HUB_OFFLINE=1` ก่อนรันทุกคำสั่ง — บน Linux/macOS ใช้ `export HF_HUB_OFFLINE=1`, บน Windows PowerShell ใช้ `$env:HF_HUB_OFFLINE="1"`)*

---

## 1. รันการทดลองแยกตาม 7 กลุ่มหลัก

### Group 1 — Diagnosis of Late Chunking
```bash
uv run --project ../paper_repro python exp/01_baseline/diag_late_niti.py
uv run --project ../paper_repro python exp/01_baseline/diag_late_niti_models.py
uv run --project ../paper_repro python exp/01_baseline/size_sweep.py
uv run --project ../paper_repro python exp/03_conteb_fusion/conteb_eval.py
```

### Group 2 — `HL-Pool` Bounded Context & `TVR` (`z-max`) Retrieval
```bash
uv run --project ../paper_repro python exp/03_conteb_fusion/head_local.py
uv run --project ../paper_repro python exp/03_conteb_fusion/fusion3.py
uv run --project ../paper_repro python exp/03_conteb_fusion/fusion_topn.py
uv run --project ../paper_repro python exp/05_rule_extend/zpool.py
uv run --project ../paper_repro python exp/05_rule_extend/groupD.py
uv run --project ../paper_repro python exp/05_rule_extend/crawler_eval.py
uv run --project ../paper_repro python exp/05_rule_extend/strong_models.py
uv run --project ../paper_repro python exp/06_analysis/corpus_select.py
uv run --project ../paper_repro python exp/06_analysis/validate_rule.py
```

### Group 3 — Standard Hybrid + `TVR-Rerank` Cross-Encoder Pipeline (22 Datasets)
```bash
uv run --project ../paper_repro python exp/07_std_pipeline/std_pipeline_prep.py
uv run python exp/07_std_pipeline/std_pipeline.py
uv run python exp/07_std_pipeline/rerank_long.py
uv run python exp/07_std_pipeline/rerank_fusion.py 1024
uv run python exp/07_std_pipeline/rerank_confirm.py
uv run python exp/07_std_pipeline/dense_ablation.py
uv run python exp/07_std_pipeline/dense_confirm_gte.py
```

### Group 4 — Chunking Robustness (17 Configs) & Boundary Ceiling
```bash
uv run --project ../paper_repro python exp/08_chunking/chunk_robust.py
uv run python exp/08_chunking/chunk_rerank.py
uv run python exp/08_chunking/chunk_rerank_ext.py
uv run --project ../paper_repro python exp/06_analysis/qes_chunker.py
```

### Group 5 — End-to-End LLM Answer Quality
*(ต้องเปิด LM Studio โหลด `qwen3.8-27b` ไว้ที่ `localhost:1234`)*
```bash
uv run --project ../paper_repro python exp/04_e2e/e2e_rag.py
uv run --project ../paper_repro python exp/04_e2e/e2e_big.py
uv run --project ../paper_repro python exp/04_e2e/e2e_more.py
uv run python exp/04_e2e/e2e_big_score.py
```

### Group 6 — System Cost & Real-World Latency
```bash
uv run --project ../paper_repro python exp/06_analysis/cost_bench.py
uv run python exp/07_std_pipeline/latency_bench.py
uv run python exp/07_std_pipeline/latency_light.py
```

### Group 7 — 2025-2026 SOTA Comparisons & Pilot `TVR-Gate` Extension
```bash
uv run python exp/05_rule_extend/insent_eval.py
uv run python exp/05_rule_extend/sitemb_eval.py
uv run --project ../paper_repro python exp/06_analysis/frag_repro.py
uv run --project ../paper_repro python exp/05_rule_extend/beyondfinal_eval.py
uv run --project ../paper_repro python exp/05_rule_extend/n2_beyondfinal.py
uv run --project ../paper_repro python exp/05_rule_extend/n2_upgrades.py
uv run --project ../paper_repro python exp/05_rule_extend/autogate_fast.py
```

---

## 2. ตรวจสอบความตรงของรายงานกับไฟล์ผลลัพธ์ JSON (0 GPU)

ตัวเลขในรายงานเชื่อมกับ `results/*.json` โดยอัตโนมัติ — ตรวจสอบได้ตลอดเวลาในไม่กี่วินาที:

```bash
uv run python tools/docs.py check        # หรือ .venv/Scripts/python.exe tools/docs.py check
```

ถ้าแก้ไขผลลัพธ์ใหม่ ให้สร้างเอกสารและตารางใหม่ด้วย:
```bash
uv run python tools/docs.py refresh
uv run python tools/docs.py check
```
