# คู่มือรันการทดลองซ้ำทั้งชุด (`Group 1 – Group 7`)

ทุกคำสั่งด้านล่างรันจากโฟลเดอร์ `benchmarks/std_rag_bench/` (สามารถรันได้ทั้งบน Windows `.venv\Scripts\python.exe` และ Linux/macOS `.venv/bin/python`)  
สำหรับผลลัพธ์ตัวเลขสรุปทั้งหมดของแต่ละกลุ่ม ดูได้ใน [`docs/EXPERIMENTS.md`](EXPERIMENTS.md)

---

## 0. เตรียม Environment และข้อมูล

### สร้าง Python Environments (แยก 2 ตัว)

แยกด้วย [`uv`](https://docs.astral.sh/uv/) เพราะโมเดลตระกูล Jina/Nomic (`jina-v2`, `jina-v3`, `nomic-v1.5`) ใช้ `trust_remote_code` บน `transformers==4.43.4` ส่วน Cross-Encoder, BM25 (`bm25s`), และ `SitEmb-Qwen3` ต้องใช้ `transformers>=4.48`:

```bash
# 1) Core benchmark + Rerankers + SitEmb-8B
cd benchmarks/std_rag_bench
uv sync

# 2) Jina / Nomic Embedding models (pinned transformers==4.43.4)
cd ../paper_repro
uv sync
```

- **GPU ที่ใช้รายงานผล:** RTX 5070 Ti 16 GB (PyTorch CUDA 12.8 index ใน `pyproject.toml`)
- **LLM สำหรับ Group 5 และ Group 6:** เปิด LM Studio ที่ `localhost:1234` โหลด `qwen3.8-27b` (`temperature=0`, ปิด reasoning)

### ดาวน์โหลดและเตรียมข้อมูล (`data/`)

```bash
cd benchmarks/std_rag_bench
.venv/Scripts/python.exe exp/01_baseline/run_bench.py          # ดาวน์โหลด Qasper, NitiBench, WangchanX
.venv/Scripts/python.exe exp/01_baseline/prep_chunk_data.py    # สร้าง qasper_chunk.json, niti_chunk.json
.venv/Scripts/python.exe tools/build_data.py                   # สร้างชุด ConTEB, CRAwLeR-DK, held-out splits
.venv/Scripts/python.exe tools/data_manifest.py check          # ตรวจ SHA-256 กับ data_manifest.txt
```

*(หมายเหตุ: ถ้าแคชโมเดลและข้อมูลไว้ในเครื่องครบแล้ว สามารถตั้งค่า `HF_HUB_OFFLINE=1` ก่อนรันทุกคำสั่งได้)*

---

## 1. รันการทดลองแยกตาม 7 กลุ่มหลัก

### Group 1 — Diagnosis of Late Chunking
```bash
../paper_repro/.venv/Scripts/python.exe exp/01_baseline/diag_late_niti.py
../paper_repro/.venv/Scripts/python.exe exp/01_baseline/diag_late_niti_models.py
../paper_repro/.venv/Scripts/python.exe exp/01_baseline/size_sweep.py
../paper_repro/.venv/Scripts/python.exe exp/03_conteb_fusion/conteb_eval.py
```

### Group 2 — Bounded Context (`N2`) & Dual-View `z-max`
```bash
../paper_repro/.venv/Scripts/python.exe exp/03_conteb_fusion/head_local.py
../paper_repro/.venv/Scripts/python.exe exp/03_conteb_fusion/fusion3.py
../paper_repro/.venv/Scripts/python.exe exp/03_conteb_fusion/fusion_topn.py
../paper_repro/.venv/Scripts/python.exe exp/05_rule_extend/zpool.py
../paper_repro/.venv/Scripts/python.exe exp/05_rule_extend/groupD.py
../paper_repro/.venv/Scripts/python.exe exp/05_rule_extend/crawler_eval.py
../paper_repro/.venv/Scripts/python.exe exp/05_rule_extend/strong_models.py
../paper_repro/.venv/Scripts/python.exe exp/06_analysis/corpus_select.py
../paper_repro/.venv/Scripts/python.exe exp/06_analysis/validate_rule.py
```

### Group 3 — Standard Hybrid + Cross-Encoder Pipeline (22 Datasets)
```bash
../paper_repro/.venv/Scripts/python.exe exp/07_std_pipeline/std_pipeline_prep.py
.venv/Scripts/python.exe exp/07_std_pipeline/std_pipeline.py
.venv/Scripts/python.exe exp/07_std_pipeline/rerank_long.py
.venv/Scripts/python.exe exp/07_std_pipeline/rerank_fusion.py 1024
.venv/Scripts/python.exe exp/07_std_pipeline/rerank_confirm.py
.venv/Scripts/python.exe exp/07_std_pipeline/dense_ablation.py
.venv/Scripts/python.exe exp/07_std_pipeline/dense_confirm_gte.py
```

### Group 4 — Chunking Robustness (17 Configs) & Boundary Ceiling
```bash
../paper_repro/.venv/Scripts/python.exe exp/08_chunking/chunk_robust.py
.venv/Scripts/python.exe exp/08_chunking/chunk_rerank.py
.venv/Scripts/python.exe exp/08_chunking/chunk_rerank_ext.py
../paper_repro/.venv/Scripts/python.exe exp/06_analysis/qes_chunker.py
```

### Group 5 — End-to-End LLM Answer Quality
*(ต้องเปิด LM Studio โหลด `qwen3.8-27b` ไว้ที่ `localhost:1234`)*
```bash
../paper_repro/.venv/Scripts/python.exe exp/04_e2e/e2e_rag.py
../paper_repro/.venv/Scripts/python.exe exp/04_e2e/e2e_big.py
../paper_repro/.venv/Scripts/python.exe exp/04_e2e/e2e_more.py
.venv/Scripts/python.exe exp/04_e2e/e2e_big_score.py
```

### Group 6 — System Cost & Real-World Latency
```bash
../paper_repro/.venv/Scripts/python.exe exp/06_analysis/cost_bench.py
.venv/Scripts/python.exe exp/07_std_pipeline/latency_bench.py
.venv/Scripts/python.exe exp/07_std_pipeline/latency_light.py
```

### Group 7 — 2025–2026 SOTA Comparisons & Pilot Auto-Gate Extension
```bash
.venv/Scripts/python.exe exp/05_rule_extend/insent_eval.py
.venv/Scripts/python.exe exp/05_rule_extend/sitemb_eval.py
../paper_repro/.venv/Scripts/python.exe exp/06_analysis/frag_repro.py
../paper_repro/.venv/Scripts/python.exe exp/05_rule_extend/beyondfinal_eval.py
../paper_repro/.venv/Scripts/python.exe exp/05_rule_extend/n2_beyondfinal.py
../paper_repro/.venv/Scripts/python.exe exp/05_rule_extend/n2_upgrades.py
../paper_repro/.venv/Scripts/python.exe exp/05_rule_extend/autogate_fast.py
```

---

## 2. ตรวจสอบความตรงของรายงานกับไฟล์ผลลัพธ์ JSON (0 GPU)

ตัวเลขในรายงานเชื่อมกับ `results/*.json` โดยอัตโนมัติ — ตรวจสอบได้ตลอดเวลาในไม่กี่วินาที:

```bash
.venv/Scripts/python.exe tools/docs.py check
```

ถ้าแก้ไขผลลัพธ์ใหม่ ให้สร้างเอกสารและตารางใหม่ด้วย:
```bash
.venv/Scripts/python.exe tools/docs.py refresh
.venv/Scripts/python.exe tools/docs.py check
```
