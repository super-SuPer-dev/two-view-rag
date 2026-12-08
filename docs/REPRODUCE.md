# ทำซ้ำผลบนเครื่องใหม่

สิ่งที่อยู่ใน git: สคริปต์, ผลทุกตัว (`results/*.json`), log, รายงาน; **ไม่อยู่ใน git** (`.gitignore`): `data/` (195 MB), `results/emb_cache/` (13 GB), `*.pt`, `*.pkl`, `*.parquet`
ผลทุกตัวใน `RESULTS.md` อ่านจาก `results/*.json` ได้โดยไม่ต้องรันอะไร (`tools/collect_results.py`) — ไฟล์นี้สำหรับ**รันใหม่**

โครงสร้าง: สคริปต์การทดลองอยู่ใน `exp/<กลุ่ม>/` (รายการ + หัวข้อ R ใน `exp/README.md`), helper ใน `tools/`, log ใน `logs/`
— รันจาก `std_rag_bench/` เสมอ เช่น `.venv/Scripts/python.exe exp/07_std_pipeline/std_pipeline.py`; ชื่อสคริปต์ในตารางข้างล่างหาตำแหน่งได้จาก `exp/README.md`

## 1. Environment (2 ตัว, uv + Python 3.12)

| venv | สร้างด้วย | ใช้กับ |
|---|---|---|
| `std_rag_bench/.venv` | `uv sync` ใน `std_rag_bench/` (sentence-transformers, transformers ≥ 4.48, bm25s, pythainlp; torch จาก index cu128 ของ `../pyproject.toml`) | `run_bench.py`, `prep_chunk_data.py`, `*_score.py`, `insent_eval.py`, `std_pipeline.py`, `rerank_*.py`, `stage_diag.py`, `covid_drop.py`, helper (`collect_results.py`, `todo.py`) |
| `paper_repro/.venv` | `uv sync` ใน `paper_repro/` (**transformers 4.43.4** — jina-v2 / jina-v3 / nomic ใช้ `trust_remote_code` ซึ่งพังใน transformers 5) | สคริปต์อื่นทั้งหมดที่ encode ด้วยโมเดล embedding (ดูภาคผนวกของ `REPORT.md`) |

GPU ที่ใช้: RTX 5070 Ti (Blackwell sm_120) ต้องใช้ torch ที่ build กับ CUDA 12.8 ขึ้นไป; โมเดลดาวน์โหลดจาก Hugging Face ครั้งแรกที่รัน
ครบวงจร (LLM): LM Studio ที่ `localhost:1234` โหลด `qwen3.8-27b` (temperature 0, ปิด reasoning — ตั้งใน `e2e_rag.py`)

## 2. ข้อมูล (`data/`)

| ไฟล์ | ที่มา | สคริปต์ที่สร้าง |
|---|---|---|
| `qasper_*.parquet`, `nitibench_*.parquet`, `wangchanx_train.parquet` | Hugging Face (Qasper, NitiBench, WangchanX-Legal) | `run_bench.py` (ดาวน์โหลด) |
| `qasper_chunk.json`, `niti_chunk.json` | แปลงจาก parquet ข้างบน | `prep_chunk_data.py` |
| `conteb/*.parquet` | ConTEB (Conti et al.) จาก Hugging Face (parquet API; esg-reports / us_constitution ใช้ไฟล์ดิบ split test เพราะ parquet API ให้ข้อความ error — REPORT หัวข้อ 8 ข้อ 5) | `build_data.py` |
| `conteb.json`, `conteb_heldout.json`, `conteb_extra.json`, `conteb_groupD.json` | แปลงจาก ConTEB | `build_data.py` |
| `crawler.json` | macja/CRAwLeR-PL, CRAwLeR-DK | `build_data.py` |
| `wangchanx_heldout.json` | คำถาม WangchanX ที่ใช้เป็น held-out | `build_data.py` (ต้องมี parquet ของ run_bench.py ก่อน) |
| `e2e_refs.json` | คำตอบอ้างอิงของ covid-qa / NitiBench สำหรับให้คะแนนคำตอบ LLM | `build_data.py` |

สร้างทุกไฟล์: `run_bench.py` (parquet ของ Qasper / NitiBench / WangchanX) → `prep_chunk_data.py` → `build_data.py` (ที่เหลือ; ไม่ต้องใช้ไลบรารี `datasets`)
ตรวจ: `build_data.py check` สร้างใหม่ในโฟลเดอร์ชั่วคราวแล้วเทียบ sha256 กับ `data_manifest.txt` — **ไฟล์ .json ทั้ง 7 ตรงทุกไบต์** (ตรวจ 2026-11-28),
parquet ของ esg-reports / us_constitution ตรงที่เนื้อหา (เดิมเขียนด้วย `datasets.to_parquet`); `data_manifest.py check` ตรวจไฟล์ใน `data/` ทั้งหมด

## 3. Cache (`results/emb_cache/`)

ไม่ต้องสร้างแยก: สคริปต์ส่วนใหญ่เรียก `cached(tag, fn)` (`fusion3.py`, `threeway.py`, `zpool.py`, `prefix_baseline.py`) ซึ่ง encode แล้วเก็บ `.pt` เมื่อยังไม่มี
— รันสคริปต์ของหัวข้อไหน cache ของหัวข้อนั้นจะถูกสร้างเอง (เวลาที่ใช้ดูในหัวข้อของ `RESULTS.md`)
แต่มีลำดับที่ต้องรันก่อน:

```
embedding ของ jina-v3 (J3) ทุกชุด   ← fusion3.py / threeway.py / zpool.py / groupD.py / crawler_eval.py / big_j3.py (paper_repro venv)
  → std_pipeline_prep.py            (paper_repro venv)  stdpipe_<tag>.pkl: chunk, หัวเอกสาร, ±32, dense top-100   [R48, R49]
  → std_pipeline.py                 (std venv, GPU)     stdpipe_rr_<tag>.pkl: คะแนน reranker 4 แบบ               ~73 นาที
  → rerank_long.py                  (std venv, GPU)     stdpipe_rr1024_<tag>.pkl: คะแนนใหม่ของคู่ที่ยาวเกิน 512
  → stage_diag.py / rerank_fusion.py [1024]  (std venv, CPU)                                                 [R51]
  → std_pipeline_e2e.py [2]         (paper_repro venv, LM Studio)  คำตอบ LLM                                   ~27–67 นาที
  → std_pipeline_score.py [2]       (std venv)
e2e_rag.py → e2e_big.py → e2e_big_score.py   (คำตอบ LLM ของ [R26, R37]; std_pipeline_e2e.py ใช้คำตอบเหล่านี้เป็น cache)
```

## 4. หลังได้ผลใหม่

`RESULTS.md` / `REPORT.md` / `MEASUREMENTS.md` / `TODO.md` **สร้างอัตโนมัติ อย่าแก้ตรงๆ** — ต้นฉบับอยู่ใน `docs_src/` (ดู `docs.py` และ `../CLAUDE.md`)

```
.venv/Scripts/python.exe tools/docs.py refresh        # RESULTS.md + REPORT.md จาก docs_src/ + results/*.json, แล้ว collect_results.py + TODO.md
.venv/Scripts/python.exe tools/docs.py check          # ต้นฉบับ ↔ ไฟล์ผลตรงกันไหม
.venv/Scripts/python.exe tools/docs.py status         # ตอนนี้ถึงไหน
```

## 5. การทดลองเทียบงานล่าสุดปี 2025–2026 และส่วนต่อยอดนำร่อง (`[R67–R72]`)

สคริปต์ทั้งหมดในกลุ่มนี้ตั้งค่า `HF_HUB_OFFLINE=1` โดยใช้ข้อมูลและโมเดลที่แคชไว้ในเครื่องอยู่แล้ว (ไม่ดาวน์โหลดเพิ่ม):

| หัวข้อ | สคริปต์ | venv ที่ใช้ | ไฟล์ผลลัพธ์ | หมายเหตุ |
|---|---|---|---|---|
| `R67` | `exp/05_rule_extend/sitemb_eval.py` | `std_rag_bench/.venv` | `results/sitemb_eval_c1536.json` | เทียบ `SitEmb-v1.5-Qwen3` 4-bit (ต้องใช้ transformers ≥ 4.48 / bitsandbytes) |
| `R68` | `exp/06_analysis/frag_repro.py` | `paper_repro/.venv` | `results/fragmentation_repro.json` | ทำซ้ำ *Evidence Fragmentation* + เทียบ 6 ชุดบน `jina-v3` |
| `R69` | `exp/05_rule_extend/beyondfinal_eval.py` | `paper_repro/.venv` | `results/beyondfinal_repro.json` | ทำซ้ำ *Beyond the Final Embedding* + `Late-BF` |
| `R70` | `exp/05_rule_extend/n2_beyondfinal.py` | `paper_repro/.venv` | `results/n2_beyondfinal.json` | ผสาน `N2 + BeyondFinal` แบบท่า A (2×) และท่า B (`N2-BF`) |
| `R71` | `exp/05_rule_extend/n2_upgrades.py` | `paper_repro/.venv` | `results/n2_upgrades.json` | อัปเกรด `z(n, N2)`: `Sub-Chunk N2`, `Auto-Gate`, `Pruned SQ4` |
| `R72` | `exp/05_rule_extend/autogate_fast.py` | `paper_repro/.venv` | `results/autogate_fast.json` | เทียบ 5 วิธีเร่งความเร็ว `Auto-Gate Stage-2` (`Disk SQ4 mmap` ฯลฯ) |
