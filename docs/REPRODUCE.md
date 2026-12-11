# คู่มือรันการทดลองซ้ำทั้งชุด (`Group 0 – Group 7`)

ทุกการทดลองรันผ่านตัวรันเดียว `benchmarks/run_experiments.py` จาก root ของ repo
ทำตามข้อ 1 → 2 → 3 ตามลำดับก็ได้ผลครบทุกกลุ่ม ส่วนท้ายเอกสารเป็นเรื่องที่ใช้เฉพาะบางกรณี
(ผลสรุปของแต่ละกลุ่มอยู่ใน [`EXPERIMENTS.md`](EXPERIMENTS.md))

---

## 1. ติดตั้งสิ่งที่ต้องใช้

- **Python 3.10+** สำหรับเรียกตัวรัน (ตัวรันใช้แค่ standard library ไม่ต้องใส่ `uv` นำหน้า เพราะตัวรันเรียก uv ให้เองทีละขั้น)
  ถ้าเครื่องไม่มี Python (บน Windows คำสั่ง `python` อาจเป็นแค่ทางลัดไป Microsoft Store) ให้ใช้ uv เรียกแทนได้ทุกคำสั่งในเอกสารนี้
  เช่น `uv run --no-project python benchmarks/run_experiments.py all --dry-run`
  (`--no-project` บอก uv ไม่ให้สร้าง env ของโปรเจกต์ที่ root เพราะตัวรันไม่ต้องใช้)
- **[uv](https://docs.astral.sh/uv/)** ติดตั้งครั้งเดียว ไม่ต้องสร้าง environment เอง:
  ครั้งแรกที่รัน ตัวรันจะให้ uv สร้าง env สองตัวใน `benchmarks/envs/` และติดตั้งแพ็กเกจให้ (ครั้งแรกนานหน่อยเพราะต้องโหลด PyTorch)
  ถ้าไม่ใช้ uv ดูหัวข้อ "ใช้ pip แทน uv" ท้ายเอกสาร
- **GPU NVIDIA** (ผลในรายงานใช้ RTX 5070 Ti 16 GB)
- **LM Studio** เฉพาะถ้าต้องการให้ LLM ตอบคำถามใหม่ (Group 5 และเวลา LLM ใน Group 6):
  เปิด server ที่ `localhost:1234` โหลด `qwen3.8-27b` (`temperature=0`, ปิด reasoning)
  ถ้าไม่มี ข้ามได้ ดูข้อ 2

---

## 2. รันทั้งชุด

```bash
python benchmarks/run_experiments.py all --dry-run   # ดูก่อนว่าจะรันคำสั่งอะไรบ้าง (ยังไม่รันจริง)
python benchmarks/run_experiments.py all             # รันจริงทั้ง 106 ขั้น
```

`all` ทำทุกอย่างในคำสั่งเดียว ไม่ต้องรันอะไรก่อน:
1. สร้าง env (ครั้งแรกเท่านั้น)
2. ดาวน์โหลดและแปลงชุดข้อมูลลง `benchmarks/data/` แล้วตรวจ SHA-256 กับ `benchmarks/g0_data/data_manifest.txt` (Group 0, ขั้น 1–5)
3. รันการทดลองของ Group 1–7 ทีละขั้น ถ้าขั้นไหนล้มเหลว ตัวรันจะหยุดและบอกว่าเป็นขั้นไหน

**ไม่มี LM Studio:** ใช้ `all --skip-llm`
ตัวรันจะข้ามขั้นที่ต้องถาม LLM แล้วคัดลอกคำตอบ LLM ของการรันเดิมจาก [`docs/results/`](results/) มาใช้แทน
ขั้นให้คะแนนที่ตามมาจึงยังรันได้ครบ (เวลาตอบของ LLM ใน Group 6 จะเป็นของเครื่องเดิม)

**หยุดกลางทาง:** ทุกขั้นพิมพ์บรรทัดแบบ `[43/106] step 43  g3_std_pipeline/std_pipeline_prep` ก่อนรัน
แก้ปัญหาแล้วรันต่อจากขั้นนั้นได้ด้วย

```bash
python benchmarks/run_experiments.py all --from 43                  # ด้วยเลขขั้น
python benchmarks/run_experiments.py all --from std_pipeline_prep   # หรือด้วยชื่อสคริปต์
```

ถ้าโหลดโมเดลจาก HuggingFace ครบแล้ว ตั้ง `HF_HUB_OFFLINE=1` ก่อนรันเพื่อไม่ให้เช็กออนไลน์ซ้ำ
(Linux/macOS: `export HF_HUB_OFFLINE=1`, PowerShell: `$env:HF_HUB_OFFLINE="1"`)

---

## 3. เทียบผลกับผลเดิม

ผลที่รันใหม่อยู่ใน `benchmarks/results/*.json` ส่วนผลที่ใช้เขียนรายงานอยู่ใน [`docs/results/`](results/) ชื่อไฟล์เดียวกัน เทียบได้ตรงๆ:

```bash
git diff --no-index docs/results/head_local.json benchmarks/results/head_local.json
```

ควรต่างกันแค่ไหนดูได้ใน [`docs/results/README.md`](results/README.md)

---

## รันบางส่วน (ไม่ต้องทำถ้ารัน `all` แล้ว)

```bash
python benchmarks/run_experiments.py list                       # ดูทุกขั้น แยกตามกลุ่ม พร้อมเลขขั้นและ env
python benchmarks/run_experiments.py data                       # เฉพาะ Group 0: เตรียมข้อมูล
python benchmarks/run_experiments.py group 3                    # เฉพาะกลุ่มเดียว
python benchmarks/run_experiments.py script chunk_robust run football   # สคริปต์เดียว (อาร์กิวเมนต์ที่เหลือส่งต่อให้สคริปต์)
```

| กลุ่ม | คำสั่ง | โฟลเดอร์ |
|---|---|---|
| Group 0 — เตรียมข้อมูล | `data` (หรือ `group 0`) | `benchmarks/g0_data/` |
| Group 1 — Diagnosis of Late Chunking | `group 1` | `benchmarks/g1_late_chunking/` |
| Group 2 — `HL-Pool` + `TVR` | `group 2` | `benchmarks/g2_hl_pool_tvr/` |
| Group 3 — Standard Hybrid + `TVR-Rerank` (22 ชุด) | `group 3` | `benchmarks/g3_std_pipeline/` |
| Group 4 — Chunking Robustness + Boundary Ceiling | `group 4` | `benchmarks/g4_chunking/` |
| Group 5 — End-to-End LLM *(ต้องเปิด LM Studio หรือใช้ `--skip-llm`)* | `group 5` | `benchmarks/g5_e2e_llm/` |
| Group 6 — System Cost & Latency | `group 6` | `benchmarks/g6_cost_latency/` |
| Group 7 — SOTA 2025–2026 + `TVR-Gate` | `group 7` | `benchmarks/g7_sota_gate/` |

**ข้อควรระวัง:** กลุ่มต่างๆ ใช้ผลของกันและกัน เช่น `std_pipeline_prep` (Group 3) อ่านคำตอบของ `e2e_rag` (Group 5)
และ `chunk_robust` (Group 4) อ่านผลของ `fusion` / `fusion2` (Group 2)
`all` จึงไม่ได้รัน Group 0 → 7 ตรงๆ แต่สลับกลุ่มเมื่อจำเป็น (เลขขั้นใน `list` จึงกระโดดไปมาในแต่ละกลุ่ม)
ถ้ารัน `group N` เดี่ยวๆ ขั้นในกลุ่มอื่นที่มาก่อนต้องรันไปแล้ว

---

## ใช้ pip แทน uv

สร้าง virtualenv สองตัวแล้วติดตั้งแพ็กเกจของแต่ละ env:

```bash
python -m venv .venv-hf
python -m venv .venv-jina

# Windows
.venv-hf\Scripts\pip install -r benchmarks/envs/hf/requirements.txt
.venv-jina\Scripts\pip install -r benchmarks/envs/jina/requirements.txt

# Linux/macOS
.venv-hf/bin/pip install -r benchmarks/envs/hf/requirements.txt
.venv-jina/bin/pip install -r benchmarks/envs/jina/requirements.txt
```

GPU RTX 50-series (`sm_120`) ให้เติม `--extra-index-url https://download.pytorch.org/whl/cu128` ท้ายคำสั่ง `pip install`

แล้วบอกตัวรันว่า python ของแต่ละ env อยู่ไหน ทุกคำสั่งในข้อ 2 ใช้ได้เหมือนเดิม เช่น

```bash
python benchmarks/run_experiments.py all --python-hf .venv-hf/Scripts/python.exe --python-jina .venv-jina/Scripts/python.exe
```

หรือตั้งตัวแปร `TVR_PYTHON_HF` และ `TVR_PYTHON_JINA` ครั้งเดียว แล้วไม่ต้องใส่ `--python-*` อีก

---

## ทำไมมี 2 environment

โมเดลตระกูล Jina / Nomic (`jina-v2`, `jina-v3`, `nomic-v1.5`) ใช้ `trust_remote_code` ที่ต้องใช้ `transformers==4.43.4`
ส่วน Cross-Encoder, BM25 (`bm25s`) และ `SitEmb-Qwen3` ต้องใช้ `transformers>=4.48` จึงอยู่ env เดียวกันไม่ได้
ตัวรันรู้เองว่าแต่ละขั้นใช้ env ไหน (คอลัมน์ env ใน `list`)

| env | ไฟล์ | ใช้กับ |
|---|---|---|
| `hf` | `benchmarks/envs/hf/` | เตรียมข้อมูล, reranker, ให้คะแนนคำตอบ LLM, `insent_eval`, `sitemb_eval` |
| `jina` | `benchmarks/envs/jina/` | ทุกขั้นที่ encode ด้วยโมเดล embedding ตระกูล Jina / Nomic |

ที่เก็บข้อมูลและผลเปลี่ยนได้ด้วยตัวแปร `TVR_BENCH_DATA` และ `TVR_BENCH_RESULTS` (ค่าเริ่มต้น `benchmarks/data/`, `benchmarks/results/`)
