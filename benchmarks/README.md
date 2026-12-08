# `benchmarks/`: สคริปต์รันการทดลองทั้งหมด (Group 0 – Group 7)

โฟลเดอร์นี้มีแค่ **สคริปต์ที่ใช้รันการทดลอง** กับตัวรันรวม `run_experiments.py`
ข้อมูล (`data/`) และผลลัพธ์ (`results/`) ถูกสร้างขึ้นตอนรัน และไม่อยู่ใน git
(ผลที่ใช้เขียนรายงานเก็บไว้แยกที่ [`docs/results/`](../docs/results/) สำหรับเทียบกับผลที่รันใหม่)

```text
benchmarks/
├── run_experiments.py   # ตัวรันรวม: เลือกกลุ่ม / สคริปต์ แล้วเรียกใน env ที่ถูกต้องตามลำดับ
├── envs/
│   ├── hf/              # transformers >= 4.48: BM25, cross-encoder, ให้คะแนนคำตอบ LLM, SitEmb-8B
│   └── jina/            # transformers == 4.43.4: jina-v2 / jina-v3 / nomic (trust_remote_code)
├── common/              # paths.py (ที่อยู่ data / results), latechunk.py (harness ของ Late Chunking)
├── g0_data/             # ดาวน์โหลด + แปลงชุดข้อมูล, ตรวจ sha256 กับ data_manifest.txt
├── g1_late_chunking/    # Group 1: Late Chunking ช่วย / ทำร้ายเมื่อไหร่
├── g2_hl_pool_tvr/      # Group 2: HL-Pool + TVR (z-max)
├── g3_std_pipeline/     # Group 3: BM25 + dense + cross-encoder, TVR-Rerank (22 ชุด)
├── g4_chunking/         # Group 4: ความทนต่อวิธีตัด chunk 17 แบบ + เพดานการปรับขอบ
├── g5_e2e_llm/          # Group 5: คุณภาพคำตอบ LLM ครบวงจร (ต้องเปิด LM Studio)
├── g6_cost_latency/     # Group 6: ต้นทุน index + latency จริง
└── g7_sota_gate/        # Group 7: เทียบงาน 2025–2026 + TVR-Gate (นำร่อง)
```

## วิธีรัน (จาก root ของ repo)

```bash
python benchmarks/run_experiments.py all                  # ทุกขั้น รวมเตรียมข้อมูล (Group 0) ตามลำดับที่ถูกต้อง
python benchmarks/run_experiments.py list                 # ดูทุกขั้น แยกตามกลุ่ม พร้อมเลขขั้นและ env
python benchmarks/run_experiments.py data                 # เฉพาะ Group 0: เตรียมข้อมูล
python benchmarks/run_experiments.py group 2              # เฉพาะกลุ่มเดียว
python benchmarks/run_experiments.py all --from 42        # รันต่อจากขั้นที่ 42 (เลขจาก list)
python benchmarks/run_experiments.py all --from std_pipeline_prep   # หรือระบุชื่อสคริปต์
python benchmarks/run_experiments.py script chunk_robust run football   # สคริปต์เดียว (อาร์กิวเมนต์ส่งต่อให้สคริปต์)
```

ตัวเลือก: `--dry-run` (พิมพ์คำสั่งอย่างเดียว), `--skip-llm` (ข้ามขั้นที่ต้องใช้ LM Studio แล้วคัดลอกคำตอบ LLM ของการรันเดิมจาก `docs/results/` มาใช้แทน ขั้นให้คะแนนที่ตามมาจึงยังรันได้)
คู่มือทีละขั้นตั้งแต่ติดตั้ง: [`docs/REPRODUCE.md`](../docs/REPRODUCE.md)

- **Environment:** ค่าเริ่มต้นใช้ `uv run --project benchmarks/envs/<env>` (uv สร้าง env ให้เองครั้งแรก)
  ถ้าใช้ `pip` ให้สร้าง venv สองตัวจาก `envs/hf/requirements.txt` และ `envs/jina/requirements.txt`
  แล้วบอกตัวรันด้วย `--python-hf <path>` `--python-jina <path>` (หรือตัวแปร `TVR_PYTHON_HF` / `TVR_PYTHON_JINA`)
- **ลำดับสำคัญ:** หลายสคริปต์ใช้ embedding cache และไฟล์ผลของขั้นก่อนหน้า (`results/emb_cache/`)
  `all` จึงไม่ได้รันทีละกลุ่มจาก 0 ถึง 7 แต่รันตามรายการ `STEPS` ใน `run_experiments.py` ซึ่งสลับกลุ่มเมื่อขั้นไหนต้องใช้ผลของกลุ่มอื่น
  เช่น `std_pipeline_prep` (Group 3) อ่านคำตอบของ `e2e_rag` (Group 5) และ `chunk_robust` (Group 4) อ่านผลของ `fusion` / `fusion2` (Group 2)
  เลขขั้นใน `list` คือตำแหน่งใน `all` จึงกระโดดข้ามไปมาในแต่ละกลุ่ม
  ถ้ารัน `group N` เดี่ยวๆ ต้องมีผลของขั้นในกลุ่มอื่นที่มาก่อนอยู่แล้ว
- **ที่เก็บข้อมูล / ผล:** `benchmarks/data/`, `benchmarks/results/` (เปลี่ยนได้ด้วย `TVR_BENCH_DATA`, `TVR_BENCH_RESULTS`)
- **GPU ที่ใช้รายงานผล:** RTX 5070 Ti 16 GB; LLM (Group 5, 6): LM Studio ที่ `localhost:1234` โหลด `qwen3.8-27b`
- ถ้าแคชโมเดลไว้ครบแล้ว ตั้ง `HF_HUB_OFFLINE=1` เพื่อไม่ให้ดาวน์โหลดซ้ำ

## รันสคริปต์เองโดยไม่ผ่านตัวรัน

ทุกสคริปต์เป็น module ใน package `benchmarks` ต้องรันด้วย `-m` จาก root ของ repo:

```bash
uv run --project benchmarks/envs/jina python -m benchmarks.g2_hl_pool_tvr.head_local
```
