# `docs/results/`: ไฟล์ผลที่ใช้เขียนรายงาน (ฉบับเก็บถาวร)

ตัวเลขทุกจุดใน [`docs/EXPERIMENTS.md`](../EXPERIMENTS.md) มาจากไฟล์ในโฟลเดอร์นี้
ไฟล์เหล่านี้คือผลจากการรันจริงตอนทำวิจัย (RTX 5070 Ti) เก็บไว้ให้ตรวจตัวเลขได้โดยไม่ต้องรันใหม่ — **อย่าแก้ไฟล์ในนี้**

| ที่อยู่ | มาจาก |
|---|---|
| `*.json` | สคริปต์ใน `benchmarks/g*/` (ชื่อไฟล์ผล = ชื่อสคริปต์ หรือขึ้นต้นด้วยชื่อสคริปต์ เช่น `chunk_robust_football.json`) — ตารางว่ากลุ่มไหนใช้ไฟล์ไหนอยู่ท้าย `EXPERIMENTS.md` |
| `paper_reported.json` | ตัวเลขที่ paper อื่นรายงานไว้ (ไม่ใช่ผลที่เรารัน) ใช้ในตารางเปรียบเทียบ |
| `e2e_manual_review.json` | ผลการตรวจคำตอบ LLM ด้วยคน (Group 5, `football` 60 ข้อ) |
| `late_chunking_repro/table1.json` | ทำซ้ำ Table 1 ของ paper Late Chunking (Günther et al.) ก่อนเริ่มงาน |
| `gralc_repro/` | ทำซ้ำ GraLC-RAG ก่อนเริ่มงาน |

## เทียบผลที่รันใหม่กับฉบับนี้

`benchmarks/run_experiments.py` เขียนผลใหม่ลง `benchmarks/results/` (ไม่ทับโฟลเดอร์นี้) ชื่อไฟล์เดียวกัน จึงเทียบได้ตรงๆ:

```bash
git diff --no-index docs/results/head_local.json benchmarks/results/head_local.json
```

ขั้นที่ไม่ใช้ GPU / LLM (เช่น `e2e_score`) ควรได้ไฟล์ตรงกันทุกไบต์; ขั้นที่ encode บน GPU อาจต่างที่ทศนิยมท้ายๆ ตามรุ่น GPU / driver;
ขั้นที่ใช้ LLM ต่างได้มากกว่านั้นถ้าโมเดลใน LM Studio ไม่ใช่ตัวเดียวกัน
