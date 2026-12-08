# สรุปผลการทดลองทั้งหมดแยกตาม 7 กลุ่มหัวข้อ (`Group 1 – Group 7`)

เอกสารนี้รวบรวมผลการทดลองทั้งหมดของงานวิจัย **Two Views of a Chunk (`naive` + `N2`)** จัดหมวดหมู่ตามคำถามวิจัย (`RQ1–RQ4`) เพื่อให้อ่านและนำไปอ้างอิงในบทที่ 4–5 ของเล่มรายงานได้ทันที (ตัวเลขทุกจุดตรงกับไฟล์ JSON ใน `benchmarks/std_rag_bench/results/`)

## สารบัญกลุ่มการทดลอง

| กลุ่ม | หัวข้อหลัก | คำถามวิจัย | ข้อสรุปสั้น |
|---|---|---|---|
| **1** | [Diagnosis of Late Chunking](#group-1-diagnosis-of-late-chunking) | `RQ1–RQ2` | Late chunking ทั้งฉบับทำให้ embedding กลืนกัน (`0.755 → 0.976`) |
| **2** | [Bounded Context (N2) & Dual-View z-max](#group-2-bounded-context-n2-and-dual-view-z-max) | `RQ3` | `z(naive, N2)` กู้บริบทที่ขาดโดยไม่ทำร้ายชุดครบในตัว |
| **3** | [Standard Hybrid + Cross-Encoder Pipeline](#group-3-standard-hybrid-and-cross-encoder-pipeline) | `RQ3–RQ4` | `STD+ours+zsum(c, n2)` ชนะ `+8.9` (BGE) และ `+10.9` (GTE, 16/0) บน 22 ชุด |
| **4** | [Chunking Strategy Robustness & Boundary Ceiling](#group-4-chunking-strategy-robustness-and-boundary-ceiling) | `RQ3` | ผ่านเกณฑ์ความทน `17 / 17` วิธีตัด chunk เมื่อ reranker รับ `1024` token |
| **5** | [End-to-End LLM Answer Quality](#group-5-end-to-end-llm-answer-quality) | `RQ4` | `insurance` ตอบตัวเลขถูกเพิ่มจาก `19.2% → 99.2%`, `football` ไม่ทราบลด `48% → 23%` |
| **6** | [System Cost & Real-World Latency](#group-6-system-cost-and-real-world-latency) | `RQ4` | โหมดเบา `STD+ours` เพิ่มเวลาก่อน LLM เพียง `+0.3 ms`; พื้นที่ `2×` |
| **7** | [2025–2026 SOTA Comparisons & Pilot Auto-Gate Extension](#group-7-2025-2026-sota-comparisons-and-pilot-auto-gate-extension) | `RQ4 / ต่อยอด` | `Auto-Gate + Disk SQ4 mmap` (`0.57B`) ได้ `78.11–78.65` (`3.1–4.5 ms`) แซง `SitEmb-8B` |

---

## Group 1: Diagnosis of Late Chunking

**เป้าหมาย (`RQ1–RQ2`):** ตอบว่า Late Chunking แบบอ่านทั้งเอกสารช่วยหรือทำร้ายการค้นหา chunk เมื่อไหร่ และเกิดจากกลไกใด  
**การตั้งค่า:** ทดสอบบน QASPER (ค้นภายใน paper), NitiBench-CCL (กฎหมายไทย 5,127 มาตรา), BEIR, และ ConTEB 5 ชุดแรก ด้วย `jina-v2-small (J2s)`, `jina-v2-base`, `jina-embeddings-v3 (J3)`, และ `multilingual-e5-base (mE5)`

### ผลหลัก: ทำร้ายเมื่อ chunk ครบในตัว vs ช่วยเมื่อ chunk ขาดบริบท

| ชุดข้อมูล | ลักษณะข้อมูล / ตัววัด | โมเดล | `naive` | `±32` | `late` ทั้งเอกสาร |
|---|---|---|---|---|---|
| QASPER (paragraph) | ครบในตัว (`EvRecall@500`) | J3 | **0.561** | – | 0.463 |
| QASPER (paper สั้น) | ครบในตัว (`MRR@10`) | J2s / J2b / J3 | **0.446 / 0.455 / 0.422** | – | 0.380 / 0.333 / 0.304 |
| NitiBench (กฎหมายไทยทั้งคลัง) | ครบในตัว (`MRR@10`) | J3 | **0.688** | – | 0.291 |
| ConTEB `football` | ขาดชื่อนักเตะต้นเอกสาร (`nDCG@10`) | J3 | 26.0 | 22.8 | **53.6** |
| ConTEB `geography` | ขาดชื่อเมืองต้นเอกสาร (`nDCG@10`) | J3 | 54.3 | 58.8 | **90.3** |
| ConTEB `insurance` | ขาดบริบทใน chunk ข้างเคียง (`nDCG@10`) | J3 | 14.0 | **100.0** | 25.6 |
| ConTEB `covid-qa` | ครบในตัว (`nDCG@10`) | J3 | **51.5** | 44.1 | 23.6 |
| ConTEB `narrative-qa` | ครบในตัว (`nDCG@10`) | J3 | **74.0** | 71.7 | 53.9 |

**การวัดกลไก (NitiBench กฎหมายสั้นที่ใส่ทั้งฉบับใน window ได้, `J3`):**

| ระดับบริบทที่เห็นตอน encode | `MRR@10` | ค่า cosine เฉลี่ยระหว่างมาตราติดกัน |
|---|---|---|
| มาตราตัวเองเท่านั้น (`late-self`) | **0.764** | 0.755 |
| รอบข้าง `±1` มาตรา | 0.587 | 0.912 |
| กฎหมายทั้งฉบับ (`late-law`) | 0.395 | **0.976** |

### ข้อค้นพบสำคัญ
1. **การกลืนกันของ Embedding (Embedding Collapse):** ยิ่งให้บริบทกว้างเกินจำเป็น เวกเตอร์ของทุก chunk ในเอกสารเดียวกันยิ่งวิ่งเข้าหากัน (cosine `0.755 → 0.976`) จนแยกมาตราที่ถูกต้องไม่ออก และการแก้หลัง encode (ผสมเวกเตอร์, หักค่าเฉลี่ยเอกสาร, เลือก layer กลาง) กู้ไม่คืน
2. **หลักการออกแบบที่สรุปได้:** *"บริบทที่ดีที่สุดคือบริบทที่มีข้อมูลที่ chunk ขาด"* — ขาดข้อมูลต้นเอกสารต้องเห็นหัวเอกสาร, ขาดจาก chunk ข้างๆ ต้องเห็น `±32`, ถ้าครบในตัวไม่ต้องเติมบริบทเลย
3. **Baseline มาตรฐาน (`QASPER` / `NitiBench`):** BGE-M3 ทำได้ดีที่สุดใน baseline เดี่ยว (`QASPER Recall@5 = 0.603`, `NitiBench MRR@10 = 0.741`) เหนือ BM25 (`0.485 / 0.617`) และ Hybrid RRF (`0.574 / 0.713`)

**คำสั่งรันซ้ำ (จาก `benchmarks/std_rag_bench/`):**
```bash
.venv/Scripts/python.exe exp/01_baseline/run_bench.py
../paper_repro/.venv/Scripts/python.exe exp/01_baseline/diag_late_niti.py
../paper_repro/.venv/Scripts/python.exe exp/03_conteb_fusion/conteb_eval.py
```

---

## Group 2: Bounded Context (N2) and Dual-View z-max

**เป้าหมาย (`RQ3`):** ออกแบบวิธีเติมบริบทจำกัดแบบไม่ใช้ LLM และไม่ fine-tune ที่กู้บริบทที่ขาดได้โดยไม่ทำร้ายเอกสารปกติ  
**นิยามวิธีหลัก:**
- **การป้อนข้อมูล `N2`:** `[CLS] + instr + หัวเอกสาร (H token) + [SEP] + chunk (±m token) + [SEP]` (โดย `H = 128` สำหรับ `J3`, `64` สำหรับ `J2s/mE5`, และ `m = 32`; ถ้าซ้อนทับหัวเอกสารให้ใช้ช่วงต่อเนื่องจากต้นเอกสาร) แล้ว **mean-pool เฉพาะ token ของตัว chunk เท่านั้น**
- **การรวมคะแนน `z(naive, N2)`:** คำนวณ z-score ต่อ query ของคะแนน index `naive` และ `N2` แล้วเอาค่าสูงสุด `max(z_naive, z_N2)` (สำหรับคลังใหญ่ ใช้ตัวอย่างสุ่ม `1,000` เวกเตอร์ประมาณ `mean / std`)

### ผลหลัก: แยกชุดเลือกค่า (`A`), Held-out (`B`, `C`), และชุดล็อกก่อนรัน (`D`)

| กลุ่มการทดลอง | จำนวน | `naive` | `N2` | `P-pool` | **`z(naive, N2)`** | `z(n, P-pool)` | Regret เฉลี่ย / มากสุดของ `z(n, N2)` |
|---|---|---|---|---|---|---|---|
| **A: เลือกค่า** (`BEIR`, `ConTEB 5`, `NitiBench`) | 19 | 44.2 | 61.4 | 53.1 | **63.4** | 54.0 | 0.91 / 5.28 |
| **B: Held-out ConTEB** (`10` ชุด × `J2s/J3`) | 20 | 55.6 | 68.8 | 69.6 | 66.3 | **66.7** | 3.41 / 14.84 |
| **C: Held-out ที่คาดว่า `naive` ดีกว่า** (`WangchanX`, `QASPER`, `mldr`) | 5 | 61.3 | 52.7 | 56.3 | 61.1 | **61.2** | 0.15 / 1.53 |
| **D: ชุดไม่เคยดูเลย (ล็อกค่าก่อนรัน)** | 9 | 64.2 | 59.8 | 59.4 | **65.6** | – | **−0.47 / 1.99** (แย่สุด −2.0) |

*(หมายเหตุ: Regret = `max(naive, X) − z(naive, X)`)*

**ยืนยันเพิ่มเติม (`CRAwLeR-DK` และโมเดลที่ใหญ่/แรงขึ้น):**
- **`CRAwLeR-DK` (กฎหมายเดนมาร์ก 7 ฉบับ ≥ 32k tokens, `158` คำถามที่ข้อมูลอยู่ chunk ข้างๆ):** `J3 naive = 10.4` (`R@10 25.3`) → `±32 = 21.1` (`41.8`) → `N2 = 22.9` (`42.4`) → **`z(naive, N2) = 19.5` (`R@10 41.8`)** — พิสูจน์ว่า `±32` จำเป็นจริงเมื่อเอกสารยาวเกินที่หัวเอกสารจะช่วย
- **ข้ามโมเดลที่แรงขึ้น (`nomic-embed-text-v1.5`, `multilingual-e5-large`):** `z(naive, N2)` ชนะ `naive` เฉลี่ย **`+21.6`** และ **`+14.7`** จุด ตามลำดับ (แย่กว่า `naive` ไม่เกิน `2.5` จุด)
- **ทำไม `z-max` ถึงเหนือกว่า Cosine ตรงๆ / `RRF` (กลุ่ม A 19 การทดลอง):** เสียเฉลี่ยเทียบ oracle (`max(naive, N2)`) ของ `z-max` คือ **`0.9`** (vs `cosine max = 4.9`, `RRF = 10.7`, `z-sum = 2.4`, `naive = 20.2`)

### ข้อค้นพบสำคัญ
1. **การ pool เฉพาะ token ของ chunk (`P-pool` / `N2`) คือกุญแจสำคัญ:** เหนือกว่าการต่อหัวเอกสารเป็นข้อความ (`P-text`) ชัดบนชุดที่ chunk ครบในตัว (`NitiBench J3`: `65.8 vs 46.0`; `narrative-qa`: `63.2 vs 53.0`)
2. **`±32` ทำหน้าที่เป็นประกันภัย:** จ่ายราว `0.4` จุดเฉลี่ยบน held-out แต่ช่วยกู้ `insurance` (`13 → 86`) และ `CRAwLeR-DK` ได้เป็นเท่าตัว
3. **จุดอ่อนที่ค้นพบ (`first_gap` & `re-N2`):** บนชุดชีวประวัติ (`scientists`, `physicists`) `naive` มักให้คะแนน chunk แรกที่มีชื่อ entity โดดเด่นจน `z-max` เลือกแทน chunk เนื้อหาที่ถูกในเอกสารเดียวกัน — กฎเสริม `first_gap ≥ 0.30 → re-N2` ผ่านการยืนยันข้ามโมเดล `63` การทดลอง (`67.5 → 68.1`) แต่ขอบยังชิดกับ `mldr` (`0.003`) จึงจัดเป็น **ตัวเลือกเสริม**

**คำสั่งรันซ้ำ:**
```bash
../paper_repro/.venv/Scripts/python.exe exp/03_conteb_fusion/head_local.py
../paper_repro/.venv/Scripts/python.exe exp/03_conteb_fusion/fusion3.py
../paper_repro/.venv/Scripts/python.exe exp/03_conteb_fusion/fusion_topn.py
../paper_repro/.venv/Scripts/python.exe exp/05_rule_extend/zpool.py
../paper_repro/.venv/Scripts/python.exe exp/05_rule_extend/groupD.py
../paper_repro/.venv/Scripts/python.exe exp/05_rule_extend/crawler_eval.py
../paper_repro/.venv/Scripts/python.exe exp/05_rule_extend/strong_models.py
```

---

## Group 3: Standard Hybrid and Cross-Encoder Pipeline

**เป้าหมาย (`RQ3–RQ4`):** ทดสอบว่าการนำแนวคิด Two-Views เข้าสู่ **Production Pipeline มาตรฐาน** (`BM25 + Dense → RRF top-50 → Cross-Encoder`) ให้ผลดีขึ้นเพียงใด  
**การตั้งค่า:** 22 ชุดข้อมูล (ConTEB + NitiBench + WangchanX + QASPER + CRAwLeR-DK, ≤ 500 คำถาม/ชุด), Dense `jina-v3`, Rerankers 2 ตัวต่าง family: `BAAI/bge-reranker-v2-m3` และ `Alibaba-NLP/gte-multilingual-reranker-base`

### ผลหลักข้าม 22 ชุดข้อมูล (`nDCG@10 × 100`)

| Pipeline (`bge-reranker-v2-m3`) | เฉลี่ย 22 ชุด | Δ เทียบ `STD` | ชนะ / แพ้ (95% CI) | `football` | `insurance` | ไทย (`WangchanX` / `NitiBench`) |
|---|---|---|---|---|---|---|
| `D-naive` (Dense เปล่า) | 56.7 | −13.0 | – | – | – | – |
| `D-z` (`z(naive, N2)` เดี่ยว) | 68.1 | −1.6 | 5 / 9 | 65.9 | **86.0** | 67.1 / 72.7 |
| **`STD`** (`BM25 + D-naive → RRF → CE chunk`) | 69.7 | – | – | 37.3 | 14.6 | **79.0 / 84.9** |
| **`STD + ours`** (โหมดเบา: เปลี่ยนเฉพาะ Dense) | 70.6 | +0.8 | 4 / 0 | – | – | – |
| `STD + ours + zR` (`zmax(chunk, head+chunk)`) | 74.4 | +4.6 | 14 / 1 | 63.1 | 10.6 | 78.5 / 84.5 |
| `STD + ours + zmax(c, n2)` (ล็อก ±32) | 76.3 | +6.5 | 14 / 2 | 61.8 | 70.8 | 77.6 / 83.5 |
| **`STD + ours + zsum(c, n2)`** ⭐ | **78.7** | **+8.9** | **15 / 0** | **71.3** | 77.5 | 78.9 / 84.2 |

**ยืนยันแบบล็อกสมมติฐานล่วงหน้าข้าม Reranker ตัวที่สอง (`gte-multilingual-reranker-base`):**

| Reranker | `H1`: `zsum(c, n2) − STD` (ชนะ / แพ้) | `H2`: `zsum(c, n2) − zmax(c, h)` (ชนะ / แพ้) | ผลตัดสิน |
|---|---|---|---|
| `BAAI/bge-reranker-v2-m3` | **+8.92** (`15 / 0`) | **+4.31** (`5 / 1`) | **ยืนยัน (H1 + H2)** |
| `Alibaba-NLP/gte-multilingual-reranker-base` | **+10.86** (`16 / 0`) | **+4.50** (`7 / 2`) | **ยืนยัน (H1 + H2)** |

**Ablation ตัว Dense ใน Hybrid Pipeline:**
- ที่ `zsum(c, n2)` การใช้ Dense ที่มีบริบทดีกว่า Dense เปล่าอย่างมีนัยสำคัญ (`78.68 vs 77.20`)
- แต่ **`N2` ล้วน (78.75) ไม่ด้อยกว่า `z(naive, N2)`** เมื่อมี `BM25 + Reranker` (ยืนยันข้าม `gte` ด้วยขอบไม่ด้อยกว่า `-0.5`: ส่วนต่าง `-0.12`, 95% CI `-0.32 ถึง +0.10`) เพราะ BM25 ช่วยเก็บผู้สมัครที่ครบในตัวใน Top-50 แล้ว (ในระบบไม่มี BM25 ยังต้องใช้ `z-max`)

### ข้อค้นพบสำคัญ
1. **`STD` มาตรฐานไม่แก้ missing context:** `STD` พังบน `insurance` (`14.6`) และ `football` (`37.3`) เพราะทั้ง BM25 และ Cross-Encoder เห็นแค่ข้อความ chunk
2. **เปลี่ยนแค่ Dense (`STD+ours`) ได้น้อย (`+0.8`)** เพราะ RRF เจือจางและ Cross-Encoder เรียงใหม่ทับ — กำไรก้อนใหญ่เกิดจาก **ใส่หลัก Two-Views ลงที่ Reranker ด้วย**
3. **รวม Reranker ด้วย `z-sum` ดีกว่า `z-max`:** `zsum(c, n2)` บังคับให้ทั้งมุมมอง chunk เปล่าและ `N2` เห็นพ้องกัน ช่วยลดปัญหา chunk สถิตินักเตะคนอื่นลากคะแนนผิด (`+8.9` BGE, `+10.9` GTE, **แพ้ 0 จาก 22 ชุด**)

**คำสั่งรันซ้ำ:**
```bash
../paper_repro/.venv/Scripts/python.exe exp/07_std_pipeline/std_pipeline_prep.py
.venv/Scripts/python.exe exp/07_std_pipeline/std_pipeline.py
.venv/Scripts/python.exe exp/07_std_pipeline/rerank_long.py
.venv/Scripts/python.exe exp/07_std_pipeline/rerank_fusion.py 1024
.venv/Scripts/python.exe exp/07_std_pipeline/rerank_confirm.py
.venv/Scripts/python.exe exp/07_std_pipeline/dense_ablation.py
.venv/Scripts/python.exe exp/07_std_pipeline/dense_confirm_gte.py
```

---

## Group 4: Chunking Strategy Robustness and Boundary Ceiling

**เป้าหมาย (`RQ3`):** ทดสอบว่าข้อสรุปยังเป็นจริงหรือไม่เมื่อเปลี่ยนวิธีและขนาดการตัด chunk หลากหลายรูปแบบ และเทียบกับเพดานของการปรับขอบ chunk (RL chunking)  
**การตั้งค่า:** ทดสอบ `17` วิธีตัด chunk (fixed size 64/128/256/512, sentence, paragraph, structure-aware, semantic splitting) บน 6 ชุดหลัก (`football`, `geography`, `insurance`, `covid-qa`, `narrative-qa`, `NitiBench`), และสร้าง `QESChunker` ใหม่บน QASPER เพื่อวัดเพดานการปรับขอบ

### ผลหลัก

| การทดสอบความทน / เพดานขอบ | ผลลัพธ์ที่วัดได้ | ข้อสรุป |
|---|---|---|
| **Dense `z(naive, N2)` ข้าม `17` วิธีตัด chunk** | ผ่านเกณฑ์ไม่แพ้ `naive` **ครบ `17 / 17` แบบ** (`N2` เดี่ยวผ่านแค่ `4 / 17`) | กลไก `z-max` กันพังได้ทุกวิธีตัด chunk |
| **Pipeline `STD+ours+zsum` (`max_len = 512`)** | ผ่าน `15 / 17` แบบ *(ไม่ผ่าน `fix512` และ `para` เพราะ chunk ยาวถูกตัดท้าย)* | พบคอขวดจาก `512` token limit ของ reranker |
| **Pipeline `STD+ours+zsum` (`max_len = 1024`)** | **ผ่านครบ `17 / 17` แบบ** *(fix512 และ para ผ่านทั้งคู่)* | วิธีหลักทนต่อการตัด chunk ทุกแบบเมื่อขยาย context เป็น 1024 |
| **ความจำเป็นของ Dense `N2` ที่วิธีตัดต่างๆ** | ช่วยเหนือ `STD+zsum(naive)` ใน **`17 / 17` แบบ** (`+0.2` ถึง `+9.5` จุด) | ยิ่ง chunk เล็ก ยิ่งต้องการ Dense `N2` |
| **เพดานการปรับขอบ (`QESChunker` บน QASPER `EvRecall@300`)** | Oracle `+2.4–2.5` (ใช้จริงไม่ได้), CV แบบยุติธรรม **`−0.2 ถึง −0.6`** (ns) | ขอบย่อหน้าเดิมเกือบดีสุด; **การปรับขอบกับเติมบริบทแก้คนละปัญหา** |

**คำสั่งรันซ้ำ:**
```bash
../paper_repro/.venv/Scripts/python.exe exp/08_chunking/chunk_robust.py
.venv/Scripts/python.exe exp/08_chunking/chunk_rerank.py
.venv/Scripts/python.exe exp/08_chunking/chunk_rerank_ext.py
../paper_repro/.venv/Scripts/python.exe exp/06_analysis/qes_chunker.py
```

---

## Group 5: End-to-End LLM Answer Quality

**เป้าหมาย (`RQ4`):** พิสูจน์ว่าคะแนน retrieval ที่ดีขึ้นส่งผลถึงคำตอบของ LLM จริงหรือไม่  
**การตั้งค่า:** ส่ง `top-5` จากการค้นให้ `qwen3.8-27b` (local LM Studio, `temperature=0`, ปิด reasoning) ตอบโดยอ้างอิง context เท่านั้น วัดทั้งแบบสุ่มตรวจด้วยมือ (`60` ข้อ/ชุด) และแบบประเมินอัตโนมัติขนาดใหญ่ (`120` คำถามใหม่/ชุด และ `572` ข้อบน `covid-qa`)

### ผลหลัก: คุณภาพคำตอบปลายทาง (`qwen3.8-27b`)

| ชุดข้อมูล (ตัววัด) | บริบทที่ส่งให้ LLM | `D-naive` | `D-z` (`z-max`) | **`STD`** | **`STD+ours+zsumN2`** | Δ เทียบ `STD` / `naive` (95% CI) |
|---|---|---|---|---|---|---|
| `football` (`120` Qs, `Support F1` / ไม่ทราบ%) | chunk เปล่า | 0.114 (`48%`) | **0.170** (`23%`) | 0.106 (`42%`) | *(zR: 0.156, `18%`)* | **+0.056** (`D-z` vs `naive`) / **+0.050** (`zR` vs `STD`) |
| `insurance` (`120` Qs, **ตอบตัวเลขถูก**) | chunk เปล่า | – | – | 0.000 | 0.008 | +0.008 (ต่างแค่ส่ง chunk) |
| `insurance` (`120` Qs, **ตอบตัวเลขถูก**) ⭐ | **หัว + `±32` + chunk** | – | – | **0.192 (`19%`)** | **0.992 (`99%`)** | **+0.800 (+0.725, +0.875)**, ดีขึ้น 96 / แย่ลง 0 |
| `squad` (`120` Qs, `F1`) | chunk เปล่า / `+±32` | – | – | 0.405 / 0.451 | 0.430 / 0.449 | +0.025 (ns) / −0.002 (ns) |
| `covid-qa` (`572` Qs, `F1`) | chunk เปล่า | – | – | **0.473** | 0.469 | −0.003 (−0.017, +0.010, ns) |
| `NitiBench` (`120` Qs, `F1`) | chunk เปล่า | **0.449** (`8%`) | 0.440 (`8%`) | 0.462 (`7%`) | *(zR: **0.472**, `7%`)* | −0.009 (ns) / +0.010 (ns) |

### ข้อค้นพบสำคัญ
1. **ลดคำตอบผิดอย่างมั่นใจ (Confident Hallucination):** บน `football` (60 ข้อตรวจมือ) `naive` ตอบผิดอย่างมั่นใจ **11 ข้อ** (เอาสถิตินักเตะคนอื่นมาตอบ) ในขณะที่ `z(naive, N2)` เหลือ **1 ข้อ** และตอบถูก `46 vs 17` จาก `49` ข้อที่คำตอบต่างกัน
2. **ปัญหา missing context ต้องแก้ทั้งตอนค้น *และ* ตอนตอบ:** บน `insurance` (`120` ข้อ) `zsumN2` ดึง chunk เฉลยได้ `98%` แต่ถ้าส่งแค่ chunk เปล่า LLM ยังตอบ "ไม่ทราบ" `82%` เพราะชื่อประเทศอยู่นอกตาราง — เมื่อส่ง `±32` ให้ LLM ด้วย สัดส่วนคำตอบตัวเลขที่ถูกต้องพุ่งจาก **`19.2% → 99.2%`** (ในขณะที่ `STD` ส่ง `±32` ให้ LLM ก็ได้แค่ `19.2%` เพราะด่านค้นดึง chunk เฉลยติดมาแค่ `17%`)
3. **ไม่เสียบนชุดครบในตัว:** บน `covid-qa` ครบ 572 คำถาม ไม่มีความต่างอย่างมีนัยสำคัญเทียบ `STD` (`−0.003`, CI คร่อม 0)

**คำสั่งรันซ้ำ (ต้องเปิด LM Studio `qwen3.8-27b` ที่ `localhost:1234`):**
```bash
../paper_repro/.venv/Scripts/python.exe exp/04_e2e/e2e_rag.py
../paper_repro/.venv/Scripts/python.exe exp/04_e2e/e2e_big.py
../paper_repro/.venv/Scripts/python.exe exp/04_e2e/e2e_more.py
```

---

## Group 6: System Cost and Real-World Latency

**เป้าหมาย (`RQ4`):** วัดต้นทุนจริงด้านพื้นที่จัดเก็บ, เวลาสร้าง index, และ latency ต่อคำถามทีละข้อ (single-user) บน RTX 5070 Ti  
**การตั้งค่า:** วัดเวลา build index จริงและวัด end-to-end latency บน `876` คำถาม (rerank) + `120` คำถาม/แบบ (`qwen3.8-27b`)

### ผลหลัก: ต้นทุนพื้นที่ + เวลา

| โหมดระบบ | พื้นที่ Index | เวลา Index เทียบ `naive` | Retrieval `p50` (`bge` / `gte`) | E2E รวม LLM `p50` (`bge`) | ส่วนต่างรายคำถามเทียบ `STD` |
|---|---|---|---|---|---|
| **`STD`** (มาตรฐาน) | `1×` + BM25 | `1.0×` | `213 ms` / `135 ms` | `1,159 ms` | – |
| **`z(naive, N2)` (Dense เดี่ยว)** | **`2×`** | `2.5–3.8×` *(ไม่มี LLM)* | เพิ่ม `< 0.25 ms` | – | เบาสุด (ไม่ต้องมี Reranker) |
| **`STD + ours` (โหมดเบา: Dense เท่านั้น)** | **`2×`** + BM25 | `2.5–3.8×` | **`+0.3 ms`** ทั้ง 2 reranker | `+0.1%` (`+1 ms` มัธยฐาน) | **ผ่านเกณฑ์ `< 10%` ชัดเจน** |
| **`STD + ours + zsumN2` (โหมดเต็ม, chunk เปล่า)** | `2×` + BM25 | `2.5–3.8×` | `432 ms` / `243 ms` | `1,425 ms` | **+16.9%** *(เกินเกณฑ์ `< 10%` เพราะ rerank 2 รอบ)* |
| **`STD + ours + zsumN2` (+ ส่งบริบทให้ LLM)** | `2×` + BM25 | `2.5–3.8×` | `432 ms` / `243 ms` | – | **+73.6%** *(prompt ยาวขึ้น)* |

### ข้อค้นพบสำคัญ
1. **Indexing ไม่ต้องง้อ LLM:** การ encode `N2` ช้ากว่า `naive` `1.5–2.8×` (รวม index 2 ชุด = `2.5–3.8×`) ซึ่งเร็วกว่าวิธีที่ใช้ LLM สร้างบริบทมาก (paper ConTEB รายงาน `1,891 ms` ต่อเอกสาร)
2. **เลือกได้ตามงบเวลา:** โหมดเบา (`STD+ours`) เพิ่มเวลาก่อนถึง LLM แค่ **`+0.3 ms`** ส่วนโหมดเต็ม (`zsumN2`) ต้องจ่าย Cross-Encoder รอบที่สอง (+`16.9%` E2E) ซึ่งเป็นแรงจูงใจให้พัฒนางานต่อยอดใน **Group 7**

**คำสั่งรันซ้ำ:**
```bash
../paper_repro/.venv/Scripts/python.exe exp/06_analysis/cost_bench.py
.venv/Scripts/python.exe exp/07_std_pipeline/latency_bench.py
.venv/Scripts/python.exe exp/07_std_pipeline/latency_light.py
```

---

## Group 7: 2025-2026 SOTA Comparisons and Pilot Auto-Gate Extension

**เป้าหมาย (`RQ4 & Future Work`):** (ก) เปรียบเทียบงานล่าสุดปี 2025–2026 ทั้งสาย **ต้อง train** (`InSeNT`, `SitEmb-8B`) และ **ไม่ train** (`Evidence Fragmentation`, `Beyond the Final Embedding`) และ (ข) ศึกษานำร่องแก้คอขวด latency ของ Cross-Encoder ด้วย `Auto-Gate + Disk SQ4 mmap` บน benchmark ร่วม 6 ชุด (`ConTEB 5 + NitiBench`, `jina-v3` 0.57B)

### ผลหลัก: เทียบ SOTA และวิธีนำร่อง `Auto-Gate` (`nDCG@10` ConTEB 5 / `MRR@10` NitiBench)

| วิธี | ลักษณะ / ขนาดโมเดล | เฉลี่ย ConTEB 5 | เฉลี่ยทั้ง 6 ชุด | พื้นที่ VRAM / Disk | เวลาค้น (`p50`) |
|---|---|---|---|---|---|
| `Naive` (`jina-v3`) | Training-free (`0.57B`) | 43.94 | 48.08 | VRAM `1×` / Disk `0` | `< 1 ms` |
| `Frag_SpanScore` / `Frag_MultiRep_zmax` | Training-free (`±1` neighbor, [Aloteibi 2026]) | 43.5 / 51.1 | 46.4 / 53.6 | VRAM `1×` / `2×` | `< 1 ms` |
| `BeyondFinal FP16` / `SQ4` | Training-free (`0.57B`, [Luo et al. 2026]) | 52.1 / 52.0 | 56.4 / 56.4 | VRAM `80–180×` / `21–45×` | `~0.4–1.9 ms` |
| `SitEmb-v1.5-Qwen3` (`res0.5` / `zmax`) | LoRA-trained **`8B`** (4-bit) | 77.1 / 77.6 | 77.4 / 77.8 | 8B + `2×`; index `8,608s` (~2.4 ชม.) | หนักที่ query 8B |
| **ของเรา (แกนหลัก): `z(naive, N2)`** | Training-free (`0.57B`) | **73.43** | **72.56** | VRAM **`2×`** / Disk `0` | `< 1 ms` |
| **ของเรา (นำร่อง): `Auto-Gate + Disk SQ4 mmap`** (`K=50`/`100`) ⭐ | Training-free (`0.57B`) | **78.65 / 79.11** | **78.11 / 78.65** | VRAM **`2×`** + Disk flat `SQ4` | **`3.13–4.54 ms`** |
| **ของเรา (นำร่อง Zero-Disk): `Online BF16 K=20`** | Training-free (`0.57B`) | 78.09 | 77.52 (`ConfGate`: `77.01`, skip `34.4%`) | VRAM **`2×`** / Disk **`0`** | `195.1–207.5 ms` |

*(ส่วน `InSeNT` [Conti et al., EMNLP 2025]: วิธีไม่เทรนของเรา `jina-v3 z(n, N2)` ได้สูงกว่า checkpoint ที่ปล่อยมา `4 / 5` ชุด เช่น `football 65.1 vs 25.4`, `insurance 88.8 vs 44.3` — แต่ตัวเลขใน paper ของ InSeNT ทำซ้ำไม่ได้จาก weights ที่ปล่อย)*

### ข้อค้นพบสำคัญ
1. **แม้โมเดล `8B` ที่เทรนเฉพาะ (`SitEmb-Qwen3`) ยังต้องผสม `chunk` เปล่า:** `SitEmb-ctx` ตกบน `covid-qa` (`−3.6`) และ `niti` (`−1.5`); และบน `football` ตัวไม่เทรน `z(n, N2)` (`65.1`) ยังชนะ `SitEmb-res0.5` (`58.4`) เพราะหน้าต่างสมมาตร `1,536` token เอื้อมไม่ถึงชื่อนักเตะต้นเอกสาร
2. **SOTA ปี 2026 ยังไม่แก้ missing doc-head:** ทั้ง `Fragmentation2026` (`football 18.3`) และ `BeyondFinal2026` (`football 27.1`, `insurance 14.4`) ไม่เห็นหัวเอกสารและ `BeyondFinal` กิน index ถึง `21–180×`
3. **นำร่อง `Auto-Gate + Disk SQ4 mmap` ชนะ 8B ที่เทรนมา:** ใช้สัญญาณ `margin(q) = mean(z_n2[top10] - z_naive[top10]) > 0` สลับ `N2Tok` กับ `NaiveTok` ใน Stage-2 แล้วอ่าน Per-Dim `SQ4` จากไฟล์ flat บน SSD (`mmap`) — ดันโมเดล `0.57B` ขึ้นเป็น **`78.11–78.65`** (`3.1–4.5 ms`, `VRAM 2×`), ชนะ `SitEmb-8B` (`77.4–77.8`) โดยไม่ต้องเทรนและไม่ต้องใช้ Cross-Encoder *(ขอบเขต: ทดลองนำร่องบน 6 ชุด / โมเดลเดียว; งานอนาคต: ขยายครบ 22 ชุด และทดสอบ cold NVMe I/O)*

**คำสั่งรันซ้ำ:**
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

## Appendix: Script & Result Traceability (`Group 1 – Group 7`)

| กลุ่ม | สคริปต์หลัก (`benchmarks/std_rag_bench/exp/`) | ไฟล์ผลลัพธ์หลัก (`results/`) |
|---|---|---|
| **Group 1** | `01_baseline/{run_bench,chunking_bench,diag_late_niti,size_sweep}.py`, `03_conteb_fusion/conteb_eval.py`, `02_late_window/{bounded_late,path_b}.py` | `qasper.json`, `nitibench.json`, `diag_late_niti.json`, `conteb_eval.json`, `size_sweep.json` |
| **Group 2** | `03_conteb_fusion/{head_local,fusion3,fusion_topn,heldout,heldout2}.py`, `05_rule_extend/{prefix_baseline,zpool,groupD,crawler_eval,strong_models}.py`, `06_analysis/{corpus_select,validate_rule}.py` | `head_local.json`, `fusion3.json`, `fusion_topn.json`, `zpool.json`, `groupD.json`, `crawler_eval.json`, `strong_models.json`, `validate_rule.json` |
| **Group 3** | `07_std_pipeline/{std_pipeline_prep,std_pipeline,rerank_long,rerank_fusion,rerank_confirm,dense_ablation,dense_role,dense_confirm_gte}.py` | `std_pipeline.json`, `std_pipeline2.json`, `rerank_fusion.json`, `rerank_confirm.json`, `dense_ablation.json`, `dense_confirm_gte.json` |
| **Group 4** | `08_chunking/{chunk_methods,chunk_robust,chunk_rerank,chunk_rerank_ext}.py`, `06_analysis/qes_chunker.py` | `chunk_robust.json`, `chunk_rerank.json`, `chunk_rerank_ext.json`, `qes_chunker.json` |
| **Group 5** | `04_e2e/{e2e_rag,e2e_score,e2e_big,e2e_big_score,e2e_more}.py`, `07_std_pipeline/{std_pipeline_e2e,std_pipeline_score,covid_drop}.py` | `e2e_scores.json`, `e2e_big_scores.json`, `e2e_more_scores_n2.json`, `std_pipeline2_scores.json`, `covid_drop.json` |
| **Group 6** | `06_analysis/cost_bench.py`, `07_std_pipeline/{latency_bench,latency_light}.py` | `cost_bench.json`, `latency_bench.json`, `latency_light.json` |
| **Group 7** | `05_rule_extend/{insent_eval,sitemb_eval,beyondfinal_eval,n2_beyondfinal,n2_upgrades,autogate_fast}.py`, `06_analysis/frag_repro.py` | `sitemb_eval_c1536.json`, `fragmentation_repro.json`, `beyondfinal_repro.json`, `n2_beyondfinal.json`, `n2_upgrades.json`, `autogate_fast.json` |
