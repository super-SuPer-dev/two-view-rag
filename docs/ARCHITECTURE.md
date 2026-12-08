# Architecture & Decision Guide (`two-view-rag`)

เอกสารนี้อธิบายสถาปัตยกรรมและวิธีเลือกโหมดใช้งานจริงของ **`two-view-rag`** (ตัวอย่างโค้ดอยู่ใน [`API.md`](API.md)):
- **`HL-Pool`** (*Head-Local Contextual Pooling*) — มุมมองบริบทจำกัด (`head 128 + ±32`, mean-pool เฉพาะ token ของ chunk; ชื่อ key ดิบในไฟล์ผล JSON คือ `N2`)
- **`TVR`** (*Two-View Retrieval*) — การรวมคะแนนด่านค้นระหว่าง `naive` กับ `HL-Pool` ด้วย per-query `z-max`
- **`TVR-Light`** — โหมดเบาสำหรับระบบ Hybrid+Reranker เดิม (เปลี่ยนเฉพาะ Dense เป็น `TVR`)
- **`TVR-Rerank`** — โหมดเต็มใน Hybrid Pipeline (ใช้ Cross-Encoder 2 มุมมองแล้วรวมด้วย `z-sum`: `zsum(c, HL-Pool)`)
- **`TVR-Gate`** — ส่วนต่อยอดนำร่อง (`Auto-Gate + Disk SQ4 mmap`) ที่ใช้สัญญาณจาก `TVR` คัดสลับ Token-level Rerank แทน Cross-Encoder

![Two-View RAG Architecture](assets/architecture.png)

---

## 1. Which Mode Should I Use? (เลือกใช้โหมดไหนดี?)

| สถานการณ์ / งบ Infra ที่คุณมี | โหมดที่แนะนำ | ความแม่นยำจริง | พื้นที่ & Latency |
|---|---|---|---|
| **อยากเริ่มทันที / ยังไม่มี Cross-Encoder** | **`TVR`** (`TwoViewRetriever`) | 22 ชุด `68.1` *(+11.4 เหนือ Naive)* | VRAM `2×`, `< 1 ms` |
| **มี `BM25 + Dense + Reranker` อยู่แล้ว และห้ามเพิ่มเวลาตอบ** | **`TVR-Light`** (เปลี่ยนแค่ Dense) | 22 ชุด `70.6` *(แพ้ `0` ชุด)* | VRAM `2×`, **`+0.3 ms`** |
| **มี Hybrid + Reranker และต้องการความแม่น + คำตอบ E2E สูงสุด** | **`TVR-Rerank`** (`zsum(c, HL-Pool)`) | 22 ชุด **`78.7`** (`+8.9` BGE / `+10.9` GTE), Insurance **`99.2%`** | VRAM `2×` + CE, `~243–432 ms` |
| **อยากได้ความแม่นระดับ SOTA โดยตัด Cross-Encoder ทิ้ง (มี SSD)** | **`TVR-Gate`** (`Disk SQ4 mmap`, *Pilot*) | 6 ชุด **`78.11–78.65`** *(แซง `SitEmb-8B`)* | VRAM `2×` + Disk flat `SQ4`, **`3.1–4.5 ms`** |

![Benchmark Results Overview](assets/results_overview.png)

---

## 2. How Each Component Works

1. **`HL-Pool` — Head-Local Contextual Pooling (`context.py`, `encoder.py`)**
   - สร้างลำดับ token `[CLS] + instr + head[:H] + [SEP] + doc[s-m : e+m] + [SEP]` (`H=128`, `m=32`; ถ้า `s - m <= H` จะเชื่อมเป็นช่วงต่อเนื่อง `doc[0 : e+m]` โดยอัตโนมัติ)
   - คำนวณ mean pooling **เฉพาะช่วง token ของตัว chunk `[ps : pe]`** เพื่อป้องกันไม่ให้หัวเอกสารทำให้ chunk ที่ครบในตัวกลืนกัน

2. **`TVR` & `TVR-Rerank` — Parameter-Free Dual-View Fusion (`fusion.py`)**
   - **`tvr_score(scores_naive, scores_hl_pool)`**: ปรับสเกลแบบ z-score ต่อคำถามแล้วเลือก `max(z_naive, z_hl_pool)`
   - **`tvr_score_sampled(..., sample_k=1000, pool_n=100)`**: รุ่นสำหรับคลังใหญ่ ประมาณ `(mean, std)` จากเวกเตอร์สุ่ม `1,000` ตัวและจัดอันดับเฉพาะ union top-`100`
   - **`tvr_rerank_fuse([chunk_logits, hl_logits], mode="zsum")`**: รวม logit จาก Cross-Encoder 2 มุมมองด้วย `z-sum`

3. **`TVR-Gate` — Pilot Stage-2 Extension (`gate.py`, `sq4.py`, `maxsim.py`)**
   - ใช้สัญญาณส่วนต่างจาก Stage-1 `margin(q) = mean(z_hl[top10] - z_naive[top10])` (`> 0 → HL-Tok`, `≤ 0 → NaiveTok`) โดยไม่ใช้พารามิเตอร์ที่ต้องเทรน
   - เก็บ token embeddings แบบ bit-packed Per-Dim `SQ4` ในไฟล์ flat (`DiskSQ4TokenStore` ผ่าน `np.memmap`) คง GPU VRAM ไว้ที่ `2x` และไม่ต้องสร้าง token HNSW

---

## 3. ใช้งานต่อ

- ติดตั้ง รัน test และ demo: [Quick Start ใน `README.md`](../README.md#quick-start)
- ฟังก์ชันทุกตัว และตัวอย่างประกอบทุกส่วนเป็น pipeline เดียว: [`API.md`](API.md)
- ผลการทดลองที่อยู่เบื้องหลังตัวเลขในตารางข้อ 1: [`EXPERIMENTS.md`](EXPERIMENTS.md)
