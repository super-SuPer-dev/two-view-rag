# สองมุมมองของ chunk: เติมบริบทแบบจำกัดให้ระบบ RAG โดยไม่ใช้ LLM และไม่ fine-tune

*ฉบับร่างอ่านง่าย — CP413203 Special Topic in Advanced Computing (RAG) · ปรับตามผลถึง [R66] (2026-12-01): วิธีหลักเปลี่ยนจาก N2 ชุดเดียวเป็นระบบสองมุมมอง · รายละเอียดเต็มอยู่ใน [RESULTS.md](RESULTS.md) และ [REPORT.md](REPORT.md)*

---

## สรุปใน 5 บรรทัด

| | |
|---|---|
| **ปัญหา** | chunk ที่ตัดออกมาอาจขาดข้อมูลสำคัญ เช่น ไม่บอกว่ากำลังพูดถึงใคร จึงค้นไม่เจอ หรือ LLM ตอบไม่ได้ |
| **ช่องว่าง** | late chunking ให้ chunk เห็นทั้งเอกสาร ช่วยบางงาน แต่ทำร้ายบางงานหนัก |
| **สิ่งที่เสนอ** | ดูทุก chunk **สองแบบ** คือ chunk เปล่า กับ chunk ที่เห็นบริบทจำกัด (หัวเอกสาร + ข้อความรอบข้าง) แล้วรวมคะแนน มีสองโหมด: **เบา** (ใช้เฉพาะตอนค้น) และ **เต็ม** (ใช้ทั้งตอนค้นและตอน rerank) |
| **เงื่อนไข** | ไม่ใช้ LLM ปรับข้อมูล, ไม่ train โมเดล, ใช้กับ pipeline มาตรฐาน (BM25 + embedding + reranker) |
| **ผลหลัก** | บน {{v dense_ablation.json :: summary :: n_sets | d}} ชุด เทียบ pipeline มาตรฐาน (nDCG@10): โหมดเต็ม {{v rerank_confirm.json :: summary :: bge :: STD+ours+zsumN2 − STD :: mean | +.1f}} จุด แต่เวลาตอบเพิ่มขึ้นชัด · โหมดเบา {{v rerank_confirm.json :: summary :: bge :: STD+ours − STD :: mean | +.1f}} จุด โดยเวลาตอบแทบไม่เพิ่ม (วัดแล้ว) |

## 1. ตัวอย่างนำเรื่อง

*(ตัวอย่างสมมติเพื่อให้เห็นภาพ)* เอกสารเป็นประวัตินักฟุตบอลคนหนึ่ง

| ส่วนของเอกสาร | ข้อความ |
|---|---|
| ต้นเอกสาร | "สมชาย ใจดี เป็นนักฟุตบอลตำแหน่งกองหน้า …" |
| chunk กลางเอกสาร | "ฤดูกาลนั้นเขายิงได้ 20 ประตู" |

คำถาม: **"สมชายยิงได้กี่ประตู"**

chunk ที่มีคำตอบไม่มีชื่อ "สมชาย" เลย ถ้าระบบเห็นแค่ chunk นี้ อาจดึง chunk สถิติของนักเตะคนอื่นมา แล้ว LLM ก็ตอบผิดหรือตอบไม่ได้

## 2. ปัญหาและช่องว่าง

**Late chunking** (Günther et al., 2024) แก้โดยอ่านเอกสารทั้งก้อนก่อน แล้วค่อยเฉลี่ย token เฉพาะช่วงของ chunk ผลที่เราวัดได้ (โมเดล jina-v3) คือช่วยบ้าง ทำร้ายบ้าง

| งาน | ลักษณะ | แบบไม่มีบริบท (naive) | late ทั้งเอกสาร |
|---|---|---|---|
| ConTEB football (nDCG@10) | chunk ขาดชื่อนักเตะ | {{v head_local.json :: conteb_football_J3 :: naive :: score | .1f}} | **{{v head_local.json :: conteb_football_J3 :: ทั้งเอกสาร :: score | .1f}}** |
| NitiBench กฎหมายไทย (MRR@10) | chunk ครบในตัว | **{{v head_local.json :: niti_J3 :: naive :: score | .3f}}** | {{v head_local.json :: niti_J3 :: ทั้งเอกสาร :: score | .3f}} |

บริบทยังทำให้ embedding ของ chunk ในเอกสารเดียวกันคล้ายกันมากขึ้นด้วย

![ความคล้ายของคู่ chunk แบบ naive, late และ N2](figs/embviz_cosine.png)

*รูป: ยิ่งกองสีฟ้า (เอกสารเดียวกัน) ไปทางขวา chunk ในเอกสารเดียวกันยิ่งคล้ายกัน บริบทแบบจำกัดของเรา (N2) ก็ทำให้คล้ายกันขึ้นเช่นกัน โดยเฉพาะบน football เราจึงเก็บมุมมองที่ไม่มีบริบทไว้คู่กัน (บน NitiBench การคล้ายกันเกิดพร้อมกับผลที่แย่ลง แต่บน football คล้ายกันแล้วผลกลับดีขึ้น จึงยังสรุปไม่ได้ว่าเป็นสาเหตุ)*

### แนวทางที่มีอยู่ เทียบกับของเรา

| แนวทาง | chunk ได้บริบทจาก | ต้อง train | ต้องใช้ LLM สร้างบริบท |
|---|---|---|---|
| naive | ไม่มี | ไม่ | ไม่ |
| late chunking | ทั้งเอกสาร (ตามขนาด window) | ไม่ | ไม่ |
| ต่อชื่อเรื่องหน้า chunk | ข้อความหัวเอกสาร แล้วเฉลี่ยรวมกับ chunk | ไม่ | ไม่ |
| InSeNT | บริบทรอบ chunk | ต้อง | ไม่ |
| Contextual Retrieval | ข้อความที่ LLM เขียนให้แต่ละ chunk | ไม่ | ต้อง |
| **ของเรา** | **หัวเอกสาร + ข้อความรอบ ๆ ใช้คู่กับ chunk เปล่า** | **ไม่** | **ไม่** |

## 3. คำถามวิจัย

- **RQ1** บริบทช่วยหรือทำร้ายการค้นหา chunk เมื่อไร และเกิดอะไรขึ้นกับ embedding
- **RQ2** ใช้บริบทอย่างไรให้ได้ประโยชน์โดยไม่ทำร้ายงานอื่น โดยไม่ใช้ LLM และไม่ fine-tune
- **RQ3** ผลส่งถึงคำตอบของ LLM ไหม
- **RQ4** ทนต่อการเปลี่ยนวิธีตัด chunk ไหม และต้องจ่ายเวลาเพิ่มเท่าไร

## 4. วิธีที่เสนอ

**แนวคิดหลัก: บริบทช่วยเมื่อ chunk ขาดข้อมูล แต่รู้ล่วงหน้าไม่ได้ว่าขาดไหม จึงดูทั้งสองแบบแล้วรวมคะแนน**

```text
ตอนสร้าง index (ทำครั้งเดียว)
  เอกสาร → ตัดเป็น chunk ─┬→ embedding ของ chunk เปล่า        (naive)
                          └→ embedding ที่เห็นหัวเอกสาร + ±32   (N2)

ตอนค้น (โหมดเต็ม; โหมดเบาดู 4.3)
  คำถาม → BM25
        → ค้นด้วย naive และ N2 → รวมคะแนน (z-max)
        → รวมอันดับกับ BM25 (RRF) → 50 อันดับแรก
        → reranker ให้คะแนนสองแบบ: chunk เปล่า / หัว + ±32 + chunk → บวกกัน
        → 5 อันดับแรก → ส่ง "หัว + ±32 + chunk" ให้ LLM
```

### 4.1 บริบทแบบจำกัด

- **หัวเอกสาร** (128 token บน jina-v3) มักมีชื่อเรื่องหรือชื่อคน บริษัท เมือง
- **±32 token รอบตัว** สำหรับกรณีที่ข้อมูลอยู่ chunk ข้าง ๆ
- **ตอนทำ embedding (N2) เฉลี่ยเฉพาะ token ของ chunk** โมเดลได้อ่านบริบท แต่บริบทไม่ถูกนับรวมใน vector โดยตรง แนวคิดนี้มาจาก late chunking ที่เราจำกัดบริบทให้แคบลง
- **ตอน rerank เป็นการต่อข้อความจริง** เพราะ reranker อ่านข้อความแล้วให้คะแนนเดียว

### 4.2 การรวมคะแนน

- **ตอนค้น (z-max):** ปรับคะแนนของสองแบบให้เทียบกันได้ (z-score ต่อคำถาม) แล้วเอาค่าที่สูงกว่า
- **ตอน rerank (ผลรวม):** บวก z-score ของสองแบบ chunk จะขึ้นอันดับต้นได้ต้องดูดีทั้งสองมุม
- เหตุที่ไม่ใช้ N2 อย่างเดียว: ค้นด้วย embedding อย่างเดียว บนชุดที่ไม่เคยใช้เลือกค่า กรณีแย่สุดของ N2 เทียบ naive คือ {{v groupD.json :: summary :: N2 :: worst_vs_naive | .1f}} จุด ส่วน z-max คือ {{v groupD.json :: summary :: z(n,N2) :: worst_vs_naive | .1f}}

### 4.3 สองโหมดให้เลือก

| | **โหมดเบา** | **โหมดเต็ม** |
|---|---|---|
| ตอนค้นด้วย embedding | naive + N2 รวมด้วย z-max | naive + N2 รวมด้วย z-max |
| reranker | ดู chunk เปล่า (เหมือนมาตรฐาน) | ดูสองแบบแล้วบวกคะแนน |
| ส่งให้ LLM | chunk เปล่า | หัว + ±32 + chunk |
| ต้องแก้อะไรจาก pipeline เดิม | เปลี่ยนเฉพาะส่วนค้นด้วย embedding | เปลี่ยนส่วนค้น, reranker และข้อความที่ส่งให้ LLM |
| เหมาะเมื่อ | ต้องการความเร็วเท่าเดิม | ต้องการความแม่น โดยเฉพาะเมื่อข้อมูลอยู่นอก chunk |

ทั้งสองโหมดใช้ index เดียวกัน (เก็บ embedding สองแบบต่อ chunk) จึงสลับโหมดได้โดยไม่ต้องสร้าง index ใหม่

## 5. สิ่งที่งานนี้ให้ (contributions)

| # | สิ่งที่ให้ | ตอบ | อ้างได้แค่ไหน |
|---|---|---|---|
| C1 | แยกให้เห็นว่าบริบทช่วยเมื่อ chunk ขาดข้อมูล และทำร้ายเมื่อ chunk ครบในตัว ทดสอบถึงภาษาไทย | RQ1 | ข้อสังเกตว่า late ทำร้ายการค้นในเอกสาร มีงานอื่นพบแล้ว |
| C2 | N2: บริบทจำกัดตอน encode แล้วเฉลี่ยเฉพาะ chunk | RQ2 | เท่าที่ค้นยังไม่พบ |
| C3 | ระบบสองมุมมอง: รวมแบบมีและไม่มีบริบทของ chunk ชุดเดียวกัน | RQ2 | การปรับการรวมคะแนนต่อคำถามมีงานอื่นทำแล้ว; การรวม index สองแบบนี้เท่าที่ค้นยังไม่พบ; ส่วนรวมคะแนนที่ reranker ไม่ได้ค้นแยก |
| C4 | วัดครบด้าน: คำตอบ LLM, วิธีตัด chunk, เวลาต่อคำถาม รวมข้อที่ไม่ผ่านเกณฑ์ | RQ3, RQ4 | ขอบเขตของแต่ละการวัดดูหัวข้อ 8 |

## 6. ขอบเขต: สิ่งที่ไม่ทำและไม่อ้าง

- ไม่ใช้ LLM สรุปหรือเขียน chunk ใหม่ และไม่ fine-tune (LLM ใช้แค่เป็นผู้ตอบตอนประเมิน)
- ไม่อ้างว่าดีกว่าโมเดลที่ train มาหรือวิธีที่ใช้ LLM สร้างบริบท
- **ไม่อ้างว่าดีขึ้นทุกชุดข้อมูล** หลายชุดผลเท่าเดิม
- ไม่อ้างว่าการคล้ายกันของ embedding เป็น**สาเหตุ** ของผลที่แย่ลง

## 7. ผลการทดลอง

คะแนน retrieval คูณ 100 และยิ่งสูงยิ่งดี **STD** = pipeline มาตรฐาน (BM25 + embedding แบบ naive → reranker ดู chunk เปล่า)

### 7.1 RQ1: บริบทช่วยเมื่อไร (ค้นด้วย embedding อย่างเดียว, nDCG@10)

{{table r18_conteb}}

อ่านตาราง: ข้อมูลที่ขาดอยู่ต้นเอกสาร → ต้องเห็นต้นเอกสาร · อยู่ข้าง ๆ → ±32 ได้ผลมาก · ไม่ขาด → ไม่ใส่บริบทดีที่สุด

### 7.2 RQ2: สองโหมดเทียบ pipeline มาตรฐาน (nDCG@10, {{v dense_ablation.json :: summary :: n_sets | d}} ชุด, เกณฑ์ล็อกก่อนรัน reranker ตัวที่สอง)

| reranker | STD | โหมดเบา (ดีขึ้นชัด / แย่ลงชัด) | โหมดเต็ม (ดีขึ้นชัด / แย่ลงชัด) |
|---|---|---|---|
| bge-reranker-v2-m3 | {{v rerank_confirm.json :: summary :: bge :: STD | .1f}} | {{v rerank_confirm.json :: summary :: bge :: STD+ours | .1f}} ({{v rerank_confirm.json :: summary :: bge :: STD+ours − STD :: sig_up | d}} / {{v rerank_confirm.json :: summary :: bge :: STD+ours − STD :: sig_down | d}}) | **{{v rerank_confirm.json :: summary :: bge :: STD+ours+zsumN2 | .1f}}** ({{v rerank_confirm.json :: summary :: bge :: STD+ours+zsumN2 − STD :: sig_up | d}} / {{v rerank_confirm.json :: summary :: bge :: STD+ours+zsumN2 − STD :: sig_down | d}}) |
| gte-multilingual-reranker-base | {{v rerank_confirm.json :: summary :: gte :: STD | .1f}} | {{v rerank_confirm.json :: summary :: gte :: STD+ours | .1f}} ({{v rerank_confirm.json :: summary :: gte :: STD+ours − STD :: sig_up | d}} / {{v rerank_confirm.json :: summary :: gte :: STD+ours − STD :: sig_down | d}}) | **{{v rerank_confirm.json :: summary :: gte :: STD+ours+zsumN2 | .1f}}** ({{v rerank_confirm.json :: summary :: gte :: STD+ours+zsumN2 − STD :: sig_up | d}} / {{v rerank_confirm.json :: summary :: gte :: STD+ours+zsumN2 − STD :: sig_down | d}}) |

ผลต่างกันมากตามชุด (reranker bge):

| ชุด | ลักษณะ | STD | โหมดเบา | โหมดเต็ม |
|---|---|---|---|---|
| insurance | ชื่อประเทศอยู่ในท่อนข้าง ๆ | {{v rerank_confirm.json :: per_set :: A|insurance :: bge :: STD :: nDCG@10 | .1f}} | {{v rerank_confirm.json :: per_set :: A|insurance :: bge :: STD+ours :: nDCG@10 | .1f}} | **{{v rerank_confirm.json :: per_set :: A|insurance :: bge :: STD+ours+zsumN2 :: nDCG@10 | .1f}}** |
| football | ชื่อคนอยู่ต้นเอกสาร | {{v rerank_confirm.json :: per_set :: A|football :: bge :: STD :: nDCG@10 | .1f}} | {{v rerank_confirm.json :: per_set :: A|football :: bge :: STD+ours :: nDCG@10 | .1f}} | **{{v rerank_confirm.json :: per_set :: A|football :: bge :: STD+ours+zsumN2 :: nDCG@10 | .1f}}** |
| dates | ชื่อเรื่องอยู่ต้นเอกสาร | {{v rerank_confirm.json :: per_set :: B|dates :: bge :: STD :: nDCG@10 | .1f}} | {{v rerank_confirm.json :: per_set :: B|dates :: bge :: STD+ours :: nDCG@10 | .1f}} | **{{v rerank_confirm.json :: per_set :: B|dates :: bge :: STD+ours+zsumN2 :: nDCG@10 | .1f}}** |
| WangchanX (ไทย) | chunk ครบในตัว | {{v rerank_confirm.json :: per_set :: C|WangchanX :: bge :: STD :: nDCG@10 | .1f}} | {{v rerank_confirm.json :: per_set :: C|WangchanX :: bge :: STD+ours :: nDCG@10 | .1f}} | {{v rerank_confirm.json :: per_set :: C|WangchanX :: bge :: STD+ours+zsumN2 :: nDCG@10 | .1f}} |
| NitiBench (ไทย) | chunk ครบในตัว | {{v rerank_confirm.json :: per_set :: A|NitiBench :: bge :: STD :: nDCG@10 | .1f}} | {{v rerank_confirm.json :: per_set :: A|NitiBench :: bge :: STD+ours :: nDCG@10 | .1f}} | {{v rerank_confirm.json :: per_set :: A|NitiBench :: bge :: STD+ours+zsumN2 :: nDCG@10 | .1f}} |

- โหมดเบาได้เพิ่มน้อยโดยเฉลี่ย แต่ช่วยบางชุดชัด และ **ช่วย insurance ไม่ได้** เพราะ reranker ยังเห็นแค่ chunk เปล่า
- ถ้าระบบไม่มี reranker เลย การค้นด้วย z-max ได้ {{v dense_ablation.json :: summary :: before_rerank :: z :: D | .1f}} เทียบ embedding แบบ naive {{v dense_ablation.json :: summary :: before_rerank :: naive :: D | .1f}} (pipeline มาตรฐานที่มี BM25 + reranker ได้ {{v dense_ablation.json :: summary :: mean :: naive :: c :: nDCG@10 | .1f}})

**ส่วนไหนให้ผล** (reranker bge, เกณฑ์ล็อกก่อนคำนวณ):

| ใส่บริบทที่ไหน | nDCG@10 เฉลี่ย |
|---|---|
| ไม่ใส่เลย (STD) | {{v dense_ablation.json :: summary :: mean :: naive :: c :: nDCG@10 | .1f}} |
| เฉพาะตอนค้น | {{v dense_ablation.json :: summary :: mean :: z :: c :: nDCG@10 | .1f}} |
| เฉพาะตอน rerank | {{v dense_ablation.json :: summary :: mean :: naive :: zsum(c,n2) :: nDCG@10 | .1f}} |
| **ทั้งสองจุด (ของเรา)** | **{{v dense_ablation.json :: summary :: mean :: z :: zsum(c,n2) :: nDCG@10 | .1f}}** |

ประโยชน์ส่วนใหญ่มาจากตอน rerank ส่วนตอนค้นยังเพิ่มต่ออย่างชัดเจน

### 7.3 RQ3: ส่งถึงคำตอบของ LLM ไหม

LLM ตัวเดียว (qwen3.8-27b), reranker bge, ส่ง 5 อันดับแรก

| ชุด | สิ่งที่ส่งให้ LLM | STD | ของเรา |
|---|---|---|---|
| insurance (ตอบตัวเลขถูก, {{v e2e_more_scores.json :: insurance :: n | d}} ข้อ) | chunk เปล่า | {{v e2e_more_scores.json :: insurance :: STD :: score | %.0f}}% | {{v e2e_more_scores.json :: insurance :: STD+ours+zsumN2 :: score | %.0f}}% |
| insurance | **หัว + ±32 + chunk** | {{v e2e_more_scores_n2.json :: insurance :: STD :: score | %.0f}}% | **{{v e2e_more_scores_n2.json :: insurance :: STD+ours+zsumN2 :: score | %.0f}}%** |
| squad (F1, {{v e2e_more_scores_n2.json :: squad :: n | d}} ข้อ) | หัว + ±32 + chunk | {{v e2e_more_scores_n2.json :: squad :: STD :: score | .3f}} | {{v e2e_more_scores_n2.json :: squad :: STD+ours+zsumN2 :: score | .3f}} |
| covid-qa (F1, {{v e2e_more_scores.json :: covid-qa :: n | d}} ข้อ) | chunk เปล่า | {{v e2e_more_scores.json :: covid-qa :: STD :: score | .3f}} | {{v e2e_more_scores.json :: covid-qa :: STD+ours+zsumN2 :: score | .3f}} |

- **insurance ต้องมีทั้งสองอย่าง** คือค้นเจอ และส่งบริบทให้ LLM ด้วย ขาดอย่างใดอย่างหนึ่งตอบถูกได้น้อยมาก
- squad และ covid-qa **ไม่ต่างอย่างมีนัยสำคัญ**
- insurance เป็นเอกสารเดียว คำถามรูปแบบซ้ำกัน ผลจึงชัดมากแต่เป็นกรณีเดียว
- ตารางนี้คือโหมดเต็ม (แถวที่ส่ง chunk เปล่าคือระบบเต็มที่ไม่ได้ส่งบริบทให้ LLM) **โหมดเบายังไม่พบว่าคำตอบดีขึ้นอย่างมีนัยสำคัญ** ในชุดที่วัด เช่น covid-qa {{v e2e_more_scores.json :: covid-qa :: STD+ours − STD :: 0 | +.3f}} และ football {{v std_pipeline_scores.json :: football :: STD+ours − STD :: 0 | +.3f}} (ช่วงความเชื่อมั่นคร่อมศูนย์)

### 7.4 RQ4: ทนต่อการเปลี่ยนวิธีตัด chunk ไหม

ลองการตัด {{v chunk_rerank.json :: verdict :: Q1 :: n | d}} แบบที่ไม่ใช้ LLM บน 6 ชุด **"ผ่าน"** = โดยเฉลี่ยดีกว่าแบบไม่มีบริบทบนชุดที่ chunk ขาดข้อมูล และไม่แย่กว่าเกิน 2 จุดบนชุดใดเลย

| ระบบ | จำนวนการตัดที่ผ่าน |
|---|---|
| ค้นด้วย embedding อย่างเดียว: N2 อย่างเดียว | {{v chunk_robust.json :: observations :: rule_by_method :: N2 :: n_pass | d}} / {{v chunk_robust.json :: verdict :: Q1 :: n | d}} |
| ค้นด้วย embedding อย่างเดียว: z-max | {{v chunk_robust.json :: verdict :: Q1 :: n_pass | d}} / {{v chunk_robust.json :: verdict :: Q1 :: n | d}} |
| โหมดเบา, reranker รับ 512 token (ผ่านเพราะไม่ทำร้าย แต่ได้เพิ่มน้อย) | {{v chunk_rerank.json :: observations :: dense_only :: n_pass | d}} / {{v chunk_rerank.json :: verdict :: Q1 :: n | d}} |
| โหมดเต็ม, reranker รับ 512 token | {{v chunk_rerank.json :: verdict :: Q1 :: n_pass | d}} / {{v chunk_rerank.json :: verdict :: Q1 :: n | d}} |
| โหมดเต็ม, reranker รับ 1024 token | **{{v chunk_rerank_ext.json :: verdict :: rules :: B :: n_pass | d}} / {{v chunk_rerank_ext.json :: verdict :: rules :: B :: n | d}}** |

ตัวอย่างคะแนน (สัดส่วนข้อความเฉลยที่ดึงมาได้ ×100 เมื่อทุกแบบดึงข้อความได้เท่ากัน — คนละตัววัดกับ nDCG ข้างบน):

| การตัด chunk | STD | โหมดเบา | โหมดเต็ม |
|---|---|---|---|
| ตามที่ชุดข้อมูลให้มา | {{v chunk_rerank.json :: per_config :: orig :: mean :: STD | .1f}} | {{v chunk_rerank.json :: per_config :: orig :: mean :: STD+ours | .1f}} | **{{v chunk_rerank.json :: per_config :: orig :: mean :: STD+ours+zsumN2 | .1f}}** |
| 64 token | {{v chunk_rerank.json :: per_config :: fix64 :: mean :: STD | .1f}} | {{v chunk_rerank.json :: per_config :: fix64 :: mean :: STD+ours | .1f}} | **{{v chunk_rerank.json :: per_config :: fix64 :: mean :: STD+ours+zsumN2 | .1f}}** |
| 256 token แบบซ้อนกัน | {{v chunk_rerank.json :: per_config :: over256 :: mean :: STD | .1f}} | {{v chunk_rerank.json :: per_config :: over256 :: mean :: STD+ours | .1f}} | **{{v chunk_rerank.json :: per_config :: over256 :: mean :: STD+ours+zsumN2 | .1f}}** |
| 512 token, reranker 512 | {{v chunk_rerank.json :: per_config :: fix512 :: mean :: STD | .1f}} | {{v chunk_rerank.json :: per_config :: fix512 :: mean :: STD+ours | .1f}} | {{v chunk_rerank.json :: per_config :: fix512 :: mean :: STD+ours+zsumN2 | .1f}} (ไม่ผ่าน) |
| 512 token, reranker 1024 | {{v chunk_rerank_ext.json :: per_config :: fix512 :: mean :: 1024 :: STD | .1f}} | ไม่ได้วัด | **{{v chunk_rerank_ext.json :: per_config :: fix512 :: mean :: 1024 :: STD+ours+zsum | .1f}}** |

- **chunk เล็กได้ประโยชน์มาก chunk ใหญ่ได้ประโยชน์น้อย**
- chunk ยาวต้องใช้ reranker ที่รับยาวพอ ไม่อย่างนั้นข้อความท้ายถูกตัด (ข้อนี้ทดสอบบนข้อมูลชุดเดิมที่ทำให้สงสัย)
- คะแนนยังขึ้นกับวิธีตัดมาก ระบบของเราไม่ได้ทำให้การตัด chunk หมดความสำคัญ

### 7.5 RQ4: เวลาต่อคำถาม (RTX 5070 Ti, ทีละคำถาม, reranker 512)

| ช่วง (มัธยฐาน, ms) | STD | โหมดเบา | โหมดเต็ม |
|---|---|---|---|
| ก่อนถึง LLM, reranker bge | {{v latency_light.json :: retrieval :: bge :: STD :: total :: p50 | .0f}} | {{v latency_light.json :: retrieval :: bge :: z-1view :: total :: p50 | .0f}} | {{v latency_light.json :: retrieval :: bge :: z-2view :: total :: p50 | .0f}} |
| ก่อนถึง LLM, reranker gte | {{v latency_light.json :: retrieval :: gte :: STD :: total :: p50 | .0f}} | {{v latency_light.json :: retrieval :: gte :: z-1view :: total :: p50 | .0f}} | {{v latency_light.json :: retrieval :: gte :: z-2view :: total :: p50 | .0f}} |
| จนได้คำตอบครบ (bge), ส่ง chunk เปล่า — รอบวัดโหมดเบา | {{v latency_light.json :: e2e :: STD :: total :: p50 | .0f}} | {{v latency_light.json :: e2e :: z-1view :: total :: p50 | .0f}} | – |
| จนได้คำตอบครบ (bge), ส่ง chunk เปล่า — รอบวัดโหมดเต็ม | {{v latency_bench.json :: e2e :: STD/chunk :: total :: p50 | .0f}} | – | {{v latency_bench.json :: e2e :: z-2view/chunk :: total :: p50 | .0f}} |
| จนได้คำตอบครบ (bge), ส่งบริบทให้ LLM | {{v latency_bench.json :: e2e :: STD/n2 :: total :: p50 | .0f}} | – | {{v latency_bench.json :: e2e :: z-2view/n2 :: total :: p50 | .0f}} |

- **โหมดเบา ผ่านเกณฑ์ทั้งสองข้อที่ล็อกไว้:** ก่อนถึง LLM ต่างจากมาตรฐานเพียง {{v latency_light.json :: verdict :: L1 :: median_ms :: bge | +.1f}} ms และครบวงจรเพิ่ม {{v latency_light.json :: verdict :: C :: pct | .1f}}% ต่อคำถามที่มัธยฐาน (เกณฑ์ < 10%) เพราะ reranker ทำงานเท่าเดิม — ตัวเลขรวมในตารางต่างกัน {{calc 100 * ([latency_light.json :: e2e :: z-1view :: total :: p50] / [latency_light.json :: e2e :: STD :: total :: p50] - 1) | .1f}}% (มัธยฐานของแต่ละแบบ) ซึ่งยังต่ำกว่าเกณฑ์ และค่าเฉลี่ยของผลต่างรายคำถามไม่ต่างจากศูนย์อย่างมีนัยสำคัญ
- **โหมดเต็ม:** เวลาที่เพิ่มก่อนถึง LLM เกือบทั้งหมดมาจาก reranker ที่ให้คะแนนสองแบบ
- เกณฑ์ที่ล็อกไว้ว่า "ครบวงจรช้าขึ้นน้อยกว่า 10%" โหมดเต็ม**ไม่ผ่าน** (ส่ง chunk เปล่า ช้าขึ้น {{v latency_bench.json :: verdict :: C :: pct | .1f}}% ต่อคำถามที่มัธยฐาน)
- **โหมดเต็มตามที่เสนอ (ส่งบริบทให้ LLM) เทียบ pipeline มาตรฐานที่ส่ง chunk เปล่า ช้าขึ้น {{v latency_bench.json :: e2e :: z-2view/n2 − STD/chunk :: pct_of_std | .0f}}%**
- ตอนสร้าง index: เก็บ embedding **สองชุด** และการ encode แบบ N2 ช้ากว่า naive {{calc min([a / b for a, b in zip([cost_bench.json :: * :: N2_s], [cost_bench.json :: * :: naive_s])]) | .1f}}–{{calc max([a / b for a, b in zip([cost_bench.json :: * :: N2_s], [cost_bench.json :: * :: naive_s])]) | .1f}} เท่า

### 7.6 ตัวเลือกอื่นถ้าต้องการลดต้นทุน

| ตัวเลือก | ประหยัดอะไร | เสียอะไร |
|---|---|---|
| ใส่บริบทเฉพาะตอน rerank (ค้นแบบ naive) | ไม่ต้องทำ N2 เก็บ embedding ชุดเดียว | บนการตัดเดิม {{v dense_ablation.json :: summary :: n_sets | d}} ชุด ต่ำกว่าระบบเต็ม {{v dense_ablation.json :: summary :: diff :: z − naive :: zsum(c,n2) :: mean | .1f}} จุด; บนการตัด 17 แบบ (ตัววัดการดึงข้อความ) ต่ำกว่าตั้งแต่ {{v chunk_rerank_ext.json :: verdict :: A :: min_diff | .1f}} ถึง {{v chunk_rerank_ext.json :: verdict :: A :: max_diff | .1f}} จุด (มากเมื่อ chunk เล็ก) |
| ค้นด้วย N2 ชุดเดียว แล้ว rerank สองมุมมอง | เก็บ embedding ชุดเดียว | บน {{v dense_ablation.json :: summary :: n_sets | d}} ชุดเดิมไม่ด้อยกว่าระบบเต็ม (ยืนยันกับ reranker สองตัว) แต่ยังไม่ได้ลองใน pipeline บนการตัดอื่น |

## 8. ข้อจำกัด

1. **ยังไม่ได้ยืนยันบนข้อมูลใหม่หลังเลือกวิธี** วิธีรวมคะแนนที่ reranker เลือกจากหลายแบบบน {{v dense_ablation.json :: summary :: n_sets | d}} ชุดเดียวกับที่รายงาน (ยืนยันข้าม reranker แล้ว แต่ไม่ข้ามข้อมูล)
2. การทดสอบวิธีตัด chunk ใช้ 6 ชุดที่เคยใช้เลือกค่า วัดการดึงข้อความ ไม่ใช่คำตอบของ LLM และตัววัดเอนเข้าหาการตัดเดิมของชุดข้อมูล
3. คำตอบ LLM ของระบบเต็มวัดแค่ 3 ชุด ด้วย LLM ตัวเดียว
4. เวลาวัดที่ reranker 512 token ยังไม่ได้วัดที่ 1024 และวัดแบบผู้ใช้คนเดียว ตัวเลขครบวงจรได้จากการบวกเวลาช่วงค้นกับเวลา LLM ที่วัดแยกกัน
5. ภาษาไทยกับ reranker bge ได้ผลใกล้ pipeline มาตรฐาน ไม่ได้ดีขึ้น
6. **License:** ผลหลักใช้ jina-embeddings-v3 ซึ่งเป็น CC BY-NC 4.0 ใช้เชิงพาณิชย์ต้องซื้อ license หรือเปลี่ยนโมเดลแล้ววัดใหม่ ([หน้าโมเดลของ Jina](https://jina.ai/en-US/models/jina-embeddings-v3/)); reranker ทั้งสองตัวระบุ Apache-2.0 ในหน้าโมเดล ([bge](https://huggingface.co/BAAI/bge-reranker-v2-m3), [gte](https://huggingface.co/Alibaba-NLP/gte-multilingual-reranker-base))
7. การค้นงานที่เกี่ยวข้องใช้แค่ arXiv และ OpenAlex จึงอาจพลาดบางงาน

## 9. งานต่อ

- ยืนยันระบบเต็มบนชุดข้อมูลใหม่ด้วยเกณฑ์ที่ล็อกล่วงหน้า
- วัดคำตอบ LLM บนวิธีตัด chunk หลายแบบ และวัดเวลาที่ reranker 1024 token
- ลองโมเดล embedding ที่ license ใช้เชิงพาณิชย์ได้ใน pipeline เดียวกัน

## คำศัพท์

| คำ | ความหมาย |
|---|---|
| chunk | ท่อนข้อความที่ตัดจากเอกสาร |
| naive | ทำ embedding จาก chunk อย่างเดียว |
| N2 | ทำ embedding โดยให้โมเดลเห็นหัวเอกสาร + chunk ± 32 token แล้วเฉลี่ยเฉพาะ chunk |
| z-max | ปรับคะแนนสองแบบเป็น z-score แล้วเอาค่าที่สูงกว่า |
| reranker | โมเดลที่อ่านคำถามคู่กับข้อความ แล้วจัดอันดับผู้เข้ารอบใหม่ |
| nDCG@10, MRR@10 | คะแนนว่าผลที่ถูกอยู่อันดับต้นแค่ไหนใน 10 อันดับแรก |
| F1 | คะแนนว่าคำตอบตรงกับข้อความอ้างอิงแค่ไหน |
