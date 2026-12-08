# Protocol การทบทวนวรรณกรรมเป็นระบบ (systematic literature review)

ล็อก (commit) ก่อนค้นจริง 2026-11-28 — สิ่งที่เปลี่ยนหลังจากนี้ต้องจดใน "การเบี่ยงจาก protocol" ท้ายไฟล์พร้อมเหตุผล
แนวทาง: PRISMA 2020 (ส่วนที่ใช้กับ scoping review ของ IR / NLP ได้)
ไฟล์: `queries.json` (คำค้นแบบเครื่องอ่าน), `raw/` (ผลค้นดิบ), `records.csv` (รวม + ตัดซ้ำ), `screening.csv` (การคัดกรองทุกระเบียนพร้อมเหตุผล),
`extraction.json` (ข้อมูลที่ดึงจากงานที่ผ่าน), `PRISMA.md` (สร้างอัตโนมัติ) — เครื่องมือ `tools/litreview.py`

## 1. คำถามของการทบทวน

- **LQ1** วิธีที่ให้ข้อมูลจากนอก chunk (บริบทของเอกสาร) แก่ embedding หรือคะแนนของ chunk / passage มีอะไรบ้าง
  (late chunking, contextual / contextualized chunk embedding, ต่อชื่อเรื่องหรือ heading, ให้ LLM เขียนบริบท, train ให้ใช้บริบท)
  และงานเหล่านั้นวัดผลกับการค้น chunk ภายในเอกสาร หรือการค้นทั้งคลัง
- **LQ2** การรวมคะแนนหรือ representation หลายแบบในการค้นหา (score normalization, z-score, CombSUM / CombMAX, RRF, hybrid) — มีงานที่รวม index แบบไม่มีบริบทกับแบบมีบริบทหรือไม่
- **LQ3** วิธีตัด / ปรับขอบ chunk ที่ประเมินด้วยการค้นหาสำหรับ RAG (เพื่อวางตำแหน่งงานเราเทียบแนว "ปรับขอบ")
- **LQ4** benchmark ที่วัดการค้น chunk ซึ่งต้องใช้บริบทของเอกสาร

## 2. แหล่งข้อมูล

| แหล่ง | ทำไม | วิธีเข้าถึง |
|---|---|---|
| arXiv | งาน IR / NLP ส่วนใหญ่ขึ้น preprint ที่นี่ก่อน | arXiv API (`export.arxiv.org/api/query`), เว้น 3 วินาทีต่อคำขอ |
| OpenAlex | ครอบคลุมงานตีพิมพ์ (ACL Anthology, ACM SIGIR / CIKM, Springer ECIR) ที่ไม่ได้ขึ้น arXiv | OpenAlex API (`api.openalex.org`), กรอง `title_and_abstract.search` |
| ค้นต่อจากการอ้างอิง (forward snowballing) | งานที่อ้าง paper หลักของสายนี้ | OpenAlex `cites:` ของ Late Chunking (Günther 2024), ConTEB (Conti 2025), DAPR (Wang 2024) |

- ไม่ใช้: Google Scholar (ไม่มี API, ห้าม scrape), Semantic Scholar / ACM DL / dblp (บล็อกการอ่านอัตโนมัติเมื่อลองวันที่ 2026-11-28)
- metadata ของ arXiv และ OpenAlex (รวม abstract) เป็น CC0 จึงเก็บผลค้นดิบไว้ใน `raw/` เพื่อให้ทำซ้ำได้ (ผลค้นเปลี่ยนตามเวลา)
- ช่วงเวลา: 2019-01-01 ถึงวันที่ค้น (ยุค dense retrieval / transformer); งานเก่ากว่านั้นที่เป็นรากฐาน (CombMAX, ZMUV, RRF, TextTiling) อยู่ในรายการเดิมแล้ว ไม่ค้นใหม่

## 3. คำค้น (รายละเอียดเครื่องอ่านใน `queries.json`)

| id | กลุ่ม | arXiv | OpenAlex (title + abstract) | คัดกรองขั้นแรกด้วย |
|---|---|---|---|---|
| Q01 | LQ1 | `abs:"late chunking"` | `"late chunking"` | abstract |
| Q02 | LQ1 | `abs:"chunk embeddings" AND abs:context` | `"chunk embeddings" context` | abstract |
| Q03 | LQ1 | `abs:"contextualized chunk" OR abs:"contextual chunk"` | `"contextual chunk" OR "contextualized chunk"` | abstract |
| Q04 | LQ1 / LQ4 | `abs:"document-aware" AND abs:passage AND abs:retrieval` | `"document-aware" passage retrieval` | abstract |
| Q05 | LQ1 | `abs:"document context" AND abs:"passage retrieval"` | `"document context" "passage retrieval"` | abstract |
| Q06 | LQ1 | `abs:"contextual retrieval" AND abs:chunk` | `"contextual retrieval" chunk` | abstract |
| Q07 | LQ1 | `abs:"long-context" AND abs:"embedding model" AND abs:retrieval` | `"long-context" "embedding model" retrieval` | abstract |
| Q08 | LQ2 | `abs:"score normalization" AND abs:fusion AND abs:retrieval` | `"score normalization" fusion retrieval` | abstract |
| Q09 | LQ2 | `abs:"rank fusion" AND abs:dense AND abs:retrieval` | `"rank fusion" dense retrieval` | ชื่อเรื่อง |
| Q10 | LQ3 | `abs:"chunking strategies" AND abs:retrieval` | `"chunking strategies" retrieval` | ชื่อเรื่อง |
| Q11 | LQ3 | `ti:chunking` | — (OpenAlex ให้ผล ~2,400 ส่วนใหญ่เป็นงานประยุกต์) | ชื่อเรื่อง |
| Q12 | LQ3 | `ti:chunk AND (abs:retrieval OR abs:RAG)` | — | ชื่อเรื่อง |
| Q13 | LQ3 | `ti:segmentation AND abs:"retrieval-augmented"` | — | ชื่อเรื่อง |
| S01–S03 | ทั้งหมด | — | งานที่อ้าง Günther 2024 / Conti 2025 / DAPR | abstract |

- ไม่จำกัดจำนวนผลต่อคำค้น (ดึงครบทุกหน้า) ยกเว้น arXiv ที่ API คืนได้สูงสุดตามที่ระบบให้ — จดจำนวนที่ได้จริงใน `PRISMA.md`
- คำค้นกว้าง "chunking + retrieval-augmented generation" ทาง OpenAlex (~2,000) **ไม่ใช้** เพราะเกือบทั้งหมดเป็นการนำ RAG ไปใช้ในโดเมน (ข้อจำกัด: อาจพลาดงานที่ไม่ได้ขึ้น arXiv และไม่มีคำค้นอื่นตรง)

## 4. เกณฑ์คัดเข้า / คัดออก

คัดเข้าเมื่อเข้าอย่างน้อยหนึ่งข้อ (และไม่ติดข้อคัดออก):
- **I1** เสนอหรือประเมินวิธีที่ให้ข้อมูลจากนอก chunk / passage (บริบทของเอกสาร, chunk ข้างๆ, ชื่อเรื่อง / heading) แก่ representation หรือคะแนนของ chunk เพื่อการค้นหา
- **I2** เสนอหรือประเมินวิธีตัด / ปรับขอบ / เลือกขนาด chunk โดยวัดผลด้วยการค้นหาหรือ QA แบบ RAG
- **I3** เสนอหรือประเมินการรวมคะแนน / อันดับจากหลาย representation หรือหลาย retriever (fusion, normalization, hybrid)
- **I4** สร้าง benchmark สำหรับการค้น chunk / passage ที่ต้องใช้บริบทของเอกสาร หรือการค้นภายในเอกสารยาว

คัดออก:
- **E1** ไม่ใช่งานค้นหา (เช่น สรุปความ, สร้างข้อความ, จำแนกประเภท) หรือ chunking ไม่ใช่เพื่อการค้น
- **E2** เฉพาะภาพ / เสียง / วิดีโอ / โค้ด / ตาราง โดยไม่มีส่วนข้อความทั่วไป
- **E3** ประยุกต์ RAG ในโดเมนโดยไม่ได้เสนอหรือเทียบวิธีตัด chunk / ให้บริบท / รวมคะแนนอย่างเป็นระบบ (เช่น สร้าง chatbot ของหน่วยงาน)
- **E4** ไม่ใช่ภาษาอังกฤษ
- **E5** ซ้ำ (รุ่นอื่นของงานเดียวกัน — เก็บรุ่นที่มีข้อมูลครบที่สุด)
- **E6** ไม่มี abstract หรือข้อมูลไม่พอตัดสิน และหาไม่ได้
- **E7** survey / position paper ที่ไม่มีผลทดลองของตัวเอง → **ไม่คัดออก แต่แยกเป็นกลุ่ม survey** (ใช้ค้นต่อ ไม่นับเป็นหลักฐาน)

## 5. ขั้นตอนคัดกรอง

1. รวมผลทุกแหล่ง ตัดซ้ำด้วย arXiv id → DOI → ชื่อเรื่องที่ normalize (ตัวพิมพ์เล็ก, ตัดเครื่องหมาย) — จดจำนวนที่ตัดใน `PRISMA.md`
2. **ขั้นชื่อเรื่อง** (เฉพาะระเบียนที่มาจากคำค้นกว้าง Q09–Q13 เท่านั้น): คัดออกเมื่อชื่อเรื่องชัดว่าเข้า E1–E4; ไม่แน่ใจ = ผ่านไปขั้น abstract
3. **ขั้น abstract** (ทุกระเบียนที่เหลือ): ตัดสินตาม I1–I4 / E1–E7 บันทึกรหัสเกณฑ์และเหตุผลสั้นทุกระเบียน
4. ผู้คัดกรอง: **Claude เป็นผู้คัดกรองคนเดียว** ตามเกณฑ์ที่เขียนไว้นี้ (ผู้ใช้อนุญาตให้ Claude ช่วยงานเอกสาร; ไม่ใช่ส่วนของวิธีในงานวิจัย)
   - ทุกการตัดสินมีเหตุผลใน `screening.csv` ให้ผู้ใช้ตรวจย้อนได้
   - ตรวจความสม่ำเสมอ: หลังคัดกรองครบ สุ่ม 10% ของที่คัดออกในขั้น abstract มาตัดสินซ้ำโดยไม่ดูผลเดิม แล้วรายงานอัตราที่ตรงกัน
5. **ไม่อ่านฉบับเต็ม** (ไม่ดาวน์โหลด PDF โดยไม่ได้รับอนุญาต) — การดึงข้อมูลทำจาก abstract และ metadata; ข้อจำกัดนี้จดในรายงาน

## 6. ข้อมูลที่ดึง (งานที่ผ่าน, `extraction.json`)

สายวิธี (lineage ของเว็บ #18), เกณฑ์ที่เข้า (I1–I4), ต้อง train / ใช้ LLM หรือไม่, งานค้นภายในเอกสารหรือทั้งคลัง, ชุดข้อมูล, ผลหลักที่ abstract บอก,
ความเกี่ยวข้องกับงานเรา (ยืนยัน / ขัดแย้ง / ทางเลือก / ตัวเทียบ), ปล่อยโค้ดหรือไม่ — และสรุป abstract ภาษาไทยตามกติกาใน `site/DESIGN.md`

## 7. การสังเคราะห์

- นับงานตามสายวิธี × ปี × เกณฑ์ (ตารางและ tab Evolution ของเว็บ)
- ตอบ LQ1–LQ4 แบบบรรยาย และระบุว่า**ข้ออ้าง "ไม่พบในงานที่ค้น" ของ REPORT 6.2 ยังจริงหรือไม่** หลังการค้นเป็นระบบ
- รายงาน PRISMA (จำนวนแต่ละขั้น) สร้างจากไฟล์อัตโนมัติ

## การเบี่ยงจาก protocol

- 2026-11-28 (ระหว่างค้น): arXiv API ตอบ 429 / OpenAlex ตอบ 401 ชั่วคราว → เพิ่มการรอแล้วลองใหม่ และให้ `search` ทำต่อจากคำค้นที่ค้างได้ (ไม่เปลี่ยนคำค้น)
- 2026-11-28 (ระหว่างค้น): OpenAlex ไม่ให้ใช้ `cursor=` เกินหน้าแรกโดยไม่มี API key (ต้องลงทะเบียนด้วยอีเมลผู้ใช้ — ไม่ทำ)
  → เปลี่ยนเป็น `page=` ซึ่งได้ผลชุดเดียวกัน (ทดสอบแล้ว: Q09 หน้า 1 + 2 = 297 ครบ); ไม่เปลี่ยนคำค้น
- 2026-11-28 (เริ่มคัดกรอง abstract, หลังอ่าน 20 ระเบียนแรก): เพิ่มเกณฑ์คัดออก **E8** = งานค้นหา / RAG ที่ไม่อยู่ใน I1–I4
  (เช่น graph RAG, เลือกหรือบีบอัด chunk หลังค้น, reranking ทั่วไป, agent) — เดิมไม่มีรหัสให้งานกลุ่มนี้; ไม่เปลี่ยนขอบเขตของการคัดเข้า
