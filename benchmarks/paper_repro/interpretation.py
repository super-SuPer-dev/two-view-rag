"""ข้อความอธิบายผลใน notebook (เขียนหลังจากดูผลที่รันได้จริง) build_notebook.py นำไปใส่ใต้แต่ละตาราง"""

INTERP = {}

INTERP["table1"] = r"""
### ผล Table 1

- **J2b (jina-embeddings-v2-base-en) ตรงกับ paper ถึงทศนิยม 4 ตำแหน่งทุกช่อง** (0.8486 / 0.8495, 0.7084 / 0.8249, 0.7535 / 0.8498)
- J2s (small) ที่ paper บอกว่าใช้ ได้ตัวเลขต่างออกไป (0.880 / 0.881, 0.741 / 0.848, 0.792 / 0.852) แต่แนวโน้มเหมือนกัน
- สรุป: **ตัวเลขใน Table 1 ของ paper มาจาก v2-base** ไม่ใช่ v2-small ตามที่เขียนในเนื้อหา
  (ตรงกับ `examples.ipynb` ของ repo ทางการที่โหลด `jina-embeddings-v2-base-en`)
- ข้อสรุปของ paper ยังเป็นจริงทั้งสองโมเดล: ประโยคที่ไม่มีคำว่า Berlin ได้คะแนนสูงขึ้นมากด้วย late chunking
  ส่วนประโยคแรกที่มีคำว่า Berlin อยู่แล้วแทบไม่เปลี่ยน
"""

INTERP["fig3"] = r"""
### ผล Figure 3

ข้อสังเกตของ paper (Section 4.2) กับผลของเรา:

| ข้อความใน paper | ผลของเรา |
|---|---|
| late ดีกว่า naive โดยเฉพาะเมื่อ chunk เล็ก | ✔ ทุกชุดที่ไม่ใช่ synthetic ช่องว่างกว้างสุดที่ chunk 4-16 token (เช่น SummScreenFD 58 → 90, QMSum 29 → 54 ที่ chunk 4) แล้วแคบลงเมื่อ chunk ใหญ่ขึ้น |
| NFCorpus: late ดีกว่าเสมอ | ✔ ดีกว่าทุกขนาด chunk (ห่าง 3-7 จุด) |
| reading comprehension บางชุด naive ดีกว่าเมื่อ chunk ใหญ่ | ✔ 2WikiMultiHopQA (chunk 32-256), SummScreenFD และ NarrativeQA ที่ 256-512, QMSum ที่ 512 |
| Needle / Passkey: late ไม่ช่วยเพราะบริบทรอบๆ ไม่เกี่ยวกับคำตอบ | ✔ ชัดมาก late แพ้ naive ตั้งแต่ chunk 8 (Needle) และ 64 (Passkey) ขึ้นไป และแพ้หนักที่ chunk ใหญ่ (Passkey 512: 81.5 vs 53.7) |

ข้อสังเกตเพิ่ม: Passkey ที่ chunk เล็ก (4-16) late ได้ 100 ทุกขนาด แปลว่าเมื่อ chunk เล็กพอ ข้อมูลของ "เข็ม" ไม่ถูกเจือจาง
แต่เมื่อ chunk ใหญ่ขึ้น embedding ของ chunk ที่มี passkey ถูกบริบทที่ไม่เกี่ยวข้องรอบข้างกลบ
"""

INTERP["fig4"] = r"""
### ผล Figure 4

- **late (long late chunking) ดีกว่า naive ชัดเจนเมื่อ chunk เล็ก** ทั้ง 3 ชุด
  (chunk 8: 2Wiki 92.3 → 97.3, SummScreenFD 70.6 → 91.7, QMSum 39.2 → 62.4) ตรงกับ paper
- เมื่อ chunk ใหญ่ (256-512) ทั้งสองวิธีใกล้กัน และ naive ชนะเล็กน้อยที่ 512 บน SummScreenFD / QMSum เหมือนในกราฟของ paper
- ตาราง Figure 4 − Figure 3 ด้านบน: **การไม่ตัดเอกสารทำให้คะแนนสูงขึ้น** บน QMSum (late +7 ถึง +9 จุด, naive +5 ถึง +9 จุด)
  และ 2WikiMultiHopQA (late +6 ถึง +7 จุด, naive +2 ถึง +6 จุด) ตรงกับที่ paper เขียนว่า
  "nDCG สูงกว่า Section 4.2 เพราะการตัดทำให้ข้อมูลหาย" และ long late chunking แก้ปัญหานี้ได้
  ส่วน SummScreenFD แทบไม่เปลี่ยน (±1 จุด) และ late ได้ประโยชน์จากการไม่ตัดมากกว่า naive ในทั้ง 2 ชุดที่เปลี่ยน

ข้อควรรู้: long late chunking ของ repo ทางการไม่เติม [CLS] / [SEP] ให้หน้าต่างกลางเอกสาร (หน้าต่างที่ 2 เป็นต้นไปเริ่มด้วย token ธรรมดา)
เราทำตามนั้นเพื่อให้ผลเทียบกับ paper ได้ ซึ่งต่างจาก `long_late_chunking.ipynb` ของเราที่ใส่ [CLS] + prefix ทุกหน้าต่าง
"""

INTERP["table5"] = r"""
### ผล Table 5

- **14 จาก 16 ช่องตรงกับ paper ทุกตำแหน่งทศนิยม** หรือต่างไม่เกิน 0.5 จุด
- ช่องที่ต่าง: NarrativeQA chunk 128 / 512 ของเราได้ 47.68 / 46.39 ส่วน paper ได้ 46.28 / 47.63
  ตัวเลขเกือบเท่ากันแต่ **สลับแถว** สาเหตุที่เป็นไปได้: เราใช้ NarrativeQA ของ LongEmbed ส่วน repo ทางการใช้ NarrativeQA ของ MTEB
  (`narrativeqa` คนละชุดย่อยกับ LongEmbed) หรือ paper ใส่แถวสลับกัน
- ข้อสรุปของ paper ยังเป็นจริง: chunk ดีกว่าไม่ chunk ใน 3 จาก 4 ชุด (ยกเว้น SummScreenFD)
  และตัดที่ 8192 ดีกว่าตัดที่ 192 ทุกชุด (โมเดล long-context ยังได้เปรียบ)
"""

INTERP["table6"] = r"""
### ผล Table 6

**พบว่าหัวคอลัมน์ใน Table 6 ของ paper น่าจะสลับกัน**
- คอลัมน์ "w/ overlap" ของ paper (64.2, 23.5, 33.3, 63.4 / 66.1, 30.0, 33.8, 64.7) **เท่ากับ Table 2 ของ paper และเท่ากับผลไม่ overlap ของเรา**
  ทั้งที่ Section 4.1 บอกว่า Table 2 ใช้ chunk ไม่ซ้อนกัน
- คอลัมน์ "w/o overlap" ของ paper ฝั่ง late (65.9, 30.5, 34.0, 64.9) ใกล้กับผล **มี** overlap ของเรามาก (65.8, 30.6, 34.1, 64.9)
- ฝั่ง naive "w/o overlap" ของ paper (61.7, 22.8, 32.8, 64.5) ไม่ตรงกับอะไรของเรา น่าจะเพราะ repo ทางการไม่มีโค้ด overlap
  และเรานิยาม overlap เอง (chunk ถัดไปเริ่มก่อนขอบ 16 token) อาจต่างจากที่ผู้เขียนทำ

ผลของเรา (ถ้าเชื่อการนิยาม overlap ของเรา):
- **late:** overlap แทบไม่มีผล (ต่าง −0.3 ถึง +0.6 จุด) ตรงกับข้อสรุปของ paper
- **naive:** overlap ช่วยบางชุด (NFCorpus +5.0, TRECCOVID +2.0, SciFact +1.1) ต่างจาก paper ที่บอกว่าไม่ช่วย
  เพราะ chunk ที่ซ้อนกันเป็นการให้บริบทข้างเคียงกับ naive chunking ทางหนึ่ง แต่ late chunking ได้บริบทนั้นอยู่แล้ว
"""

INTERP["table2"] = r"""
### ผล Table 2

**ตัวเลขตรงกับ paper มาก:** จาก 50 ค่าที่รันได้ ต่างจาก paper เฉลี่ย 0.14 จุด, 46 ค่าต่างไม่เกิน 0.5 จุด
- J2s ตรงเกือบทุกค่า (ต่างไม่เกิน 0.25 จุด) ทั้ง 4 ชุดข้อมูลและ 3 วิธีตัด chunk
- J3 บน SciFact ต่างไม่เกิน 0.25 จุด (J3 รันใน bf16 ตาม config ของโมเดล อาจต่างจากเครื่องผู้เขียนเล็กน้อย)
- ค่าที่ต่างที่สุดเป็นของ Nom แบบ fixed ทั้งหมด: TRECCOVID naive 74.7 vs 72.9, FiQA naive 38.0 vs 37.0 / late 37.6 vs 38.3, TRECCOVID late 74.3 vs 75.0
  ส่วน Nom แบบ sentences / semantic ตรงกับ paper ทุกค่า เราไม่พบสาเหตุที่แน่ชัด
  (เป็นไปได้ว่า nomic-embed-text-v1 บน Hugging Face ถูกอัปเดตหลัง paper หรือ sentence-transformers ของผู้เขียนตัดความยาวต่างจากเรา)

**ข้อสรุปของ paper:** "late ดีกว่า naive แทบทุกกรณี"
- คิดเฉพาะ 8 ช่องที่ครบทุกวิธี: late ดีขึ้นเฉลี่ย 2.80% (sentences), 2.94% (fixed), 2.34% (semantic)
  ส่วน paper บน 8 ช่องเดียวกันได้ 2.76%, 3.21%, 2.38% ตรงกันดี
  (ตัวเลข 3.63% / 3.46% / 2.70% ในเนื้อหา paper คิดจาก 12 ช่อง ซึ่งรวม J3 ที่ late ช่วยมากที่สุด)
- late ชนะหรือเสมอ naive 8/8 ช่องใน sentences และ semantic, 6/8 ใน fixed (แพ้ Nom บน SciFact และ FiQA เล็กน้อย)
- **late ช่วยมากเมื่อ chunk ขาดบริบท:** NFCorpus + J2s fixed (23.6 → 30.1) และ FiQA + J2s sentences (30.4 → 33.9)
  แต่แทบไม่ช่วยกับ Nom บน SciFact / NFCorpus (ต่างไม่ถึง 1 จุด) ซึ่ง paper ก็ได้ผลแบบเดียวกัน

ข้อควรรู้: TRECCOVID มีบางเอกสารยาวเกิน 8192 token ซึ่ง jina-v2 รับไม่ได้ (ALiBi สร้างไว้แค่ 8192 ตำแหน่ง)
เราจึงตัดเอกสารเหล่านั้นที่ 8192 ตอน late chunking (repo ทางการไม่ได้ตัด) ผลยังตรงกับ paper
"""

INTERP["table4"] = r"""
### ผล Table 4

- **รันเฉพาะ late และ naive** ส่วน contextual (ต้องดาวน์โหลด Phi-3.5 7.6GB) ยังไม่ได้รัน
  รันต่อได้ด้วย `uv run python run_all.py tab4`
- **ตัวเลขไม่ตรงกับ paper** (ของเราสูงกว่าทุกช่อง) ลองทั้ง J2s และ J2b แล้วก็ไม่ตรง paper ไม่ได้ระบุพอให้ทำซ้ำค่าที่แน่นอนได้
- **แต่แนวโน้มตรงกันทั้งหมด:**
  - naive: chunk แรก (มีชื่อ ACME) ได้คะแนนสูงสุด ส่วน chunk ที่ถูก (ประโยค 2) ได้แค่อันดับ 3 (paper ได้อันดับ 2)
  - late: **chunk ที่ถูกได้คะแนนสูงสุด** (0.929) และทุก chunk ได้คะแนนใกล้กัน (0.89-0.93) เหมือนใน paper
  - ช่องว่างระหว่าง late กับ naive ของ chunk ที่ไม่มีชื่อบริษัทกว้าง (0.10-0.15) ส่วน chunk แรกต่างแค่ 0.02
- ข้อสังเกต: late chunking ทำให้ทุก chunk ในเอกสารคล้าย query มากขึ้นพร้อมกัน (chunk ที่ผิดก็ได้ 0.89)
  ตรงกับปัญหา "chunk พี่น้องกลืนกัน" ที่เราเจอใน `long_late_chunking.ipynb`
"""

INTERP["summary"] = r"""
## 9. สรุปการทำซ้ำ

| ส่วน | ผล |
|---|---|
| Table 1 | ✔ ตรงทศนิยม 4 ตำแหน่ง **เมื่อใช้ jina-v2-base** (paper เขียนว่าใช้ v2-small แต่ตัวเลขมาจาก base) |
| Table 2 | ✔ 50/72 ค่า ต่างเฉลี่ย 0.14 จุด (46 ค่าต่างไม่เกิน 0.5) ยังขาด J3 บน 3 ชุดข้อมูล และ Nom บน TRECCOVID 4 ค่า |
| Figure 3 | ✔ แนวโน้มตรงทุกข้อ: late ช่วยมากเมื่อ chunk เล็ก, แพ้ naive บน Needle / Passkey เมื่อ chunk ใหญ่ |
| Figure 4 | ✔ long late chunking ดีกว่า naive เมื่อ chunk เล็ก และได้คะแนนสูงกว่าการตัดเอกสาร (Figure 3) |
| Table 5 | ✔ 14/16 ค่าต่างไม่เกิน 0.5 จุด (NarrativeQA 2 ค่าสลับแถว) |
| Table 6 | ⚠ หัวคอลัมน์ใน paper น่าจะสลับกัน (ค่า "w/ overlap" เท่ากับ Table 2 ที่ไม่ overlap) |
| Table 4 | ⚠ แนวโน้มตรง แต่ตัวเลขไม่ตรง ยังไม่ได้รัน contextual |
| Table 3 | ✘ ไม่ได้ทำ (ต้อง fine-tune โมเดล) |

**ข้อสรุปหลักของ paper ทำซ้ำได้:** late chunking ดีกว่า naive chunking อย่างสม่ำเสมอบน BeIR (ราว 2-3% relative)
โดยไม่ต้อง train เพิ่ม และช่วยมากที่สุดเมื่อ chunk เล็กหรือขาดบริบท

**สิ่งที่ paper เขียนไม่ตรงกับตัวเลข/โค้ด (เจอระหว่างทำซ้ำ):**
1. Table 1 ใช้ jina-v2-base ไม่ใช่ small
2. Table 6 หัวคอลัมน์ w/ กับ w/o overlap สลับกัน
3. semantic chunking ในโค้ดทางการใช้โมเดลที่กำลังวัดผลเป็นตัวคำนวณความคล้าย (ค่า default) แต่ paper เขียนว่าใช้ J2s
   (เราทำตาม paper และได้ตัวเลขตรงกับ paper)

**เชื่อมกับงานของเรา:** Figure 3 (Needle / Passkey) และ Table 4 แสดงด้านลบของ late chunking ที่ paper พูดถึงสั้นๆ
คือเมื่อบริบทรอบข้างไม่เกี่ยวข้อง หรือ chunk ใหญ่ late chunking ทำให้ embedding ถูกบริบทกลบ และ chunk ในเอกสารเดียวกันคล้ายกันขึ้น
ตรงกับปัญหาที่ `long_late_chunking.ipynb` ทดลองไว้ (sibling cosine, ESG)
"""
