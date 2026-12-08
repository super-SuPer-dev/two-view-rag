# Late Chunking กับการค้นหา chunk: ให้บริบทเท่าที่ chunk ขาด แล้วรวมกับ naive แบบ z-max (ไม่ใช้ LLM ไม่ฝึกโมเดล)

*ร่างรายงาน ฉบับที่ 4 — CP413203 Special Topic in Advanced Computing (RAG), ภาคเรียนที่ 2/2026*
*ตัวเลขของการทดลองทั้งหมดมาจาก `RESULTS.md` (อ้างเป็น [R…]) และ `../paper_repro/results/` ยกเว้นตัวเลขที่ระบุว่าอ้างจาก paper อื่น; สคริปต์อยู่ในภาคผนวก; ฉบับก่อนหน้าเก็บไว้ที่ `REPORT_v3.md` / `REPORT_v2.md`*
*ตรวจตัวเลขทุกหัวข้อเทียบกับ `RESULTS.md` / `results/*.json` แล้วเมื่อ 2026-12-08 (รวมผลส่วนต่อยอด R67–R72)*

---

## บทคัดย่อ

Late chunking (Günther et al., 2024) encode เอกสารทั้งก้อนก่อน แล้วเฉลี่ย token ตามช่วงของ chunk เพื่อให้ chunk รู้บริบท
งานนี้ถามว่าแนวคิดนี้ช่วยหรือทำร้ายการค้นหา chunk เมื่อไหร่ เพราะอะไร และปรับปรุงได้หรือไม่ภายใต้เงื่อนไข **ไม่ใช้ LLM และไม่ fine-tune**
ทดลองบน Qasper, NitiBench / WangchanX (กฎหมายไทย), BEIR, ConTEB 21 ชุด และ CRAwLeR-DK กับ 8 โมเดล embedding

1. **late chunking ทั้งเอกสารทำให้ embedding ของ chunk ในเอกสารเดียวกันกลืนกัน** (cosine ระหว่างมาตราติดกัน {{v diag_late_niti.json :: short (<= 8,192 token) :: late-self :: adj_cos | .2f}} → {{v diag_late_niti.json :: short (<= 8,192 token) :: late-law :: adj_cos | .2f}} เมื่อขยายบริบทจากตัวเองเป็นทั้งฉบับ)
   จึงทำร้ายงานที่ chunk ครบในตัว (NitiBench jina-v3 MRR@10 {{v head_local.json :: niti_J3 :: naive :: score | .3f}} → {{v head_local.json :: niti_J3 :: ทั้งเอกสาร :: score | .3f}}) แต่ช่วยเมื่อ chunk ขาดข้อมูล (ConTEB football {{v head_local.json :: conteb_football_J3 :: naive :: score | .1f}} → {{v head_local.json :: conteb_football_J3 :: ทั้งเอกสาร :: score | .1f}})
   — หลักที่ได้: **บริบทที่ดีคือบริบทที่มีข้อมูลที่ chunk ขาด** และบริบทส่วนเกินทุกแบบทำให้ embedding กลืนกัน
2. ใน ConTEB ข้อมูลที่ chunk ขาดเกือบทั้งหมดอยู่**ต้นเอกสาร** (ชื่อคน / บริษัท / เมือง) การให้ chunk เห็นหัวเอกสาร 64–128 token
   แล้ว**เฉลี่ยเฉพาะ token ของ chunk** (P-pool) ได้ผลดีเท่ากับวิธีเดิม "ต่อชื่อเรื่องเป็นข้อความ" บนชุดเหล่านั้น
   และทนกว่ามากเมื่อ chunk ครบในตัว (NitiBench {{v prefix_baseline.json :: NitiBench / J3 :: P-pool | .1f}} vs {{v prefix_baseline.json :: NitiBench / J3 :: P-text | .1f}}) เพราะไม่เอา token ของหัวเอกสารมาเฉลี่ยรวม
   การเพิ่มช่วงรอบตัว ±32 token (N2) จำเป็นเมื่อข้อมูลอยู่ chunk ข้างๆ: ConTEB insurance ({{v prefix_baseline.json :: ConTEB insurance / J3 :: P-pool | .0f}} → {{v prefix_baseline.json :: ConTEB insurance / J3 :: N2 | .0f}}), squad ({{v groupD.json :: squad-conteb-eval/J2s :: P-pool | .0f}} → {{v groupD.json :: squad-conteb-eval/J2s :: N2 | .0f}})
   และ CRAwLeR-DK กฎหมายเดนมาร์กที่คำถามถูกคัดให้ต้องใช้ chunk ข้างๆ (naive {{v crawler_eval.json :: J3 :: naive :: ndcg10 | .0f}} → ±32 {{v crawler_eval.json :: * :: ±32 :: ndcg10 | min .0f}}–{{v crawler_eval.json :: * :: ±32 :: ndcg10 | max .0f}}) ซึ่งที่นั่นหัวเอกสารของกฎหมายยาว 32k token ไม่ช่วย
3. **z-max** = z-score ต่อ query ของคะแนน naive และคะแนนแบบมีบริบท แล้วเลือกค่าที่สูงกว่า ทำให้ไม่ต้องรู้ล่วงหน้าว่า chunk ขาดบริบทหรือไม่
   บน {{v zpool.json :: summary :: held-out รวม B+C :: n | d}} การทดลองที่ไม่ได้ใช้เลือกค่า z(naive, N2) ดีกว่า naive ได้ถึง {{calc max([v["z(n,N2)"] - v["naive"] for v in [zpool.json :: B :: *] + [zpool.json :: C :: *]]) | +.1f}} จุด และแย่กว่า naive เกิน 1.5 จุดเพียงครั้งเดียว
   ({{calc min([v["z(n,N2)"] - v["naive"] for v in [zpool.json :: B :: *] + [zpool.json :: C :: *]]) | .1f}}, us_constitution; การทดลองที่รันภายหลังเพิ่ม jina-v3 บน mldr {{calc [big_j3.json :: mldr-conteb-eval :: z(n,N2)] - [big_j3.json :: mldr-conteb-eval :: naive] | .1f}} [R41])
   ยืนยันอีกรอบกับ {{v groupD.json :: *-summary | count d}} การทดลองบนชุดที่ไม่เคยดูเลย (ค่าล็อกก่อนรัน): ดีที่สุดทั้งค่าเฉลี่ยและกรณีแย่สุด (แย่กว่า naive ไม่เกิน {{calc -[groupD.json :: summary :: z(n,N2) :: worst_vs_naive] | .1f}})
   และให้ผลทางเดียวกันกับโมเดลที่แรงกว่า (nomic-embed v1.5, multilingual-e5-large: ดีกว่า naive เฉลี่ย {{calc min(mean([v["z(n,N2)"] - v["naive"] for v in [strong_models.json :: *~Nom15]]), mean([v["z(n,N2)"] - v["naive"] for v in [strong_models.json :: *~ME5L]])) | +.0f}} ถึง {{calc max(mean([v["z(n,N2)"] - v["naive"] for v in [strong_models.json :: *~Nom15]]), mean([v["z(n,N2)"] - v["naive"] for v in [strong_models.json :: *~ME5L]])) | +.0f}} จุด);
   ใช้กับคลังใหญ่ได้ด้วยการประมาณ mean / std จากตัวอย่างสุ่ม 1,000 เวกเตอร์
4. **จุดอ่อนที่เหลือ และกฎระดับคลัง**: z-max ยังห่างจากตัวที่ดีกว่าระหว่าง naive กับ N2 ได้ถึง {{calc max([max(v["naive"], v["N2"]) - v["z(n,N2)"] for v in [zpool.json :: B :: *]]) | .0f}} จุดบนชุดชีวประวัติ
   เพราะ naive ให้คะแนนโดดเด่นกับ chunk แรกที่มีชื่อ entity ซึ่ง z-max เลือกแทน chunk ที่ถูกในเอกสารเดียวกัน
   ลองแก้ 8 แบบ (รวมการให้ attention ของโมเดลเลือกบริบทเอง) ทุกแบบที่แก้ได้ทำร้ายชุดอื่น
   ทางที่ดีที่สุดที่พบคือกฎระดับคลังที่ไม่ใช้เฉลย "ใช้ z-max; ถ้า first_gap ≥ 0.30 ให้เลือกเอกสารด้วย z-max แต่เรียง chunk ในเอกสารด้วย N2"
   ซึ่งชนะ z-max ทั้ง 4 ตัววัดบน {{calc count([v for v in [corpus_select.json :: *] if "score" in v]) | d}} การทดลอง (21 ชุด, 5 โมเดล) และผ่านเกณฑ์ที่ตั้งก่อนรันกับโมเดลใหม่ 3 ตัว ({{calc count([v for v in [validate_rule.json :: *] if "score" in v]) | d}} การทดลอง)
   แต่ขอบของเกณฑ์ไม่นิ่ง (ชุดที่ห้ามเปลี่ยนอยู่ต่ำกว่าเกณฑ์เพียง {{calc 0.30 - [validate_rule.json :: C|mldr-conteb-eval|Nom :: stats :: first_gap] | .3f}}) จึงเป็นตัวเลือกเสริม ไม่ใช่วิธีหลัก (หัวข้อ 4.7)
5. **ประโยชน์ส่งถึงคำตอบของ LLM**: ConTEB football (qwen3.8-27b, top-5) ตอบถูก {{v e2e_manual_review.json :: football :: naive :: correct | d}} → {{v e2e_manual_review.json :: football :: z-max :: correct | d}} จาก {{v e2e_manual_review.json :: football :: n_differ | d}} ข้อที่คำตอบต่างกัน
   และคำตอบผิดอย่างมั่นใจลดจาก {{v e2e_manual_review.json :: football :: naive :: wrong_confident | d}} เหลือ {{v e2e_manual_review.json :: football :: N2 :: wrong | d}}; ยืนยันด้วยคำถามใหม่อีก {{v e2e_big_scores.json :: football :: n | d}} ข้อต่อชุด: football ดีขึ้นอย่างมีนัยสำคัญ (ตอบไม่ทราบ {{v e2e_big_scores.json :: football :: naive :: unknown | %.0f}}% → {{v e2e_big_scores.json :: football :: z-max :: unknown | %.0f}}%)
   ส่วนชุดที่ chunk ครบในตัว z-max ไม่ต่างจาก naive อย่างมีนัยสำคัญ ขณะที่ N2 อย่างเดียวแย่ลง [R37]
6. เทียบกับโมเดล InSeNT ที่ train มา (Conti et al., EMNLP 2025) บนข้อมูลและโค้ดประเมินเดียวกัน วิธีที่ไม่ train นี้ได้สูงกว่า 4 / 5 ชุด
   แต่ตัวเลขที่ paper ของ InSeNT รายงานสูงกว่าที่ทำซ้ำได้จากโมเดลที่ปล่อยออกมามาก (football {{v paper_reported.json :: conti2025_insent :: InSeNT :: football | .1f}} vs {{v insent_eval_p1_e1.json :: football :: InSeNT-late | .1f}}) จึงยังอ้างว่าดีกว่า SOTA ไม่ได้
7. **ใน pipeline RAG มาตรฐาน** (BM25 + dense → RRF → cross-encoder reranker, {{v std_pipeline.json :: * | count d}} ชุด) pipeline มาตรฐานเองไม่แก้ปัญหา chunk ขาดบริบท (football {{v std_pipeline.json :: A|football :: STD :: nDCG@10 | .1f}} vs dense z-max {{v std_pipeline.json :: A|football :: D-z :: nDCG@10 | .1f}})
   ใส่หลักเดียวกันที่ reranker — z-max ของคะแนน reranker แบบ chunk อย่างเดียวกับแบบหัวเอกสาร + chunk — ร่วมกับ dense z-max ได้ nDCG@10 {{v std_pipeline.json :: * :: STD :: nDCG@10 | mean .1f}} → {{v std_pipeline.json :: * :: STD+ours+zR :: nDCG@10 | mean .1f}}
   (ดีขึ้นมีนัยสำคัญ {{calc count([c for c in [std_pipeline.json :: * :: STD+ours+zR − STD] if c[1] > 0]) | d}} / แย่ลง {{calc count([c for c in [std_pipeline.json :: * :: STD+ours+zR − STD] if c[2] < 0]) | d}} จาก {{v std_pipeline.json :: * | count d}} ชุด; ออกแบบหลังเห็นผลรอบแรก) และคำตอบ football ดีขึ้นอย่างมีนัยสำคัญ แต่คำตอบ covid-qa แย่ลงเล็กน้อย ({{v std_pipeline_scores.json :: covid-qa :: STD+ours+zR − STD :: 0 | .3f}} F1);
   ให้ reranker เห็น ±32 ด้วย (แบบที่ล็อกก่อนรัน) ได้ {{v std_pipeline2.json :: * :: STD+ours+zN2R :: nDCG@10 | mean .1f}} และแก้ insurance ที่พังทุกแบบ ({{v std_pipeline2.json :: A|insurance :: STD+ours+zR :: nDCG@10 | .1f}} → {{v std_pipeline2.json :: A|insurance :: STD+ours+zN2R :: nDCG@10 | .1f}}) แต่ชุดอื่นแย่กว่าแบบไม่มี ±32 เล็กน้อย;
   รวมสองคะแนนด้วยผลรวม z-score แทน max ได้ {{v rerank_confirm.json :: summary :: bge :: STD+ours+zsumN2 | .1f}} ({{v rerank_confirm.json :: summary :: bge :: STD+ours+zsumN2 − STD :: mean | +.1f}} เทียบ STD)
   — **ยืนยันแบบล็อกล่วงหน้ากับ reranker ตัวที่สอง** (gte-multilingual-reranker-base: {{v rerank_confirm.json :: summary :: gte :: STD+ours+zsumN2 − STD :: mean | +.1f}} เทียบ STD, ดีขึ้น {{v rerank_confirm.json :: summary :: gte :: STD+ours+zsumN2 − STD :: sig_up | d}} / แย่ลง {{v rerank_confirm.json :: summary :: gte :: STD+ours+zsumN2 − STD :: sig_down | d}} ชุด) [R53] — ครบวงจร insurance ตอบถูก {{v e2e_more_scores_n2.json :: insurance :: STD+ours+zsumN2 :: score | %.0f}}% vs STD {{v e2e_more_scores_n2.json :: insurance :: STD :: score | %.0f}}%
   เมื่อส่ง ±32 ให้ LLM ด้วย, และ covid-qa {{v e2e_more_scores.json :: covid-qa :: n | d}} ข้อไม่ต่างจาก STD ({{v e2e_more_scores.json :: covid-qa :: STD+ours+zsumN2 − STD :: 0 | .3f}}) (หัวข้อ 5.1)
   ใน pipeline นี้ dense แบบ N2 ล้วนได้ไม่แพ้ dense z-max (ที่ zsum: {{v dense_ablation.json :: summary :: mean :: n2only :: zsum(c,n2) :: nDCG@10 | .2f}} vs {{v dense_ablation.json :: summary :: mean :: z :: zsum(c,n2) :: nDCG@10 | .2f}}) และทั้งคู่ดีกว่า dense naive ({{v dense_ablation.json :: summary :: mean :: naive :: zsum(c,n2) :: nDCG@10 | .2f}}) [R54]
   — ยืนยันแบบล็อกกับ gte ว่า N2 ล้วนไม่ด้อยกว่า ({{v dense_confirm_gte.json :: summary :: gte :: all :: diff :: n2only − z|zsum(c,n2) :: mean | +.2f}} จุด, ขอบล่าง CI {{v dense_confirm_gte.json :: summary :: gte :: all :: diff :: n2only − z|zsum(c,n2) :: ci_lo | +.2f}}) [R56]

---

## 1. ที่มาและคำถามวิจัย

งานเริ่มจากการ reproduce GraLC-RAG (arXiv:2603.22633) ซึ่งเสนอ structure-aware late chunking และรายงานว่าดึงได้จากหลาย section กว่า {{v paper_reported.json :: gralc2026 :: section_coverage_ratio | .1f}} เท่า
การทดลองซ้ำ (`../gralc_repro/RESULTS.md`) พบว่าตัวเลขนั้นมาจาก bug ของตัววัด (chunk ไม่มี label ถูกนับเป็น 1 section;
เทียบ "Methods" กับ "methods" จน CS Recall = {{v ../gralc_repro/results/summary.json :: oracle :: fulltext :: oracle_CSR_v1 | .0f}} แม้ใน oracle) ผู้เขียนแก้ใน repo ภายหลังแต่ตัวที่แก้ยังไม่ผ่าน oracle ({{v ../gralc_repro/results/summary.json :: oracle :: fulltext :: oracle_CSR_fixed | .3f}})
เมื่อวัดให้ถูก (oracle {{v ../gralc_repro/results/summary.json :: oracle :: fulltext :: oracle_CSR_imrad | .3f}}) ความต่างระหว่างวิธีหายไป คำถามที่เหลือจึงเป็นเรื่องของ late chunking เอง

- **RQ1** late chunking ช่วยหรือทำร้ายการค้นหา chunk เมื่อไหร่
- **RQ2** ทำไม
- **RQ3** ปรับปรุงได้หรือไม่ โดยไม่ใช้ LLM และไม่ fine-tune
- **RQ4** ผลที่ได้ส่งถึงคำตอบของระบบ RAG จริงหรือไม่ และเทียบกับวิธีที่มีอยู่อย่างไร

**นิยาม** (ทุกวิธีต่างกันที่ "chunk เห็นอะไรตอน encode" และ "เฉลี่ย token ไหน")

| ชื่อ | input ตอน encode | เฉลี่ย token ของ |
|---|---|---|
| naive | chunk อย่างเดียว | chunk (+ token พิเศษ ตามปกติของโมเดล) |
| late (ทั้งเอกสาร) | ทั้งเอกสาร (เกิน 8,192 token: window 8,192 ซ้อน 256) | chunk |
| ±m | chunk ± m token รอบตัว | chunk |
| P-text | ข้อความ "หัวเอกสาร H token + ขึ้นบรรทัด + chunk" (แบบ DAPR / title-chain) | ทุก token |
| P-pool | [CLS] instr หัวเอกสาร H token [SEP] chunk [SEP] | chunk |
| N2 | [CLS] instr หัวเอกสาร H token [SEP] chunk ± 32 [SEP] | chunk |
| z(naive, X) | — | รวมคะแนน naive กับ X ด้วย z-max (หัวข้อ 4.2) |

H = 64 token (jina-v2-small, mE5) / 128 token (jina-v3); ถ้าช่วงที่ต้องเห็นติดหรือทับหัวเอกสาร ใช้ข้อความต่อเนื่องจากต้นเอกสารแทน

## 2. การตั้งค่าการทดลอง

| ส่วน | รายละเอียด |
|---|---|
| Qasper (test) | 416 paper, {{v qasper.json :: n_questions | ,d}} คำถามที่มี evidence เป็น paragraph; ค้นภายใน paper; EvRecall@B = สัดส่วน evidence ที่ครอบคลุม ≥ 50% เมื่อดึงข้อความ **งบคำเท่ากัน** B คำ |
| NitiBench-CCL | {{v nitibench.json :: n_questions | ,d}} คำถามกฎหมายไทย, คลัง {{v nitibench.json :: corpus | ,d}} มาตรา; ค้นทั้งคลัง; MRR@10 |
| WangchanX-Legal-ThaiCCL (train) | สุ่ม 2,000 คำถามที่ไม่ซ้ำ NitiBench test บนคลัง 5,127 มาตราเดิม (ใช้เป็น held-out) |
| BEIR | NFCorpus, SciFact, FiQA; nDCG@10 โดยคะแนนเอกสาร = max ของ chunk |
| ConTEB (Conti et al., 2025) | 21 ชุด; ค้นทั้งคลังของชุด; nDCG@10 (esg-reports มีเฉลยหลาย chunk) |
| CRAwLeR-DK (2026) | กฎหมายเดนมาร์ก 7 ฉบับ, 7,743 chunk, {{v std_pipeline2.json :: X|CRAwLeR-DK :: n_q | d}} คำถามที่ต้องใช้ chunk ข้างๆ / ที่ถูกอ้างถึง; nDCG@10, Recall@10 |
| โมเดล | jina-v2-small (J2s), jina-v2-base, nomic-embed-text-v1, jina-embeddings-v3 (J3, multilingual), multilingual-e5-base (mE5), nomic-embed-text-v1.5, multilingual-e5-large, all-MiniLM-L6-v2; BGE-M3 / BM25 / InSeNT เป็นตัวเทียบ |
| สถิติ | 95% paired bootstrap (1,000 รอบ) ของส่วนต่างต่อคำถาม |
| เงื่อนไข | ไม่ใช้ LLM ปรับข้อมูล, ไม่ fine-tune (LLM ใช้เป็นผู้ตอบในการประเมินหัวข้อ 5 เท่านั้น); GPU RTX 5070 Ti 16 GB |

**การแยกชุดเลือกค่ากับชุดยืนยัน** — ค่า H, m และวิธีรวมคะแนนเลือกจาก **กลุ่ม A** แล้วล็อกไว้ก่อนรันกลุ่ม B และ C

| กลุ่ม | ชุด | การทดลอง |
|---|---|---|
| A เลือกค่า | BEIR NFCorpus / SciFact (fixed 256, กลุ่ม 5 ประโยค), ConTEB football / geography / insurance / covid-qa / narrative-qa, NitiBench | {{v fusion3.json :: * | count d}} (J2s / mE5 / J3) |
| B held-out ConTEB | us-presidents, scientists, companies, physicists, authors, dates, tech-qa, maritime-qa, us_constitution, esg-reports | {{v zpool.json :: summary :: B (held-out ConTEB) :: n | d}} (J2s / J3) |
| C held-out ที่คาดว่า naive ดีกว่า | WangchanX (mE5, J3), Qasper ภายใน paper (J2s, J3), ConTEB mldr (J2s) | {{v heldout2.json :: *-summary | count d}} |
| D ไม่เคยดูเลย (ล็อกค่าก่อนรัน, หลังสรุปวิธีแล้ว) | ConTEB us_constitution test_8k / hard_test_8k, narrative_qa_non_0, football-max, squad | {{v groupD.json :: *-summary | count d}} |
| E ยืนยันกฎระดับคลัง (หัวข้อ 4.7, ล็อกกฎก่อนรัน) | โมเดลที่ไม่เคยใช้เลือกกฎ (jina-v2-base, nomic v1, MiniLM) × ConTEB ภาษาอังกฤษ 21 ชุด | {{v validate_rule.json :: * | count d}} |

Baseline [R1–R2]: BGE-M3 ดีที่สุดทั้งสองภาษา (Qasper Recall@5 {{v qasper.json :: rows :: method=BGE-M3 :: Recall@5 | .3f}}, NitiBench MRR@10 {{v nitibench.json :: rows :: method=BGE-M3 :: MRR@10 | .3f}}) เหนือ BM25 ({{v qasper.json :: rows :: method=BM25 :: Recall@5 | .3f}} / {{v nitibench.json :: rows :: method=BM25 (newmm) :: MRR@10 | .3f}})
และ hybrid RRF ({{v qasper.json :: rows :: method=Hybrid (BM25+BGE-M3, RRF) :: Recall@5 | .3f}} / {{v nitibench.json :: rows :: method=Hybrid (BM25+BGE-M3, RRF) :: MRR@10 | .3f}}); ลำดับบน NitiBench ตรงกับ paper ต้นฉบับ

## 3. Late chunking ช่วยและทำร้ายเมื่อไหร่ (RQ1–RQ2)

### 3.1 ทำร้ายเมื่อ chunk ครบในตัว [R3–R5]

{{table r3_harm}}

**กลไก** [R4]: chunk ชุดเดียวกัน ต่างแค่บริบท (NitiBench กฎหมายสั้น, J3)

{{table r4_mechanism}}

late ที่ไม่มีบริบทเพิ่มได้ {{v diag_late_niti.json :: short (<= 8,192 token) :: late-self :: MRR@10 | .3f}} เท่า naive ทุกหลัก (โค้ดถูก) — ยิ่งให้บริบทมาก embedding ของ chunk ในเอกสารเดียวกันยิ่งเหมือนกันจนแยกไม่ออก
การแก้หลัง encode (ผสม naive + late, หักค่าเฉลี่ยของเอกสาร, ใช้ layer กลาง, two-stage) ไม่ได้ผล [R6–R7] เพราะข้อมูลเฉพาะของ chunk หายไปตั้งแต่ตอน encode

### 3.2 ช่วยเมื่อ chunk ขาดข้อมูล

- **chunk เล็ก** [R8]: Qasper J2s late − naive = {{calc [size_sweep.json :: J2s :: 16 :: 300 :: late] - [size_sweep.json :: J2s :: 16 :: 300 :: naive] | +.3f}} (16 token), {{calc [size_sweep.json :: J2s :: 32 :: 300 :: late] - [size_sweep.json :: J2s :: 32 :: 300 :: naive] | +.3f}} (32), {{calc [size_sweep.json :: J2s :: 64 :: 300 :: late] - [size_sweep.json :: J2s :: 64 :: 300 :: naive] | +.3f}} (64), {{calc [size_sweep.json :: J2s :: 128 :: 300 :: late] - [size_sweep.json :: J2s :: 128 :: 300 :: naive] | +.3f}} (128)
  สอดคล้องกับ LongEmbed (QMSum: chunk 8 token {{v paper_reported.json :: longembed2024 :: qmsum_late_minus_naive :: 8 | +.1f}}, chunk 512 token {{v paper_reported.json :: longembed2024 :: qmsum_late_minus_naive :: 512 | +.1f}})
- **BEIR**: J2s NFCorpus fixed 256: {{v fusion2.json :: beir_NFCorpus_J2s_fixed :: naive | .1f}} → {{v fusion2.json :: beir_NFCorpus_J2s_fixed :: full_late | .1f}}; เอกสารสั้น (1–3 chunk) และคะแนนเอกสาร = max ของ chunk จึงให้รางวัลกับบริบทร่วม
- **ConTEB** [R18] (J3):

{{table r18_conteb}}

### 3.3 หลักการ

> **บริบทที่ดีที่สุดคือบริบทที่มีข้อมูลที่ chunk ขาด** — ขาดข้อมูลต้นเอกสาร → ต้องเห็นต้นเอกสาร, ขาดข้อมูลข้างๆ → ±32 พอ,
> ไม่ขาด → ไม่ต้องมี; บริบทส่วนเกินทุกแบบทำให้ embedding กลืนกัน

ผลอื่นที่สอดคล้อง: ความยาวของ chunk ไม่ใช่ตัวแปรที่ถูก (paragraph 87 token ถูกบริบททำร้าย ส่วน fixed 64 token ได้ประโยชน์ [R11]);
บริบทจำกัดภายใน paragraph / มาตรากู้คุณภาพที่เสียจากการแบ่งหน่วยย่อยได้ (+0.02 ถึง +0.08) แต่ไม่ชนะหน่วยเต็ม [R12–R14];
เมื่อไม่มีโครงสร้าง ดีที่สุดคือกลุ่ม 3 ประโยค + ±64 = {{v path_b.json :: J2s :: sent×3 :: ±64 :: pct_ceiling | .0f}}–{{v path_b.json :: Nom :: sent×3 :: ±64 :: pct_ceiling | .0f}}% ของเพดาน และตัวหาขอบหน่วยแบบไม่ใช้ LLM (TextTiling) ไม่ช่วย [R16–R17]

## 4. วิธีที่เสนอ (RQ3)

### 4.1 บริบทจากหัวเอกสาร: แยกส่วนประกอบ [R19, R27, R29]

จากหลักการ 3.3 บริบทที่ควรให้คือหัวเอกสาร (ที่มักมีชื่อเรื่อง / entity) และอาจมีช่วงรอบตัว เทียบสามแบบเพื่อแยกว่าอะไรช่วย:
P-text (วิธีเดิม: ต่อหัวเป็นข้อความ), P-pool (หัวเป็นบริบท เฉลี่ยเฉพาะ chunk), N2 (P-pool + ±32)

**กลุ่ม A** (×100; ConTEB / BEIR = nDCG@10, NitiBench = MRR@10)

{{table r27_prefix}}

("–" = ไม่ได้รัน late ทั้งเอกสารกับ mE5 ในการตั้งค่านี้)

**กลุ่ม B** (ConTEB held-out 10 ชุด × J2s / J3 = 20 การทดลอง) [R29]: ค่าเฉลี่ย naive {{v neighbour_test.json :: summary :: naive :: mean | .1f}}, ±32 อย่างเดียว {{v neighbour_test.json :: summary :: ±32 :: mean | .1f}}, P-text {{v neighbour_test.json :: summary :: P-text :: mean | .1f}}, **P-pool {{v neighbour_test.json :: summary :: P-pool :: mean | .1f}}**, N2 {{v neighbour_test.json :: summary :: N2 :: mean | .1f}}
— ผลของ ±32 เมื่อมีหัวแล้ว (N2 − P-pool): ไม่มีนัยสำคัญ {{calc count([c for c in [neighbour_test.json :: * :: N2_minus_Ppool_CI] if c[0] <= 0 <= c[1]]) | d}} / {{v neighbour_test.json :: * :: N2_minus_Ppool_CI | count d}}, ทำร้าย {{calc count([c for c in [neighbour_test.json :: * :: N2_minus_Ppool_CI] if c[1] < 0]) | d}} / {{v neighbour_test.json :: * :: N2_minus_Ppool_CI | count d}} (J2s scientists {{calc [neighbour_test.json :: scientists/J2s :: N2] - [neighbour_test.json :: scientists/J2s :: P-pool] | .1f}}, J3 dates {{calc [neighbour_test.json :: dates/J3 :: N2] - [neighbour_test.json :: dates/J3 :: P-pool] | .1f}}), ช่วยก้ำกึ่ง {{calc count([c for c in [neighbour_test.json :: * :: N2_minus_Ppool_CI] if c[0] > 0]) | d}} / {{v neighbour_test.json :: * :: N2_minus_Ppool_CI | count d}} (J3 physicists {{calc [neighbour_test.json :: physicists/J3 :: N2] - [neighbour_test.json :: physicists/J3 :: P-pool] | +.1f}})

สิ่งที่อ่านได้:
1. **หัวเอกสารคือข้อมูลที่ chunk ใน ConTEB ส่วนใหญ่ขาด**: P-text / P-pool / N2 ดีกว่า naive ราว 15–40 จุดบนชุดชีวประวัติ / บริษัท / เมือง ทั้งกลุ่ม A และ B
2. **การเฉลี่ยเฉพาะ token ของ chunk สำคัญเมื่อ chunk ครบในตัว**: P-pool > P-text บน NitiBench ({{v prefix_baseline.json :: NitiBench / J3 :: P-pool | .1f}} vs {{v prefix_baseline.json :: NitiBench / J3 :: P-text | .1f}}), narrative-qa ({{v prefix_baseline.json :: ConTEB narrative-qa / J2s :: P-pool | .1f}} vs {{v prefix_baseline.json :: ConTEB narrative-qa / J2s :: P-text | .1f}}), covid-qa ทุกโมเดล
   เพราะ P-text เอา token ของหัวเอกสารมาเฉลี่ยรวม chunk ในเอกสารเดียวกันจึงคล้ายกันขึ้น — กลไกเดียวกับ 3.1
   ส่วนบนชุดที่ข้อมูลอยู่ต้นเอกสาร P-text ดีเท่าหรือดีกว่า (J2s football {{v prefix_baseline.json :: ConTEB football / J2s :: P-text | .1f}} vs {{v prefix_baseline.json :: ConTEB football / J2s :: P-pool | .1f}}) เพราะ token ของหัว (ชื่อ entity) ถูกนับใน embedding ด้วย
3. **±32 จำเป็นเฉพาะเมื่อข้อมูลอยู่ chunk ข้างๆ** — ใน ConTEB 21 ชุดพบ 2 ชุด (insurance {{v prefix_baseline.json :: ConTEB insurance / J3 :: P-pool | .0f}} → {{v prefix_baseline.json :: ConTEB insurance / J3 :: N2 | .0f}}; squad J2s P-pool {{v groupD.json :: squad-conteb-eval/J2s :: P-pool | .1f}} → N2 {{v groupD.json :: squad-conteb-eval/J2s :: N2 | .1f}} [R34])
   และ CRAwLeR-DK ที่สร้างมาเพื่อกรณีนี้ (4.5) ส่วนชุดที่โครงสร้างคล้าย insurance (us_constitution: เอกสารเดียว ข้อความต่อเนื่อง)
   chunk กลับครบในตัว และบริบททุกแบบทำร้าย (J3 naive {{v neighbour_test.json :: us_constitution/J3 :: naive | .1f}}, N2 {{v neighbour_test.json :: us_constitution/J3 :: N2 | .1f}})
4. ทุกแบบที่มีบริบทยังแพ้ naive บนชุดที่ chunk ครบในตัว (NitiBench, covid-qa) — จึงต้องรวมกับ naive (4.2)

### 4.2 z-max: เลือกระหว่าง naive กับแบบมีบริบทอัตโนมัติ [R20–R22]

```
score(q, c) = max( z_q(cos(q, e_naive(c))),  z_q(cos(q, e_X(c))) )        X = N2 หรือ P-pool
z_q(x)      = (x − mean_q) / std_q      (mean / std ของคะแนนผู้สมัครของ query นั้น แยกตามแต่ละ index)
```

ทำไมต้อง z: max ของ cosine ตรงๆ ล้มเหลว (BEIR NFCorpus {{v fusion2.json :: beir_NFCorpus_J2s_fixed :: max | .1f}} ≈ naive, insurance + mE5 {{v fusion2.json :: insurance_ME5 :: max | .1f}}) เพราะรูปการกระจายของคะแนนสองแบบต่างกัน
แม้คะแนนอันดับ 1 จะใกล้กัน (0.834 vs 0.818) การปรับ mean / std ต่อ query แก้ได้

เสียไปกี่จุดเทียบกับตัวที่ดีกว่าระหว่าง naive กับ N2 (กลุ่ม A, 19 การทดลอง):

{{table r22_regret}}

### 4.3 ใช้กับคลังใหญ่ [R23]

z จาก top-N ของแต่ละ index ไม่ดี (N = 100: เสียเฉลี่ย {{v fusion_topn.json :: summary :: N=100 :: mean_regret | .1f}}) เพราะคะแนนใน top-N อยู่ชิดกันจน std ไม่เสถียร
ทางแก้: **ประมาณ mean / std ต่อ query จากตัวอย่างสุ่ม 1,000 เวกเตอร์ของแต่ละ index** แล้วจัดอันดับผู้สมัคร union top-100
ได้ผลเท่าใช้ทั้งคลัง (เสียเฉลี่ย {{v fusion_topn.json :: summary :: สุ่ม1000/q :: mean_regret | .2f}} vs {{v fusion_topn.json :: summary :: N=all :: mean_regret | .2f}}; 200 ตัวอย่างได้ {{v fusion_topn.json :: summary :: สุ่ม200/q :: mean_regret | .2f}}) ค่าใช้จ่ายเพิ่ม ~2,000 dot product ต่อ query ไม่ขึ้นกับขนาดคลัง
(ใช้ mean / std ค่าเดียวทั้ง index ไม่ได้: insurance เสีย {{v fusion_topn.json :: summary :: สุ่ม1000/global :: max_regret | .0f}} จุด) — ตัวเลข z-max ทุกตัวในรายงานนี้ใช้แบบสุ่ม 1,000

**ราคารวม** [R40]: เก็บ embedding 2 ชุดต่อ chunk + encode เพิ่ม 1 รอบ (sequence สั้น: H + chunk + 2m token) ไม่ใช้ LLM ไม่ train
วัดจริง: N2 encode ช้ากว่า naive {{calc min([a / b for a, b in zip([cost_bench.json :: * :: N2_s], [cost_bench.json :: * :: naive_s])]) | .1f}}–{{calc max([a / b for a, b in zip([cost_bench.json :: * :: N2_s], [cost_bench.json :: * :: naive_s])]) | .1f}} เท่า → สร้าง index ของ z(naive, N2) ใช้เวลา {{calc min([(a + b) / a for a, b in zip([cost_bench.json :: * :: naive_s], [cost_bench.json :: * :: N2_s])]) | .1f}}–{{calc max([(a + b) / a for a, b in zip([cost_bench.json :: * :: naive_s], [cost_bench.json :: * :: N2_s])]) | .1f}} เท่าของ naive; เวลาค้นเพิ่ม < 0.25 ms ต่อ query
(Contextual Retrieval ที่เรียก LLM ทุก chunk: {{v paper_reported.json :: conti2025_insent :: contextual_retrieval_ms_per_doc | ,d}} ms ต่อเอกสารตาม paper ConTEB)

### 4.4 ยืนยันกับชุดที่ไม่ได้ใช้เลือกค่า [R24, R25, R29, R30]

| กลุ่ม | n | naive | N2 | P-pool | z(n, N2) | z(n, P-pool) | เสีย z(n, N2) เฉลี่ย / มากสุด | เสีย z(n, P-pool) เฉลี่ย / มากสุด |
|---|---|---|---|---|---|---|---|---|
| A เลือกค่า | {{v zpool.json :: summary :: A (เลือกค่า) :: n | .0f}} | {{v zpool.json :: summary :: A (เลือกค่า) :: naive | .1f}} | {{v zpool.json :: summary :: A (เลือกค่า) :: N2 | .1f}} | {{v zpool.json :: summary :: A (เลือกค่า) :: P-pool | .1f}} | **{{v zpool.json :: summary :: A (เลือกค่า) :: z(n,N2) | .1f}}** | {{v zpool.json :: summary :: A (เลือกค่า) :: z(n,P-pool) | .1f}} | {{v zpool.json :: summary :: A (เลือกค่า) :: regret_z(n,N2) :: 0 | .2f}} / {{v zpool.json :: summary :: A (เลือกค่า) :: regret_z(n,N2) :: 1 | .2f}} | {{v zpool.json :: summary :: A (เลือกค่า) :: regret_z(n,P-pool) :: 0 | .2f}} / {{v zpool.json :: summary :: A (เลือกค่า) :: regret_z(n,P-pool) :: 1 | .2f}} |
| B held-out ConTEB | {{v zpool.json :: summary :: B (held-out ConTEB) :: n | .0f}} | {{v zpool.json :: summary :: B (held-out ConTEB) :: naive | .1f}} | {{v zpool.json :: summary :: B (held-out ConTEB) :: N2 | .1f}} | {{v zpool.json :: summary :: B (held-out ConTEB) :: P-pool | .1f}} | {{v zpool.json :: summary :: B (held-out ConTEB) :: z(n,N2) | .1f}} | **{{v zpool.json :: summary :: B (held-out ConTEB) :: z(n,P-pool) | .1f}}** | {{v zpool.json :: summary :: B (held-out ConTEB) :: regret_z(n,N2) :: 0 | .2f}} / {{v zpool.json :: summary :: B (held-out ConTEB) :: regret_z(n,N2) :: 1 | .2f}} | {{v zpool.json :: summary :: B (held-out ConTEB) :: regret_z(n,P-pool) :: 0 | .2f}} / {{v zpool.json :: summary :: B (held-out ConTEB) :: regret_z(n,P-pool) :: 1 | .2f}} |
| C held-out ที่ naive ดีกว่า | {{v zpool.json :: summary :: C (held-out naive ดีกว่า) :: n | .0f}} | {{v zpool.json :: summary :: C (held-out naive ดีกว่า) :: naive | .1f}} | {{v zpool.json :: summary :: C (held-out naive ดีกว่า) :: N2 | .1f}} | {{v zpool.json :: summary :: C (held-out naive ดีกว่า) :: P-pool | .1f}} | {{v zpool.json :: summary :: C (held-out naive ดีกว่า) :: z(n,N2) | .1f}} | **{{v zpool.json :: summary :: C (held-out naive ดีกว่า) :: z(n,P-pool) | .1f}}** | {{v zpool.json :: summary :: C (held-out naive ดีกว่า) :: regret_z(n,N2) :: 0 | .2f}} / {{v zpool.json :: summary :: C (held-out naive ดีกว่า) :: regret_z(n,N2) :: 1 | .2f}} | {{v zpool.json :: summary :: C (held-out naive ดีกว่า) :: regret_z(n,P-pool) :: 0 | .2f}} / {{v zpool.json :: summary :: C (held-out naive ดีกว่า) :: regret_z(n,P-pool) :: 1 | .2f}} |
| **B + C** | {{v zpool.json :: summary :: held-out รวม B+C :: n | .0f}} | {{v zpool.json :: summary :: held-out รวม B+C :: naive | .1f}} | {{v zpool.json :: summary :: held-out รวม B+C :: N2 | .1f}} | {{v zpool.json :: summary :: held-out รวม B+C :: P-pool | .1f}} | {{v zpool.json :: summary :: held-out รวม B+C :: z(n,N2) | .1f}} | **{{v zpool.json :: summary :: held-out รวม B+C :: z(n,P-pool) | .1f}}** | {{v zpool.json :: summary :: held-out รวม B+C :: regret_z(n,N2) :: 0 | .2f}} / {{v zpool.json :: summary :: held-out รวม B+C :: regret_z(n,N2) :: 1 | .2f}} | {{v zpool.json :: summary :: held-out รวม B+C :: regret_z(n,P-pool) :: 0 | .2f}} / {{v zpool.json :: summary :: held-out รวม B+C :: regret_z(n,P-pool) :: 1 | .2f}} |

("เสีย" = max(naive, X) − z(naive, X); C = WangchanX 2,000 คำถามใหม่ (mE5, J3), Qasper ภายใน paper (J2s, J3), ConTEB mldr (J2s))

1. **z-max ดีกว่า naive เมื่อบริบทช่วย และใกล้ naive เมื่อบริบททำร้าย**: z(n, N2) − naive บน B + C อยู่ระหว่าง {{calc min([v["z(n,N2)"] - v["naive"] for v in [zpool.json :: B :: *] + [zpool.json :: C :: *]]) | .1f}} ถึง {{calc max([v["z(n,N2)"] - v["naive"] for v in [zpool.json :: B :: *] + [zpool.json :: C :: *]]) | +.1f}}
   แย่กว่า naive เกิน 1.5 จุดครั้งเดียว — us_constitution J3 ({{calc [zpool.json :: B :: us_constitution / J3 :: z(n,N2)] - [zpool.json :: B :: us_constitution / J3 :: naive] | .1f}}) ซึ่งบริบททำร้ายมาก (N2 {{calc [zpool.json :: B :: us_constitution / J3 :: N2] - [zpool.json :: B :: us_constitution / J3 :: naive] | .1f}} จุด) จน z-max กู้ไม่หมด
   ด้าน C (กฎหมายไทย 2,000 คำถามใหม่, Qasper, mldr) เสียไม่เกิน 1.5 จุด
2. **คุณสมบัติ "ใกล้ตัวที่ดีกว่าเสมอ" ไม่ผ่านบน held-out**: เสียเฉลี่ย {{v zpool.json :: summary :: A (เลือกค่า) :: regret_z(n,N2) :: 0 | .1f}} (A) → {{v zpool.json :: summary :: B (held-out ConTEB) :: regret_z(n,N2) :: 0 | .1f}} (B), มากสุด {{v zpool.json :: summary :: A (เลือกค่า) :: regret_z(n,N2) :: 1 | .1f}} → {{v zpool.json :: summary :: B (held-out ConTEB) :: regret_z(n,N2) :: 1 | .1f}} (J3 scientists / physicists)
   — ตรวจภายหลังแล้วว่าไม่ได้มาจากการประมาณ mean / std (ปรับ K / pool หรือใช้ทั้งคลังได้ผลเท่ากัน [R39])
   แต่มาจาก "chunk แรกดูดคะแนน" ของ naive บนชุดชีวประวัติ (หัวข้อ 4.6)
3. **z(n, P-pool) กับ z(n, N2) เท่ากันบน held-out** ({{v zpool.json :: summary :: held-out รวม B+C :: z(n,P-pool) | .1f}} vs {{v zpool.json :: summary :: held-out รวม B+C :: z(n,N2) | .1f}}; z(n, P-pool) สูงกว่าใน {{calc count([v for v in [zpool.json :: B :: *] + [zpool.json :: C :: *] if v["z(n,P-pool)"] > v["z(n,N2)"]]) | d}} / {{v zpool.json :: summary :: held-out รวม B+C :: n | d}} แต่ส่วนใหญ่ CI คร่อม 0)
   ส่วนต่างบนกลุ่ม A มาจาก insurance ทั้งหมด (P-pool 11–13 vs N2 76–89)
4. **ข้อเลือกที่แนะนำ: z(naive, N2)** — ±32 ทำหน้าที่เป็นประกัน: จ่ายราว {{calc [zpool.json :: summary :: held-out รวม B+C :: z(n,P-pool)] - [zpool.json :: summary :: held-out รวม B+C :: z(n,N2)] | .1f}} จุดเฉลี่ยบน held-out (แต่ {{calc min([v["z(n,P-pool)"] - v["z(n,N2)"] for v in [zpool.json :: A :: *~football] + [zpool.json :: A :: *~geography]]) | .1f}}–{{calc max([v["z(n,P-pool)"] - v["z(n,N2)"] for v in [zpool.json :: A :: *~football] + [zpool.json :: A :: *~geography]]) | .1f}} จุดบน football / geography ในกลุ่ม A)
   แลกกับการไม่พังเมื่อเจอข้อมูลแบบ insurance (กู้คืน 63–73 จุด) ถ้ารู้ว่าข้อมูลไม่มีกรณีนี้ z(naive, P-pool) ดีกว่าเล็กน้อย

### 4.5 ยืนยันเพิ่ม: ชุดที่ไม่เคยดู, ข้อมูลที่ต้องใช้ chunk ข้างๆ, โมเดลที่แรงกว่า [R34–R36]

**กลุ่ม D — ชุดที่ไม่เคยดูเลย, ค่าล็อกก่อนรัน** (ConTEB us_constitution test_8k / hard_test_8k, narrative_qa_non_0, football-max, squad; J2s / J3; 9 การทดลอง)

{{table r34_groupD}}

กลุ่ม D ส่วนใหญ่ chunk ครบในตัว (N2 แพ้ naive 7 / 9) จึงทดสอบด้าน "ปกป้อง" ของ z-max — ผ่าน; squad (J2s) z-max เก็บประโยชน์ของ N2 ได้เต็ม ({{calc [groupD.json :: squad-conteb-eval/J2s :: z(n,N2)] - [groupD.json :: squad-conteb-eval/J2s :: naive] | +.1f}})

**CRAwLeR-DK** (arXiv 2606.21676; กฎหมายเดนมาร์ก 7 ฉบับ ฉบับละ ≥ 32k token, 7,743 chunk, {{v std_pipeline2.json :: X|CRAwLeR-DK :: n_q | d}} คำถามที่ต้องใช้ chunk ที่ถูกอ้างถึง / chunk ข้างๆ):

{{table r35_crawler}}

บริบทข้างๆ เพิ่มผลเป็นสองเท่า; หัวเอกสารของกฎหมายยาวไม่ใช่ข้อมูลที่ chunk ขาด (กับ mE5 ทำร้าย) — ตรงกับหลัก 3.3
(paper ของ CRAwLeR รายงาน BGE-M3 + Contextual Retrieval ที่ใช้ LLM: R@10 {{v paper_reported.json :: crawler2026 :: bge_m3_contextual_R@10 | .3f}})

**โมเดลที่แรงกว่า** (nomic-embed-text-v1.5, multilingual-e5-large; 9–10 ชุดจาก A / B / D):
z(naive, N2) ดีกว่า naive เฉลี่ย {{calc mean([v["z(n,N2)"] - v["naive"] for v in [strong_models.json :: *~Nom15]]) | +.1f}} / {{calc mean([v["z(n,N2)"] - v["naive"] for v in [strong_models.json :: *~ME5L]]) | +.1f}} จุด, แย่กว่า naive ไม่เกิน {{calc -min([v["z(n,N2)"] - v["naive"] for v in [strong_models.json :: *~/]]) | .1f}} — ข้อมูลที่ chunk ขาด encoder ไม่มีทางรู้ได้ไม่ว่าจะแรงแค่ไหน
(naive บน football ได้ ~25 ทุกโมเดล); mE5-large naive บน NitiBench ได้ MRR@10 {{v strong_models.json :: niti/ME5L :: naive | .1f}} สูงกว่า BGE-M3 ({{v nitibench.json :: rows :: method=BGE-M3 :: MRR@10 | %.1f}})

### 4.6 จุดอ่อนของ z-max และสิ่งที่ลองแล้วไม่ได้ผล [R31–R33, R38, R39, R42, R43]

**สาเหตุ**: บนชุดชีวประวัติ (J3) ทุกข้อที่ N2 ถูกแต่ z-max ผิด อันดับ 1 มาจาก naive และอยู่เอกสารเดียวกับเฉลย — {{calc min([diag_zmax.json :: first_chunk :: scientists/J3 :: wrong_top1_first], [diag_zmax.json :: first_chunk :: physicists/J3 :: wrong_top1_first], [diag_zmax.json :: first_chunk :: authors/J3 :: wrong_top1_first]) | %.0f}}–{{calc max([diag_zmax.json :: first_chunk :: scientists/J3 :: wrong_top1_first], [diag_zmax.json :: first_chunk :: physicists/J3 :: wrong_top1_first], [diag_zmax.json :: first_chunk :: authors/J3 :: wrong_top1_first]) | %.0f}}% คือ **chunk แรก**
คำถามเอ่ยชื่อ entity ซึ่งมีแค่ใน chunk แรก naive จึงให้ chunk นั้นคะแนนโดดเด่น (z อันดับ 1 {{calc min([diag_zmax.json :: diag :: scientists/J3 :: z_top1_naive], [diag_zmax.json :: diag :: physicists/J3 :: z_top1_naive], [diag_zmax.json :: diag :: authors/J3 :: z_top1_naive]) | .1f}}–{{calc max([diag_zmax.json :: diag :: scientists/J3 :: z_top1_naive], [diag_zmax.json :: diag :: physicists/J3 :: z_top1_naive], [diag_zmax.json :: diag :: authors/J3 :: z_top1_naive]) | .1f}}) สูงกว่า z ของ chunk ที่ถูกใน N2 ({{calc min([diag_zmax.json :: diag :: scientists/J3 :: z_gold_N2], [diag_zmax.json :: diag :: physicists/J3 :: z_gold_N2], [diag_zmax.json :: diag :: authors/J3 :: z_gold_N2]) | .1f}}–{{calc max([diag_zmax.json :: diag :: scientists/J3 :: z_gold_N2], [diag_zmax.json :: diag :: physicists/J3 :: z_gold_N2], [diag_zmax.json :: diag :: authors/J3 :: z_gold_N2]) | .1f}})
ส่วนใน N2 ทุก chunk เห็นชื่อเหมือนกัน (cos ภายในเอกสาร {{calc min([diag_zmax.json :: diag :: scientists/J3 :: cos_intra_N2], [diag_zmax.json :: diag :: physicists/J3 :: cos_intra_N2], [diag_zmax.json :: diag :: authors/J3 :: cos_intra_N2]) | .2f}}–{{calc max([diag_zmax.json :: diag :: scientists/J3 :: cos_intra_N2], [diag_zmax.json :: diag :: physicists/J3 :: cos_intra_N2], [diag_zmax.json :: diag :: authors/J3 :: cos_intra_N2]) | .2f}}) — z-max เลือก "ตรงชื่อ" แทน "ตรงเนื้อหา"

| สิ่งที่ลอง | ผล |
|---|---|
| เลือกระดับ query (ใช้ list ของ index ที่มั่นใจกว่า) | แย่กว่า z-max ทั้งกลุ่มเลือกค่าและ held-out ({{calc min([fusion_route.json :: BC :: route-top1 :: mean], [fusion_route.json :: BC :: route-gap :: mean], [fusion_route.json :: BC :: z-mean-top :: mean]) | .1f}}–{{calc max([fusion_route.json :: BC :: route-top1 :: mean], [fusion_route.json :: BC :: route-gap :: mean], [fusion_route.json :: BC :: z-mean-top :: mean]) | .1f}} vs {{v fusion_route.json :: BC :: z-max :: mean | .1f}}) |
| z-max + δ (เอียงไปทาง N2) | แลกค่าเฉลี่ยกับกรณีแย่สุด (held-out เสียเฉลี่ย {{v fusion_route.json :: BC :: z-max :: regret_mean | .2f}} → {{v fusion_route.json :: BC :: z-max+0.25 :: regret_mean | .2f}} แต่แย่กว่า naive {{v fusion_route.json :: BC :: z-max :: worst_vs_naive | .1f}} → {{v fusion_route.json :: BC :: z-max+0.25 :: worst_vs_naive | .1f}}) |
| กฎ chunk แรก (head-min: chunk แรกใช้ min ของ z) | held-out {{v head_rule.json :: BC :: z-max :: mean | .1f}} → {{v head_rule.json :: BC :: head-min :: mean | .1f}} **แต่**เสีย 5–10 จุดบนคำถามที่เฉลยเป็น chunk แรก และพังบน squad ({{v groupD.json :: squad-conteb-eval/J2s :: first_frac | %.0f}}% เฉลย chunk แรก: {{v groupD.json :: squad-conteb-eval/J2s :: z(n,N2) | .1f}} → {{v groupD.json :: squad-conteb-eval/J2s :: head-min | .1f}}) — ได้ประโยชน์จากการที่ ConTEB ชีวประวัติไม่เคยมีเฉลยเป็น chunk แรก |
| z-max สามทาง / สี่ทาง (เพิ่ม P-text, P-pool) | กรณีแย่สุดแย่ลง (กลุ่มเลือกค่า {{v threeway.json :: A :: z(n,N2) :: regret2 :: 1 | .1f}} → {{v threeway.json :: A :: z(n,Pt,Pp,N2) :: regret2 :: 1 | .1f}}) held-out ไม่ดีขึ้น — ยิ่งหลาย index ยิ่งมีโอกาสที่ "คะแนนโดดเด่นแต่ผิด" ชนะ |
| ตัดชื่อเฉพาะจาก query ตอนค้น naive (แนว anonymization ของ Manchanda & Shivaswamy 2025) [R42] | แก้ชุดชีวประวัติ (J3 scientists {{v name_mask.json :: B|scientists|J3 :: z(n,N2) | .1f}} → {{v name_mask.json :: B|scientists|J3 :: z(nm,N2) | .1f}}) แต่ทำร้ายชุดที่คำขึ้นต้นตัวใหญ่เป็นเนื้อหา (mldr {{v name_mask.json :: C|mldr|J2s :: z(n,N2) | .1f}} → {{v name_mask.json :: C|mldr|J2s :: z(nm,N2) | .1f}}; แย่กว่า naive {{calc min([v["z(nm,N2)"] - v["naive"] for v in [name_mask.json :: *]]) | .1f}}); กลุ่มเลือกค่าไม่เลือก |
| บริบทข้างๆ อย่างเดียว / ซ้ายมากกว่าขวา แทน N2 [R38] | แย่กว่า N2 ทุกกลุ่ม (held-out {{calc min(mean([local_ctx.json :: *^B|,C|,D| :: z(n,±32)]), mean([local_ctx.json :: *^B|,C|,D| :: z(n,L128R32)]), mean([local_ctx.json :: *^B|,C|,D| :: z(n,L64R0)])) | .1f}}–{{calc max(mean([local_ctx.json :: *^B|,C|,D| :: z(n,±32)]), mean([local_ctx.json :: *^B|,C|,D| :: z(n,L128R32)]), mean([local_ctx.json :: *^B|,C|,D| :: z(n,L64R0)])) | .1f}} vs {{v local_ctx.json :: *^B|,C|,D| :: z(n,N2) | mean .1f}}) ยกเว้นเอกสารยาวมากแบบ CRAwLeR |
| ปรับ K / pool ของ z-max [R39] | ไม่ไว (held-out {{calc min([v["mean"] for v in [zmax_sens.json :: *~pool]]) | .1f}}–{{calc max([v["mean"] for v in [zmax_sens.json :: *~pool]]) | .1f}}) |
| แยกการเลือกเอกสารกับ chunk (re-N2) และเลือกวิธีระดับคลัง [R44, R45] | ดีที่สุดที่พบ แต่ยังเป็นตัวเลือกเสริม — หัวข้อ 4.7 |
| ให้ attention ของโมเดลเลือกบริบทเองต่อ chunk แทนหัว + ±32 (ไม่ train, อ่าน attention จาก forward ปกติ) [R43] | ไม่ผ่านกลุ่มเลือกค่า (z(n, attn) {{v attn_ctx.json :: *^A| :: z(n,attn) | mean .1f}}, z(n, หัว + รอบตัวตาม attention) {{v attn_ctx.json :: *^A| :: z(n,head+attn) | mean .1f}} vs z(n, N2) {{v attn_ctx.json :: *^A| :: z(n,N2) | mean .1f}}): attention เลือกบริบทข้างๆ ได้ดี (insurance J3 {{v attn_ctx.json :: A|insurance|J3 :: attn | .1f}} vs N2 {{v attn_ctx.json :: A|insurance|J3 :: N2 | .1f}}) แต่ไม่เลือกหัวเอกสารที่มีชื่อ entity (J2s football {{v attn_ctx.json :: A|football|J2s :: attn | .1f}} vs {{v attn_ctx.json :: A|football|J2s :: N2 | .1f}}) |

การรวมคะแนนอย่างเดียวแยก "ตรงชื่อ" กับ "ตรงเนื้อหา" ไม่ได้ เพราะใน N2 chunk อื่นของเอกสารเห็นหัวเอกสารเหมือนกันจึงแข่งกับ chunk แรก
— ในกลุ่ม A และ C เมื่อเฉลยเป็น chunk แรก N2 จัดอันดับมันแย่กว่า naive (A {{v head_rule_check.json :: A/first :: N2 | .1f}} vs {{v head_rule_check.json :: A/first :: naive | .1f}}, C {{v head_rule_check.json :: C/first :: N2 | .1f}} vs {{v head_rule_check.json :: C/first :: naive | .1f}})
แต่ไม่ใช่ทุกกลุ่ม (B {{v head_rule_check.json :: B/first :: N2 | .1f}} vs {{v head_rule_check.json :: B/first :: naive | .1f}}, D {{v groupD.json :: summary :: split_first :: N2 | .1f}} vs {{v groupD.json :: summary :: split_first :: naive | .1f}} [R32, R34]) จึงยังไม่มีกฎง่ายๆ ที่บอกได้ว่าเมื่อไหร่ควรเชื่อ naive สำหรับ chunk แรก

### 4.7 ทำให้ทนต่อชุดที่หลากหลาย: เลือกวิธีระดับคลังด้วยสถิติที่ไม่ใช้เฉลย [R44, R45]

ข้อกำหนด: วิธีต้องใช้ได้กับชุดที่หลากหลาย จึงประเมินบนทุกชุดที่มี embedding ({{calc count([v for v in [corpus_select.json :: *] if "score" in v]) | d}} การทดลอง, 21 ชุดข้อมูลไทย / อังกฤษ / เดนมาร์ก, 5 โมเดล)
ด้วยตัววัด 4 ตัวพร้อมกัน: ค่าเฉลี่ย, เสียเทียบ max(naive, N2) เฉลี่ย / มากสุด, แย่กว่า naive สุด

- **re-N2**: ใช้ top-100 ของ z-max กำหนดว่าตำแหน่งไหนเป็นของเอกสารไหน แต่เรียง chunk *ภายในเอกสารเดียวกัน* ด้วยคะแนน N2
  (ชื่อ entity ช่วยหาเอกสาร แต่ไม่ควรตัดสิน chunk) — แก้ชุดชีวประวัติได้หมด (J3 physicists {{v corpus_select.json :: B|physicists|J3 :: score :: z | .1f}} → {{v corpus_select.json :: B|physicists|J3 :: score :: re-N2 | .1f}}, scientists {{v corpus_select.json :: B|scientists|J3 :: score :: z | .1f}} → {{v corpus_select.json :: B|scientists|J3 :: score :: re-N2 | .1f}})
  แต่ทำร้ายชุดที่ chunk ครบในตัวและเอกสารมีหลาย chunk (NitiBench mE5 {{v corpus_select.json :: A|niti|ME5 :: score :: z | .1f}} → {{v corpus_select.json :: A|niti|ME5 :: score :: re-N2 | .1f}}) เพราะการเรียงภายในเอกสารด้วย N2 กลับไปเจอปัญหาของบริบท (3.1)
- **first_gap** (ไม่ใช้เฉลย) = สัดส่วน query ที่ naive จัด chunk แรกของเอกสารเป็นอันดับ 1 ลบด้วยของ N2 — วัด "chunk แรกดูดคะแนน" ตรงๆ
- **กฎ**: ใช้ z(naive, N2); ถ้า first_gap ≥ 0.30 ใช้ re-N2

{{table r44_rule}}

1. กฎเปลี่ยนเป็น re-N2 เฉพาะชุดเกี่ยวกับ entity (ชีวประวัติ, football, geography) และ**ได้หรือเท่าทุกครั้ง** ({{calc count([v for v in [corpus_select.json :: *] if "score" in v and v["stats"]["first_gap"] >= 0.30]) | d}} / {{calc count([v for v in [corpus_select.json :: *] if "score" in v]) | d}} และ {{calc count([v for v in [validate_rule.json :: *] if "score" in v and v["stats"]["first_gap"] >= 0.30]) | d}} / {{calc count([v for v in [validate_rule.json :: *] if "score" in v]) | d}} ครั้ง: {{calc min([v["score"]["re-N2"] - v["score"]["z"] for v in [corpus_select.json :: *] + [validate_rule.json :: *] if "score" in v and v["stats"]["first_gap"] >= 0.30]) | +.1f}} ถึง {{calc max([v["score"]["re-N2"] - v["score"]["z"] for v in [corpus_select.json :: *] + [validate_rule.json :: *] if "score" in v and v["stats"]["first_gap"] >= 0.30]) | +.1f}})
   ชุดที่ไม่มีปัญหานี้ first_gap ต่ำ กฎจึงคงเป็น z-max — ไม่เสียอะไรเพิ่ม
2. ผ่านเกณฑ์ที่ตั้งก่อนรันครบ 4 ข้อบนโมเดลใหม่ (ค่าเฉลี่ย ≥ z, เสียเฉลี่ย ≤ z, แย่กว่า naive สุดไม่ต่ำกว่า z เกิน 1.0, ทุกครั้งที่เปลี่ยนเสียเทียบ z ≤ 2.0)
3. **แต่ first_gap ไม่แยกสองกรณีที่ขอบ**:

   {{table r45_edge}}

   mldr มี first_gap สูงเพราะเฉลยเป็น chunk แรกจริง (44%) ไม่ใช่เพราะชื่อดูดคะแนน; เมื่อเลือก τ แบบยุติธรรม (จากกลุ่ม A หรือ leave-one-dataset-out)
   ได้ τ ต่ำและเสียบน mldr 8–10 จุดเทียบ naive — การผ่านรอบยืนยันจึงขึ้นกับการที่ mldr ของ nomic อยู่ต่ำกว่าเกณฑ์ {{calc 0.30 - [validate_rule.json :: C|mldr-conteb-eval|Nom :: stats :: first_gap] | .3f}}
4. **สถานะ**: ตัวเลือกเสริมที่ช่วยได้จริงเมื่อ first_gap สูงชัด (≥ 0.36 ได้ทุกครั้งทั้งสองรอบ) แต่ยังไม่ใช่วิธีหลัก;
   ยืนยันได้แค่ข้ามโมเดล (โมเดลใหม่เป็นภาษาอังกฤษทั้งหมด ชุดข้อมูลเคยเห็นแล้ว) ยังไม่ได้ยืนยันกับชุดข้อมูลใหม่

## 5. ส่งถึงคำตอบของ LLM จริงไหม (RQ4) [R26, R37]

ตัววัด retrieval บอกว่า chunk เฉลยขึ้นอันดับดีขึ้น แต่ไม่ได้บอกว่าคำตอบดีขึ้น จึงต่อ pipeline จนจบ:
jina-v3 ดึง top-5 → qwen3.8-27b (local, temperature 0, ปิด reasoning) ตอบสั้นจาก context เท่านั้น หรือตอบว่าไม่ทราบ; สุ่มชุดละ {{v e2e_scores.json :: football :: n | d}} คำถาม
LLM ใช้เป็นผู้ตอบในการประเมินเท่านั้น ไม่ได้ใช้ปรับข้อมูลหรือ retrieval; ตรวจคำตอบด้วยมือเฉพาะคำถามที่คำตอบต่างกันระหว่างวิธี (z-max = z(naive, N2))

{{table r26_e2e}}

- **ผลที่ตัววัด retrieval มองไม่เห็น**: บน football naive ตอบผิดอย่างมั่นใจ {{v e2e_manual_review.json :: football :: naive :: wrong_confident | d}} ข้อ เพราะ chunk ที่ดึงมาไม่มีชื่อนักเตะ
  LLM จึงเอาสถิติของนักเตะคนอื่นมาตอบ; z-max เหลือ {{v e2e_manual_review.json :: football :: N2 :: wrong | d}} ข้อ และตอบ "ไม่ทราบ" ลดจาก {{v e2e_scores.json :: football :: naive :: unknown | %.0f}}% เป็น {{v e2e_scores.json :: football :: z-max :: unknown | %.0f}}% — chunk ที่ผิดแต่ดูเกี่ยวข้องอันตรายกว่าไม่เจออะไรเลย
- บนชุดครบในตัว z-max เสีย {{calc [e2e_manual_review.json :: covid-qa :: naive :: correct] - [e2e_manual_review.json :: covid-qa :: z-max :: correct] | d}} ข้อต่อชุด ขณะที่ N2 อย่างเดียวเสีย {{calc [e2e_manual_review.json :: covid-qa :: naive :: correct] - [e2e_manual_review.json :: covid-qa :: N2 :: correct] | d}}–{{calc [e2e_manual_review.json :: niti :: naive :: correct] - [e2e_manual_review.json :: niti :: N2 :: correct] | d}} ข้อ — z-max กู้ได้ราวครึ่ง

**ยืนยันด้วยคำถามใหม่ {{v e2e_big_scores.json :: football :: n | d}} ข้อต่อชุด** [R37] (สุ่มใหม่ seed 1 โดยตัด {{v e2e_scores.json :: football :: n | d}} ข้อเดิมออก; วัดอัตโนมัติเท่านั้น; CI = paired bootstrap เทียบ naive;
football ใช้ support F1 = F1 ของคำตอบกับ chunk เฉลย และนับ "ไม่ทราบ" เป็น 0; covid-qa ใช้เฉพาะคำถามที่มีคำตอบอ้างอิง)

{{table r37_e2e}}

- ชุดที่ chunk ขาดบริบท ประโยชน์ส่งถึงคำตอบอย่างมีนัยสำคัญ และตอบไม่ทราบลดครึ่งหนึ่ง
- ชุดที่ chunk ครบในตัว z-max ไม่ต่างจาก naive อย่างมีนัยสำคัญ (ส่วนต่าง "2 ข้อต่อชุด" ข้างบนอยู่ในช่วงความแกว่ง) ขณะที่ N2 อย่างเดียวแย่ลงชัดบน covid-qa ({{v e2e_big_scores.json :: covid-qa :: N2 − naive :: 0 | .3f}}, CI {{v e2e_big_scores.json :: covid-qa :: N2 − naive :: 1 | .3f}} ถึง {{v e2e_big_scores.json :: covid-qa :: N2 − naive :: 2 | .3f}})

### 5.1 ใส่ใน pipeline RAG มาตรฐาน: hybrid + reranker [R48–R56]

ทดสอบว่าวิธีนี้ยังมีประโยชน์ไหมเมื่ออยู่ใน pipeline ที่ใช้กันจริง (ตั้งก่อนรัน):
BM25 + dense jina-v3 → RRF (k = 60) → top-50 → cross-encoder `BAAI/bge-reranker-v2-m3` → top-5 → qwen3.8-27b; 22 ชุด, ≤ 500 คำถามต่อชุด
ใส่หลักของงานนี้ได้ 2 จุด: (ก) dense เป็น z(naive, N2) ("+ours") (ข) ที่ reranker — ให้เห็นหัวเอกสาร + chunk ("ctxR")
หรือ z-max ของคะแนน reranker แบบ chunk อย่างเดียวกับแบบหัว + chunk ("zR"; z-score ต่อ query บนผู้สมัคร 50 ตัว, **ออกแบบหลังเห็นผลรอบแรก** แต่ไม่มีค่าที่ปรับ)

{{table r48_summary}}

- **pipeline มาตรฐานกับวิธีของเราแก้ปัญหาคนละแบบ**: STD ดีกว่ามากบนชุดที่ chunk ครบในตัว (covid-qa {{v std_pipeline.json :: A|covid-qa :: STD :: nDCG@10 | .1f}} vs {{v std_pipeline.json :: A|covid-qa :: D-z :: nDCG@10 | .1f}}) แต่แพ้ชัดบนชุดที่ chunk ขาดข้อมูล
  (football {{v std_pipeline.json :: A|football :: STD :: nDCG@10 | .1f}} vs {{v std_pipeline.json :: A|football :: D-z :: nDCG@10 | .1f}}, insurance {{v std_pipeline.json :: A|insurance :: STD :: nDCG@10 | .1f}} vs {{v std_pipeline.json :: A|insurance :: D-z :: nDCG@10 | .1f}}) เพราะทั้ง BM25 และ reranker เห็นแค่ข้อความ chunk
- ใส่แค่ที่ dense ได้น้อย (RRF เจือจาง และ reranker เรียงทับ); **ใส่ที่ reranker ได้มากกว่า** และ ctxR แลกแบบเดียวกับ P-text (ชุด entity +9 ถึง +37 แต่ mldr / squad −15 ถึง −19)
  — **z-max ที่ reranker (zR) แก้การแลกนั้นได้แบบเดียวกับที่ z-max ทำที่ระดับ embedding** ยืนยันว่าหลัก "รวมแบบมีบริบทกับไม่มีบริบทด้วย z-score ต่อ query" ใช้ได้นอก embedding ด้วย
- insurance พังทุกแบบที่ rerank (≤ 15) เพราะข้อมูลอยู่ chunk ข้างๆ ที่หัวเอกสารให้ไม่ได้

**ครบวงจร** ({{v std_pipeline_scores.json :: football :: n | d}} คำถามเดิมของ [R37], CI เทียบ STD):

{{table r48_e2e}}

- ประโยชน์บน football ส่งถึงคำตอบ แต่ยังไม่ถึงระดับ dense z-max อย่างเดียว
- **covid-qa แย่ลงเล็กน้อยอย่างมีนัยสำคัญ** ทั้งที่ gold ใน top-5 เท่าเดิม ({{v std_pipeline_scores.json :: covid-qa :: STD :: gold_in_top5 | .2f}}) — chunk อื่นใน top-5 เปลี่ยนและทำให้ LLM ตอบต่าง (ตอบไม่ทราบ {{v std_pipeline_scores.json :: covid-qa :: STD :: unknown | %.0f}}% → {{v std_pipeline_scores.json :: covid-qa :: STD+ours+zR :: unknown | %.0f}}%) ซึ่ง nDCG มองไม่เห็น
  วิเคราะห์ต่อคำถามแล้ว [R50]: ตำแหน่ง gold ไม่เปลี่ยน (อันดับ 1 ใน {{v covid_drop.json :: * :: answers :: * :: gold_rank1 | min %.0f}}–{{v covid_drop.json :: * :: answers :: * :: gold_rank1 | max %.0f}}% ทุกแบบ) และสำหรับแบบที่ใส่ที่ reranker จำนวนข้อที่ดีขึ้นใกล้เคียงข้อที่แย่ลง ({{v covid_drop.json :: STD+ours+zR :: sign_test :: up | d}} / {{v covid_drop.json :: STD+ours+zR :: sign_test :: down | d}}) — ส่วนต่างเกือบทั้งหมดมาจาก ~5 ข้อที่ chunk จาก paper อื่นซึ่งมีข้อเท็จจริงแข่งกันเข้ามา (เช่น "How many were male?" ได้จำนวนจากหลาย paper) ทำให้ LLM ตอบรวมหลายค่า / ยาวขึ้น / ไม่ทราบ ซึ่ง token F1 ลงโทษหนัก → **ไม่หนักแน่นพอจะเรียกว่าทำร้าย**; ยกเว้นการเปลี่ยนแค่ dense (STD + ours) ที่เสียสม่ำเสมอเล็กน้อย ({{v covid_drop.json :: STD+ours :: sign_test :: up | d}} / {{v covid_drop.json :: STD+ours :: sign_test :: down | d}} ข้อ, recall {{v covid_drop.json :: STD+ours :: recall_diff :: 0 | .3f}})
  ข้อสรุปที่พูดได้: ใน pipeline มาตรฐาน วิธีนี้ (STD + ours + zR) ช่วย retrieval ทั่วไปและช่วยคำตอบเมื่อ chunk ขาดบริบท แต่ไม่ฟรีบนคำตอบของชุดที่ chunk ครบในตัว

**ให้ reranker เห็น ±32 ด้วย** [R49] (เพราะ insurance พังทุกแบบข้างบน; แบบหลักล็อกก่อนรัน = z-max ของคะแนน reranker แบบ chunk กับแบบ "หัว + ±32 + chunk" คู่ของ z(naive, N2)):

{{table r49_pm32}}

- ±32 ที่ reranker แก้ insurance ได้ ({{v std_pipeline2.json :: A|insurance :: STD :: nDCG@10 | .1f}} → {{v std_pipeline2.json :: A|insurance :: STD+nbR :: nDCG@10 | .1f}}) และช่วย CRAwLeR-DK ({{v std_pipeline2.json :: X|CRAwLeR-DK :: STD :: nDCG@10 | .0f}} → 29–31) แต่ใช้อย่างเดียวก็แลกแบบเดิม (ชีวประวัติ −8, "หัว + ±32" อย่างเดียว mldr −30)
- แบบที่ล็อกผ่าน ({{calc mean([std_pipeline2.json :: * :: STD+ours+zN2R :: nDCG@10]) - mean([std_pipeline2.json :: * :: STD :: nDCG@10]) | +.1f}} เทียบ STD, แย่ลงแค่ชุดไทย {{calc [std_pipeline2.json :: A|NitiBench :: STD+ours+zN2R :: nDCG@10] - [std_pipeline2.json :: A|NitiBench :: STD :: nDCG@10] | .1f}}) แต่ชนะ zR เพราะ insurance ชุดเดียว — ชุดอื่นแย่กว่า zR เล็กน้อย และ Hit@1 ลด {{v std_pipeline2.json :: * :: STD+ours+zR :: Hit@1 | mean .1f}} → {{v std_pipeline2.json :: * :: STD+ours+zN2R :: Hit@1 | mean .1f}}
- แบบสามทางที่แยก "หัว" กับ "±32" เป็นคนละคะแนนได้ดีที่สุด ({{v std_pipeline2.json :: * :: STD+ours+zR3 :: nDCG@10 | mean .1f}}) และไม่เสียชุดอื่นเทียบ zR แต่เป็นแบบที่ไม่ได้ล็อก ยังต้องยืนยัน
- ข้อจำกัด: ข้อความยาวเกิน 512 token ของ reranker ถูกตัดท้าย (dates {{v std_pipeline2.json :: B|dates :: frac_trunc | %.0f}}%, tech-qa {{v std_pipeline2.json :: B|tech-qa :: frac_trunc | %.0f}}%)
- **ครบวงจร** ({{v std_pipeline2_scores.json :: football :: n | d}} คำถามเดิม): ทั้งสองแบบ ±32 ไม่ต่างจาก STD + ours + zR อย่างมีนัยสำคัญทั้ง 3 ชุด (football support F1 {{v std_pipeline2_scores.json :: football :: STD+ours+zN2R :: score | .3f}} / {{v std_pipeline2_scores.json :: football :: STD+ours+zR3 :: score | .3f}} vs {{v std_pipeline2_scores.json :: football :: STD+ours+zR :: score | .3f}}; covid-qa {{v std_pipeline2_scores.json :: covid-qa :: STD+ours+zN2R :: score | .3f}} / {{v std_pipeline2_scores.json :: covid-qa :: STD+ours+zR3 :: score | .3f}} vs {{v std_pipeline2_scores.json :: covid-qa :: STD+ours+zR :: score | .3f}}; NitiBench {{v std_pipeline2_scores.json :: niti :: STD+ours+zN2R :: score | .3f}} / {{v std_pipeline2_scores.json :: niti :: STD+ours+zR3 :: score | .3f}} vs {{v std_pipeline2_scores.json :: niti :: STD+ours+zR :: score | .3f}})
  แต่ 3 ชุดนี้ไม่มีชุดที่ข้อมูลอยู่ chunk ข้างๆ — บอกได้แค่ว่า ±32 ไม่ทำร้ายคำตอบบนชุดอื่น ยังไม่ได้วัดคำตอบบน insurance / CRAwLeR ที่มันช่วย retrieval

**แยกขั้นและรวมคะแนน reranker แบบอื่น** [R51] (ใช้คะแนน reranker ที่เก็บไว้ ไม่ต้องรันโมเดลใหม่):

- **dense ของเราทำหน้าที่หาผู้สมัคร**: ใน pipeline มาตรฐาน gold หลุดจาก top-50 ของ BM25 + dense naive บนชุดที่ chunk ขาดชื่อ (football: มี gold แค่ {{v stage_diag.json :: key=A|football :: H-naive :: cand@50 | .1f}}% ของคำถาม)
  พอใช้ dense แบบ z(naive, N2) เหลือหลุดแค่ {{calc 100 - [stage_diag.json :: key=A|football :: H-z :: cand@50] | .1f}}% ({{v stage_diag.json :: key=A|football :: H-z :: cand@50 | .1f}}%) — ส่วน**การเลือกภายในผู้สมัครเป็นหน้าที่ของ reranker**
- football เสียที่ rerank: reranker ที่เห็นแค่ chunk ชอบ chunk สถิติของนักเตะคนอื่น (Hit@1 15%) และ **z-max ตามคะแนนที่มั่นใจผิดนั้น** (33–36% ทั้งที่หัว + chunk ได้ 56%)
- รวมด้วย**ผลรวม** z-score แทน max — zsum(chunk, หัว + ±32 + chunk) — ต้องให้ทั้งสองมุมมองเห็นด้วย จึงไม่ตามคะแนนที่มั่นใจผิดแบบเดียว:

{{table r51_fusion}}

  football สูงกว่า dense อย่างเดียวเป็นครั้งแรก, insurance กลับมาใกล้ {{v std_pipeline2.json :: A|insurance :: D-z :: nDCG@10 | .0f}}, ชุดไทยเท่ากับ STD, ต่ำกว่า STD เกิน 1 จุดชุดเดียว (maritime-qa {{calc [rerank_fusion.json :: key=B|maritime-qa :: zsum(c,n2)] - [std_pipeline2.json :: B|maritime-qa :: STD :: nDCG@10] | .1f}})
  — **แต่เลือกจาก 10 แบบบน 22 ชุดเดียวกัน** (selection bias) จึงล็อกเป็นแบบหลักแล้วยืนยันกับ reranker ตัวที่สอง (ข้างล่าง [R53])
- reranker ตัดท้ายที่ 512 token เสียน้อย: ให้คะแนนใหม่ที่ 1,024 ได้เฉลี่ย +0.1 ถึง +0.2 (dates {{calc [rerank_fusion1024.json :: key=B|dates :: zsum(c,n2)] - [rerank_fusion.json :: key=B|dates :: zsum(c,n2)] | +.0f}}) ลำดับของวิธีไม่เปลี่ยน

**ยืนยันกับ reranker ตัวที่สอง** [R53] (`Alibaba-NLP/gte-multilingual-reranker-base`, ต่าง family จาก bge; ผู้สมัคร / ข้อความเดิม; สมมติฐาน commit ก่อนให้คะแนน):

{{table rerank_confirm_h}}

- zsum(c, n2) ชนะทั้ง STD และ zmax(c, h) กับ reranker ทั้งสองตัว ส่วน zmax(c, n2) ไม่นิ่ง (เทียบ zmax(c, h) แย่ลงมีนัยสำคัญ {{v rerank_confirm.json :: summary :: bge :: STD+ours+zN2R − STD+ours+zR :: sig_down | d}} / {{v rerank_confirm.json :: summary :: gte :: STD+ours+zN2R − STD+ours+zR :: sig_down | d}} ชุด)
- gte อ่อนกว่ามากบนภาษาไทย (NitiBench STD {{v rerank_confirm.json :: per_set :: A|NitiBench :: gte :: STD :: nDCG@10 | .1f}} vs {{v rerank_confirm.json :: per_set :: A|NitiBench :: bge :: STD :: nDCG@10 | .1f}}) — เลือก reranker สำคัญกว่าการรวมคะแนนสำหรับภาษาไทย
- ยังเป็น 22 ชุดเดิม: ยืนยันข้าม reranker ไม่ใช่ข้ามข้อมูล

**ต้องใช้ z-max ที่ dense ไหมเมื่ออยู่ใน pipeline** [R54] (dense naive / z(naive, N2) / N2 ล้วน คูณทุกมุมมองของ reranker; เกณฑ์ commit ก่อนคำนวณ):

{{table dense_ablation_q}}

- dense ที่มีบริบทยังช่วยแม้ในแบบที่ดีที่สุด: ที่ zsum(c, n2) dense naive {{v dense_ablation.json :: summary :: mean :: naive :: zsum(c,n2) :: nDCG@10 | .2f}} → z {{v dense_ablation.json :: summary :: mean :: z :: zsum(c,n2) :: nDCG@10 | .2f}}
- **แต่ N2 ล้วนได้เท่ากันหรือดีกว่าเล็กน้อย** ({{v dense_ablation.json :: summary :: mean :: n2only :: zsum(c,n2) :: nDCG@10 | .2f}}) — ใน pipeline ที่มี BM25 + reranker การเก็บ embedding N2 ชุดเดียวเป็นทางเลือกที่ถูกกว่า
  ต่างจากการค้นด้วย dense อย่างเดียว (หัวข้อ 4) ที่ยังต้องมี z-max
- ทำไม (ทดสอบด้วยการถอด BM25 / มุมมอง chunk ออก, เกณฑ์ commit ก่อนคำนวณ [R55]): **BM25 ปิดช่องว่างด้านผู้สมัครระหว่าง z กับ N2** (cand@50 เฉลี่ยเมื่อไม่มี BM25 {{v dense_role.json :: summary :: all :: cand :: D|z|50 | .2f}} vs {{v dense_role.json :: summary :: all :: cand :: D|n2only|50 | .2f}},
  เมื่อมี {{v dense_role.json :: summary :: all :: cand :: H|z|50 | .2f}} vs {{v dense_role.json :: summary :: all :: cand :: H|n2only|50 | .2f}}; ข้อ BM25 ผ่านเกณฑ์แบบเฉียด {{v dense_role.json :: summary :: all :: contrast :: P1 :: sig_up | d}} / {{v dense_role.json :: summary :: all :: contrast :: P1 :: sig_down | d}} ชุด)
  ส่วน reranker ที่เห็น chunk เปล่าไม่ได้ปิดช่องว่างในชุดที่ช่องว่างใหญ่ (เพิ่มผู้สมัครไม่ได้) แม้ข้อของมันจะผ่านตามตัวเลข
- **ยืนยันกับ reranker ตัวที่สอง** [R56] (gte, เกณฑ์ "ไม่ด้อยกว่า" ขอบ {{v dense_confirm_gte.json :: delta | .1f}} จุด commit ก่อนให้คะแนน): N2 ล้วน − z ที่ zsum = {{v dense_confirm_gte.json :: summary :: gte :: all :: diff :: n2only − z|zsum(c,n2) :: mean | +.2f}} (95% CI {{v dense_confirm_gte.json :: summary :: gte :: all :: diff :: n2only − z|zsum(c,n2) :: ci_lo | +.2f}} ถึง {{v dense_confirm_gte.json :: summary :: gte :: all :: diff :: n2only − z|zsum(c,n2) :: ci_hi | +.2f}}) ผ่าน ไม่มีชุดที่แย่เกินเกณฑ์กันพัง — ยืนยันข้าม reranker ยังไม่ใช่ข้ามข้อมูล

**ครบวงจรบนชุดที่ข้อมูลอยู่ chunk ข้างๆ และ covid-qa ทุกคำถาม** [R52] (LLM เดิม; insurance ไม่มีคำตอบอ้างอิง → นับว่าตัวเลขในคำตอบตรงกับตาราง chunk เฉลยหรือไม่):

{{table e2e_more_compact}}

- **insurance แก้ได้ครบวงจรเมื่อใช้ ±32 ทั้งสองที่**: retrieval แบบ zsumN2 ได้ chunk เฉลย 98% แต่ถ้าส่ง chunk อย่างเดียว LLM ตอบ "unknown" 82% (ตารางไม่มีชื่อประเทศ ชื่ออยู่ในหัวข้อก่อนตาราง) — ส่ง ±32 ไปด้วยจึงตอบถูก 99%;
  ส่วน STD ส่ง ±32 ก็ไม่ช่วยเพราะ retrieval หา chunk เฉลยได้แค่ 17% — **ปัญหา chunk ขาดบริบทต้องแก้ทั้งตอนค้นและตอนตอบ**
- squad: ส่ง ±32 ช่วย STD เองจนเท่ากับ zsumN2 — ข้อมูลที่ขาดอยู่ใกล้ chunk จึงแทนกันได้; zsumN2 ช่วยเฉพาะเมื่อส่ง chunk อย่างเดียว (และไม่มีนัยสำคัญ)
- covid-qa {{v e2e_more_scores.json :: covid-qa :: n | d}} ข้อ: ส่วนต่างหดจาก {{v std_pipeline_scores.json :: covid-qa :: STD+ours+zR − STD :: 0 | .3f}} ({{v std_pipeline_scores.json :: football :: n | d}} ข้อ, [R48]) เหลือ {{v e2e_more_scores.json :: covid-qa :: STD+ours+zsumN2 − STD :: 0 | .3f}} ไม่มีนัยสำคัญ ดีขึ้น / แย่ลงพอๆ กัน — **ผลลบเดิมมาจากข้อจำนวนน้อย** ตามที่ [R50] วิเคราะห์ไว้

**เวลาตอบต่อคำถาม** [R58] ({{v latency_bench.json :: n_queries | d}} คำถาม ส่งทีละข้อ, RTX 5070 Ti; เกณฑ์ commit ก่อนจับเวลา):

- ก่อนถึง LLM (มัธยฐาน): STD → แบบของเรา (z-2view) = {{v latency_bench.json :: retrieval :: bge :: STD :: total :: p50 | .0f}} → {{v latency_bench.json :: retrieval :: bge :: z-2view :: total :: p50 | .0f}} ms (bge), {{v latency_bench.json :: retrieval :: gte :: STD :: total :: p50 | .0f}} → {{v latency_bench.json :: retrieval :: gte :: z-2view :: total :: p50 | .0f}} ms (gte) — ส่วนที่เพิ่มมาจาก reranker สองมุมมอง; dense N2 + rerank มุมเดียวใช้เวลาเท่า STD
- ครบวงจรรวม LLM (bge, ส่ง chunk เปล่า): {{v latency_bench.json :: e2e :: STD/chunk :: total :: p50 | .0f}} → {{v latency_bench.json :: e2e :: z-2view/chunk :: total :: p50 | .0f}} ms; ส่วนต่างรายคำถาม {{v latency_bench.json :: e2e :: z-2view/chunk − STD/chunk :: pct_of_std | .1f}}% **ไม่ผ่านเกณฑ์ที่ตั้งไว้ว่าเพิ่มไม่ถึง 10%**
- ถ้าส่งหัว + ±32 ให้ LLM ด้วย เทียบ STD ที่ส่ง chunk เปล่า ช้าขึ้น {{v latency_bench.json :: e2e :: z-2view/n2 − STD/chunk :: pct_of_std | .1f}}%
- โหมดเบา (dense z-max + rerank chunk) วัดแยกภายหลัง [R66] ด้วยเกณฑ์ล็อก: ก่อนถึง LLM ต่างจาก STD {{v latency_light.json :: verdict :: L1 :: median_ms :: bge | +.1f}} ms (bge) และครบวงจรเพิ่ม {{v latency_light.json :: verdict :: C :: pct | .1f}}% ที่มัธยฐานรายคำถาม **ผ่านเกณฑ์ < 10%**
- วัดผู้ใช้คนเดียว และครบวงจรได้จากการบวกเวลาที่วัดแยกขั้น; การวัดขั้น LLM รอบแรกมีบั๊ก (`localhost`) แก้แล้ว จดไว้ใน [R58]

## 6. เทียบกับวิธีที่มีอยู่ (RQ4)

### 6.1 SOTA ที่ train มา: InSeNT [R28]

`illuin-conteb/modernbert-large-insent` (Conti et al., EMNLP 2025) — ModernBERT-large ที่ train ให้ใช้บริบทข้าง chunk ด้วย late chunking

{{table r28_insent}}

- รันด้วยโค้ดประเมินของผู้เขียนเอง (`cde_benchmark.ContextualEmbedder`, venv ตามเวอร์ชันที่ใช้บันทึกโมเดล) ได้ตัวเลขเดียวกับของเรา
  (football {{v insent_eval_p1_e1.json :: football :: InSeNT-late | .1f}}, insurance 45.1) และโมเดลบน HF คือ checkpoint สุดท้าย (sha256 ตรงกับ checkpoint-1234)
  ตรวจแล้วว่าไม่ใช่ prefix, attention (sdpa / eager), ความละเอียด (bf16 / fp32) หรือเวอร์ชัน transformers (4.48 / 5.24)
- ตัวเลขใน paper จึงทำซ้ำจากสิ่งที่ปล่อยออกมาไม่ได้ (ชุดรุ่นเก่า football_old ได้ 71.9 — อาจเป็นที่มา แต่ตรวจยืนยันไม่ได้)
- ข้อสรุปที่ปลอดภัย: **บนข้อมูลและโค้ดเดียวกัน วิธีที่ไม่ train นี้ได้สูงกว่าโมเดล InSeNT ที่ปล่อยมา 4 / 5 ชุด**
  แต่อ้างว่า "ดีกว่า SOTA" ไม่ได้; Contextual Retrieval (LLM เขียนบริบทให้ทุก chunk, ผิดเงื่อนไขงานนี้) ใน paper ได้ football {{v paper_reported.json :: conti2025_insent :: Contextual Retrieval :: football | .1f}} / insurance {{v paper_reported.json :: conti2025_insent :: Contextual Retrieval :: insurance | .0f}}
- บน NitiBench InSeNT ได้ {{v insent_eval_p1_e0.json :: niti :: InSeNT-late | .1f}} (ModernBERT-large เป็นโมเดลภาษาอังกฤษ)

### 6.2 งานที่เกี่ยวข้อง (ค้นเมื่อ 2026-11-27)

ค้นด้วย web search และอ่านเนื้อหาจริง 9 งาน (บางงานอ่านส่วนท้ายจากสรุปของเครื่องมือดึงหน้าเว็บ)

{{table related_work}}

**สิ่งที่ไม่ใหม่**
- "late ทั้งเอกสารทำร้ายการค้นภายในเอกสาร" (Zhou et al., Conti et al., DcLBC) — งานนี้เพิ่มการวัดกลไกโดยตรงและการยืนยันบนภาษาไทย
- การใส่ชื่อเรื่อง / heading ให้ chunk (DAPR และงานปี 2026 อีกสองงาน) — ทุกงานต่อเป็นข้อความแล้ว embed ทั้งก้อน (= P-text)
- z-score ต่อ query (ZMUV, Montague & Aslam, CIKM 2001) และการรวมด้วย max (CombMAX, Fox & Shaw 1994) — เทคนิค metasearch ดั้งเดิม

**สิ่งที่ไม่พบในงานที่ค้น** (อ้างได้แค่ "เท่าที่ค้น")
1. ให้หัวเอกสารเป็นบริบทตอน encode แล้วเฉลี่ยเฉพาะ token ของ chunk (P-pool / N2) และการแสดงว่าต่างจากการต่อเป็นข้อความตรงไหน (4.1 ข้อ 2)
2. การรวมคะแนน index แบบไม่มีบริบทกับแบบมีบริบทต่อ query พร้อมการประมาณ mean / std จากตัวอย่างสุ่มสำหรับคลังใหญ่
   (RRF ของสอง index ที่ Yang 2026 เสนอไว้ เราทดสอบแล้ว: เสียเฉลี่ย {{calc mean([max(v["naive"], v["N2"]) - v["rrf"] for v in [fusion3.json :: *]]) | .1f}} vs z-max {{calc mean([max(v["naive"], v["N2"]) - v["z-max"] for v in [fusion3.json :: *]]) | .1f}} [R22])
3. การประเมินครบวงจรที่แสดงว่า chunk ขาดบริบททำให้ LLM ตอบผิดอย่างมั่นใจ

**ตรวจซ้ำด้วยการทบทวนวรรณกรรมเป็นระบบ** (ค้นเมื่อ {{v litreview/summary.json :: date | s}}; protocol ล็อกก่อนค้นใน `litreview/PROTOCOL.md`, ตัวเลขทุกขั้นใน `litreview/PRISMA.md`)
ค้น arXiv + OpenAlex ด้วยคำค้น {{v litreview/queries.json :: queries | count d}} ชุด และงานที่อ้าง Late Chunking / ConTEB / DAPR ได้ {{v litreview/summary.json :: n_raw | ,d}} ระเบียน
(ไม่ซ้ำ {{v litreview/summary.json :: n_unique | ,d}}) คัดกรองชื่อเรื่องและ abstract ตามเกณฑ์ที่เขียนไว้ก่อน เหลือ **{{v litreview/summary.json :: n_included | d}} งาน**
(ใหม่ {{v litreview/summary.json :: n_included_new | d}} งาน; ให้บริบทนอก chunk {{v litreview/summary.json :: by_criterion :: I1 | d}}, ตัด / ขอบ chunk {{v litreview/summary.json :: by_criterion :: I2 | d}},
รวมคะแนน / hybrid {{v litreview/summary.json :: by_criterion :: I3 | d}}, benchmark ที่ต้องใช้บริบท {{v litreview/summary.json :: by_criterion :: I4 | d}})
ผู้คัดกรองคือ Claude คนเดียว (ตัดสินซ้ำแบบไม่ดูผลเดิม {{v litreview/summary.json :: recheck :: agree | d}} / {{v litreview/summary.json :: recheck :: n | d}} ตรงกัน) และตัดสินจาก abstract เท่านั้น — รายชื่อทั้งหมดอยู่ในเว็บ tab Literature review

- ข้อ 1 (P-pool / N2) **ยังไม่พบ**: งานที่ให้บริบทส่วนใหญ่ต่อเป็นข้อความ ({{v litreview/summary.json :: by_lineage :: text-context | d}} งาน — ชื่อเรื่อง, breadcrumb ของหัวข้อ, สรุปเอกสารแบบ Summary-Augmented Chunking)
  หรือ train encoder ({{v litreview/summary.json :: by_lineage :: train-context | d}} งาน); ที่ใกล้ที่สุดคือสาย late chunking ที่เห็นบริบทตอน encode (MPE, AttentionRetriever, การจับคู่ด้วย token ที่มีบริบท)
  แต่ไม่มีงานที่จำกัดบริบทเป็นหัวเอกสาร + ช่วงรอบตัวแล้วเฉลี่ยเฉพาะ chunk โดยไม่ train
- ข้อ 2 (z-max) **ต้องลดข้ออ้างลง**: แนวคิด "ปรับการรวมคะแนนต่อ query" ไม่ใหม่ — มีการทำนายน้ำหนัก fusion ต่อ query, การเลือก BM25 / dense ต่อ query จากรูปการกระจายของคะแนน,
  การ calibrate คะแนนให้อยู่สเกลเดียวกัน และการวิเคราะห์ว่าเมื่อไหร่ไม่ควร fuse — แต่ทั้งหมดรวม **ตัวค้นต่างชนิด** (BM25 + dense);
  ที่ใกล้ที่สุดคือ index สองความละเอียดของ chunk (กว้าง + แคบ) ที่รวมแบบ ensemble — ยังไม่พบการรวม index แบบไม่มีบริบทกับแบบมีบริบทของ chunk ชุดเดียวกัน
- ข้อ 3 **ยังไม่พบในรูปเดียวกัน**: มีงานที่ชี้โหมดล้มเหลวด้านการค้นที่เกี่ยวข้อง (ค้นได้ chunk จากผิดเอกสารเมื่อเอกสารคล้ายกัน; หลักฐานแตกข้าม chunk)
  แต่ยังไม่พบการวัดว่าทำให้ LLM ตอบผิดอย่างมั่นใจ
- หลักฐานที่**สนับสนุน**ข้อค้นพบของเรา: late / contextualized chunking ช่วยค้นทั้งคลังแต่ทำร้ายการค้นภายในเอกสาร (Zhou 2026);
  embedding เวกเตอร์เดียวทำให้หลักฐานช่วงสั้น "เจือจาง" (Evidence Dilution Index) และเอนไปทางต้นเอกสาร (positional bias — สอดคล้องกับ chunk แรกดูดคะแนน, 4.6);
  ข้อสรุปเรื่องวิธีตัด chunk ขึ้นกับชุดข้อมูล / embedding / โปรโตคอลการประเมินมากกว่าตัววิธีเอง (สอดคล้องกับ 3.3 ที่ว่าตำแหน่งตัดสำคัญน้อยกว่าข้อมูลที่ chunk ขาด)
- หลักฐานที่**ท้าทาย**คำอธิบายกลไกของเรา (อ่านฉบับเต็ม): Upgrade the Retriever First (2026) พบเหมือนเราว่า late chunking ทำร้าย Qasper
  ({{v paper_reported.json :: upgrade2026 :: late_minus_plain_qasper | +.1f}} recall, CI {{v paper_reported.json :: upgrade2026 :: late_minus_plain_qasper_ci :: 0 | +.1f}} ถึง {{v paper_reported.json :: upgrade2026 :: late_minus_plain_qasper_ci :: 1 | +.1f}})
  และ cosine ระหว่าง chunk ในเอกสารเดียวกันพุ่งจาก {{v paper_reported.json :: upgrade2026 :: within_doc_cos_qasper :: 0 | .2f}} เป็น {{v paper_reported.json :: upgrade2026 :: within_doc_cos_qasper :: 1 | .2f}}
  — แต่การลดลง**รายเอกสาร**ไม่สัมพันธ์กับการเพิ่มของ cosine (Spearman {{v paper_reported.json :: upgrade2026 :: drop_vs_cos_spearman | .2f}}, ผู้เขียนระบุว่าเป็นการวิเคราะห์สำรวจ)
  ข้อ 1 ของบทคัดย่อแสดงว่าการกลืนกันกับผลที่แย่ลงเกิดพร้อมกันเมื่อเปลี่ยน**ระดับบริบท** [R4] ไม่ได้ทดสอบว่าเอกสารที่กลืนมากเสียมากกว่า จึงควรอ่านว่า "เกิดพร้อมกัน" ไม่ใช่ "เป็นสาเหตุ"
  (รายละเอียดการอ่านฉบับเต็มอยู่ในเว็บ tab Evidence matrix)
- คำเตือนเรื่อง**โปรโตคอลประเมิน** (อ่านฉบับเต็ม): งาน multiverse (2026) พบว่าการเทียบ chunk ที่ดึง k ชิ้นเท่ากันให้ chunk ยาวได้ข้อความมากกว่า —
  fixed-512 ชนะ fixed-128 ใน {{v paper_reported.json :: multiverse2026 :: fixed512_support_count_pct | .1f}}% ของการตั้งค่า แต่เหลือ {{v paper_reported.json :: multiverse2026 :: fixed512_support_budget_pct | .1f}}% เมื่อเทียบที่งบคำเท่ากัน
  ข้อเทียบหลักของเรา (naive / N2 / z-max) ใช้ chunk ชุดเดียวกันจึงไม่ติดปัญหานี้ แต่ R52 ส่งข้อความ n2 (หัว + ±32 token + chunk) ให้ LLM มากกว่า STD ที่ top-5 เท่ากัน
- การรวมคะแนนต่อ query จากรูปการกระจายคะแนนแบบไม่ train มีแล้วสำหรับ BM25 + dense: MARS-Gate ชนะ RRF {{v paper_reported.json :: marsgate2026 :: n_improved | d}} / {{v paper_reported.json :: marsgate2026 :: n_datasets | d}} ชุด
  (ชุดที่ไม่ได้ใช้ปรับค่า +{{v paper_reported.json :: marsgate2026 :: blind_mean_ndcg10_gain | .3f}} NDCG@10) แต่ปรับค่าตั้ง 10 ตัวด้วย label และไม่เทียบกับ interpolation คงที่ — ยืนยันว่าข้อ 2 ต้องลดข้ออ้างเหลือ "รวม index มี / ไม่มีบริบท"
- งานภาษาไทยที่พบ: หน่วยค้นของราชกิจจานุเบกษา, การตัด chunk ที่รู้ morphology ของภาษาไทย และการแบ่งข้อความราชการไทยสำหรับ RAG — ส่วนใหญ่เรื่องขอบ chunk;
  งานราชกิจจานุเบกษา (อ่านฉบับเต็ม) ทดสอบ contextual chunk ด้วย และพบว่าช่วย (SpanRec {{v paper_reported.json :: thaigazette2026 :: word200_vector_spanrec | .3f}} → {{v paper_reported.json :: thaigazette2026 :: contextual200_vector_spanrec | .3f}})
  แต่สร้างบริบทด้วย LLM — ยังไม่พบงานไทยที่ให้บริบทโดยไม่ใช้ LLM

### 6.3 เทียบกับงาน chunking ที่ใช้ RL และตัววัดของงานเหล่านั้น [R46, R47]

ค้นงานที่ใช้ RL / optimization กับการตัด chunk (2026-11-27): **ไม่มีงานไหนปล่อย model หรือ code** (SmartChunk, LitSeg, QESChunker)
จึงทดสอบตัวเขาบนข้อมูลของเราไม่ได้ ตัวเลขที่รายงาน (คนละชุดข้อมูล / embedder / ตัวสร้างคำตอบ — เทียบกับของเราตรงๆ ไม่ได้):

{{table r6_rl_papers}}

- การปรับขอบ / ขนาด chunk ได้เพิ่ม {{calc min([paper_reported.json :: smartchunk2026 :: SmartChunk :: 0] - [paper_reported.json :: smartchunk2026 :: MAL RAG :: 0], [paper_reported.json :: litseg2026 :: LitSeg-Lite :: 0] - [paper_reported.json :: litseg2026 :: LumberChunker + Merge :: 0], [paper_reported.json :: qeschunker2026 :: QESChunker :: 0] - [paper_reported.json :: qeschunker2026 :: paragraph :: 0]) | +.3f}} ถึง {{calc max([paper_reported.json :: smartchunk2026 :: SmartChunk :: 0] - [paper_reported.json :: smartchunk2026 :: MAL RAG :: 0], [paper_reported.json :: litseg2026 :: LitSeg-Lite :: 0] - [paper_reported.json :: litseg2026 :: LumberChunker + Merge :: 0], [paper_reported.json :: qeschunker2026 :: QESChunker :: 0] - [paper_reported.json :: qeschunker2026 :: paragraph :: 0]) | +.3f}} เทียบ baseline ที่ดีที่สุด — ส่วนต่างใหญ่ในตาราง SmartChunk ({{v paper_reported.json :: smartchunk2026 :: fixed-size :: 0 | .3f}} → {{v paper_reported.json :: smartchunk2026 :: context_methods_qa_acc_range :: 0 | .2f}}–{{v paper_reported.json :: smartchunk2026 :: context_methods_qa_acc_range :: 1 | .2f}})
  มาจากวิธีที่ให้บริบท / สรุปแบบลำดับชั้น ไม่ใช่จากขอบ ตรงกับข้อค้นพบของงานนี้ว่า**ข้อมูลที่ chunk ขาดสำคัญกว่าตำแหน่งตัด** (3.3, [R17])
- ใน SmartChunk late chunking ดีกว่า fixed-size ({{v paper_reported.json :: smartchunk2026 :: late chunking :: 0 | .3f}} vs {{v paper_reported.json :: smartchunk2026 :: fixed-size :: 0 | .3f}}) เพราะเป็น QA ระดับเอกสาร ไม่ต้องเลือก chunk ที่ถูกภายในเอกสาร — สอดคล้องกับ 3.1 / 7

**ตัววัดของงานเหล่านั้นบนการทดลองของเรา** ({{v metrics_ext.json :: * | count d}} การทดลองที่มี cache, ×100):

{{table r46_metrics}}

1. ลำดับของวิธีเหมือนกันทุกตัววัด — ข้อสรุปไม่ขึ้นกับ nDCG@10
2. Hit@1 เผยจุดอ่อนของ z-max ชัดกว่า nDCG: ต่ำกว่า N2 ({{v metrics_ext.json :: * :: z :: Hit@1 | mean .1f}} vs {{v metrics_ext.json :: * :: N2 :: Hit@1 | mean .1f}}), กรณีแย่สุดเทียบ naive {{calc min([v["z"]["Hit@1"] - v["naive"]["Hit@1"] for v in [metrics_ext.json :: *]]) | .1f}} (nDCG {{calc min([v["z"]["nDCG@10"] - v["naive"]["nDCG@10"] for v in [metrics_ext.json :: *]]) | .1f}}) — หาเอกสารถูกแต่ chunk อันดับ 1 ผิด (4.6)
3. ชุดที่มีหลายเฉลย z-max ดีที่สุดชัด (Complete@10 {{calc mean([v["z"]["Complete@10"] - v["naive"]["Complete@10"] for v in [metrics_ext.json :: *] if v["multi_gold"]]) | +.1f}} เทียบ naive) และสำหรับ RAG ที่ส่ง top-5 ให้ LLM (Recall@5) z-max ดีกว่า naive {{calc mean([v["z"]["Recall@5"] - v["naive"]["Recall@5"] for v in [metrics_ext.json :: *]]) | +.1f}}

**เพดานของการปรับขอบ chunk** [R47]: เขียน QESChunker ใหม่ตามสูตรใน paper (ไม่มี code ให้) และใช้แทน "ผลดีที่สุดที่ policy ปรับขอบจะทำได้"
(paper fit ขอบด้วยคำถามสังเคราะห์จาก LLM ซึ่งผิดเงื่อนไขงานนี้ จึงทำสองแบบ: oracle = fit ด้วยคำถามทดสอบเอง, cv = fit ด้วยคำถามอื่นของ paper เดียวกัน)

{{table r47_qes}}

- แม้รู้เฉลย การปรับขอบได้เพิ่มแค่ ~{{calc [qes_chunker.json :: J2s :: QES-oracle|naive :: EvRecall@300] - [qes_chunker.json :: J2s :: paragraph|naive :: EvRecall@300] | .1f}} จุดเมื่อเอกสารมีโครงสร้าง และแบบยุติธรรมไม่ได้อะไร — ขอบ paragraph จริงเกือบดีที่สุดอยู่แล้ว
- บนชุดที่ chunk ครบในตัวแบบ Qasper วิธีของเราก็ไม่ช่วย (3.1, 4.4) ส่วนบนชุดที่ chunk ขาดข้อมูล วิธีของเราได้ {{calc mean([v["z"]["nDCG@10"] - v["naive"]["nDCG@10"] for v in [metrics_ext.json :: *]]) | +.0f}} nDCG เฉลี่ย ซึ่งการปรับขอบทำไม่ได้
  (ชื่อ entity อยู่แค่ต้นเอกสาร) — **การปรับขอบ (แนว RL chunking) กับการเติมบริบท (งานนี้) แก้ปัญหาคนละส่วน**;
  การรวมสองแบบเสริมกันบน J2s แต่ไม่ใช่บน J3 จึงยังสรุปทั่วไปไม่ได้

### 6.4 เทียบงานล่าสุดปี 2025–2026 และแนวทางต่อยอดนำร่องแบบไม่ใช้ Cross-Encoder [R67–R72]

นอกเหนือจาก InSeNT และงานปี 2026 ข้างต้น ได้ทดลองเปรียบเทียบเพิ่มเติมกับงานล่าสุด 3 ชิ้นบน benchmark ร่วม 6 ชุด (`ConTEB 5 ชุด + NitiBench`, โมเดลหลักฝั่งเราคือ `jina-v3` 0.57B) พร้อมศึกษานำร่องแนวทางแก้ความช้าของ Cross-Encoder จากหัวข้อ 5.1 ด้วยกลไก `Auto-Gate + Disk SQ4 mmap`:

| วิธี | เงื่อนไข / ขนาดโมเดล | เฉลี่ย ConTEB 5 | เฉลี่ยทั้ง 6 ชุด | พื้นที่ VRAM / Disk | เวลาค้น (p50) |
|---|---|---|---|---|---|
| `Naive` (`jina-v3`) | baseline (`0.57B`) | {{v n2_beyondfinal.json :: summary :: conteb5_mean :: Naive | .2f}} | {{v n2_beyondfinal.json :: summary :: all6_mean :: Naive | .2f}} | VRAM `1×` / Disk `0` | `<1 ms` |
| `Frag_SpanScore` / `Frag_MultiRep_zmax` [R68] | `jina-v3` (`±1` neighbor, [Aloteibi 2026]) | {{v fragmentation_repro.json :: bench_6set_jina3 :: summary :: conteb5_mean :: Frag_SpanScore | .1f}} / {{v fragmentation_repro.json :: bench_6set_jina3 :: summary :: conteb5_mean :: Frag_MultiRep_zmax | .1f}} | {{v fragmentation_repro.json :: bench_6set_jina3 :: summary :: all6_mean :: Frag_SpanScore | .1f}} / {{v fragmentation_repro.json :: bench_6set_jina3 :: summary :: all6_mean :: Frag_MultiRep_zmax | .1f}} | VRAM `1×` / `2×` | `<1 ms` |
| `BeyondFinal FP16` / `SQ4` [R69] | `jina-v3` (token matching, [Luo et al. 2026]) | {{v beyondfinal_repro.json :: bench_6set_jina3 :: summary :: conteb5_mean :: BeyondFinal_FP16 | .1f}} (`SQ4`: {{v beyondfinal_repro.json :: bench_6set_jina3 :: summary :: conteb5_mean :: BeyondFinal_SQ4 | .1f}}) | {{v beyondfinal_repro.json :: bench_6set_jina3 :: summary :: all6_mean :: BeyondFinal_FP16 | .1f}} (`SQ4`: {{v beyondfinal_repro.json :: bench_6set_jina3 :: summary :: all6_mean :: BeyondFinal_SQ4 | .1f}}) | VRAM `80–180×` FP16 / `21–45×` SQ4 | ~`0.4–1.9 ms` |
| `SitEmb-v1.5-Qwen3` 8B (4-bit) [R67] | เทรน LoRA บน `Qwen3-8B` (`res0.5` / `zmax`) | {{v sitemb_eval_c1536.json :: summary :: conteb5_mean :: SitEmb-res0.5 | .1f}} (`zmax`: {{v sitemb_eval_c1536.json :: summary :: conteb5_mean :: SitEmb-zmax | .1f}}) | {{v sitemb_eval_c1536.json :: summary :: all6_mean :: SitEmb-res0.5 | .1f}} (`zmax`: {{v sitemb_eval_c1536.json :: summary :: all6_mean :: SitEmb-zmax | .1f}}) | 8B model + `2×`; index {{v sitemb_eval_c1536.json :: summary :: total_seconds | .0f}} s (~2.4 ชม.) | หนักที่ query 8B |
| **ของเรา (แกนหลัก): `z(n, N2)`** | ไม่เทรน (`jina-v3`, `0.57B`) | **{{v n2_beyondfinal.json :: summary :: conteb5_mean :: z_n_N2 | .2f}}** | **{{v n2_beyondfinal.json :: summary :: all6_mean :: z_n_N2 | .2f}}** | VRAM `2×` / Disk `0` | `<1 ms` |
| **ของเรา (นำร่อง): `Auto-Gate + Disk SQ4 mmap`** [R71, R72] | ไม่เทรน (`jina-v3`, `K=50` / `K=100`) | **{{v autogate_fast.json :: summary :: conteb5_mean :: AG_SQ4_K50 | .2f}}** / **{{v autogate_fast.json :: summary :: conteb5_mean :: AG_SQ4_K100 | .2f}}** | **{{v autogate_fast.json :: summary :: all6_mean :: AG_SQ4_K50 | .2f}}** / **{{v autogate_fast.json :: summary :: all6_mean :: AG_SQ4_K100 | .2f}}** | VRAM **`2×`** + Disk flat `SQ4` | **{{v autogate_fast.json :: summary :: latency_comparison_ms :: football :: speedup1_Disk_SQ4_mmap_K50_ms | .2f}}–{{v autogate_fast.json :: summary :: latency_comparison_ms :: niti :: speedup1_Disk_SQ4_mmap_K50_ms | .2f}} ms** |
| **ของเรา (นำร่อง Zero-Disk): `Online BF16 K=20`** [R72] | ไม่เทรน (`jina-v3`, ไม่ใช้ Disk) | {{v autogate_fast.json :: summary :: conteb5_mean :: AG_FP16_K20 | .2f}} | {{v autogate_fast.json :: summary :: all6_mean :: AG_FP16_K20 | .2f}} (`ConfGate τ=0.5`: {{v autogate_fast.json :: summary :: all6_mean :: ConfGate_K20_tau_0.5_acc | .2f}}, skip {{v autogate_fast.json :: summary :: all6_mean :: ConfGate_K50_tau_0.5_skip | .1f}}%) | VRAM **`2×`** / Disk **`0`** | {{v autogate_fast.json :: summary :: latency_comparison_ms :: niti :: speedup2_BF16_K20_ms | .1f}}–{{v autogate_fast.json :: summary :: latency_comparison_ms :: football :: speedup2_BF16_K20_ms | .1f}} ms |

1. **`SitEmb-v1.5-Qwen3` (8B 4-bit) [R67]:** ต่างจาก InSeNT ที่ checkpoint ใช้งานได้จริง แต่ผลลัพธ์ยืนยันข้อค้นพบหลักของงานนี้สองประการ: (ก) มุมมองบริบทล้วน (`SitEmb-ctx`) **ยังทำร้ายชุดที่ chunk ครบในตัวแม้ในโมเดล 8B ที่เทรนมาเฉพาะ** (`covid-qa` {{v sitemb_eval_c1536.json :: covid-qa :: ctx_minus_chunk :: diff | +.1f}}, `niti` {{v sitemb_eval_c1536.json :: niti :: ctx_minus_chunk :: diff | +.1f}}) ทำให้ต้องผสมกับ `chunk` เปล่าเสมอ, และ (ข) บน `football` วิธีไม่เทรน `z(n, N2)` (`{{v zpool.json :: A :: ConTEB football / J3 :: z(n,N2) | .1f}}`) ยังชนะ `SitEmb-res0.5` (`{{v sitemb_eval_c1536.json :: football :: SitEmb-res0.5 | .1f}}`) เพราะหน้าต่างสมมาตร `1,536` token ของ SitEmb ครอบไม่ถึงต้นเอกสารในบทความยาว ขณะที่ `N2` ปักหมุดหัวเอกสารไว้ตรงจุด
2. **`Fragmentation2026` [R68] และ `BeyondFinal2026` [R69]:** ทำซ้ำกลไกหลักของทั้งสอง paper ได้สอดคล้อง (`QASPER` dose-response `r = {{v fragmentation_repro.json :: stage2_bm25_qasper :: dose_r_B2048 | +.3f}}` และ BeyondFinal เด่นบนชุดที่เนื้อหาครบใน chunk เช่น `covid-qa`, `NitiBench`), แต่ทั้งคู่แก้ปัญหา chunk ขาดหัวเอกสารไม่ได้ (`football`: `Frag_MultiRep` {{v fragmentation_repro.json :: bench_6set_jina3 :: football :: Frag_MultiRep_zmax | .1f}}, `BF_Naive` {{v beyondfinal_repro.json :: bench_6set_jina3 :: football :: BeyondFinal_FP16 :: NDCG@10 | .1f}}; `insurance`: `BF_Naive` {{v beyondfinal_repro.json :: bench_6set_jina3 :: insurance :: BeyondFinal_FP16 :: NDCG@10 | .1f}}) และ `BeyondFinal` ต้องเก็บ token index ใหญ่ขึ้น `80–180×` (FP16) หรือ `21–45×` (SQ4)
3. **การศึกษานำร่อง `Auto-Gate + Disk SQ4 mmap` [R70–R72]:** เมื่อผสาน `N2` กับการจับคู่ระดับ token ([R70] ท่า A/B ได้เฉลี่ย `{{v n2_beyondfinal.json :: summary :: all6_mean :: MethodA_K50_N2Tok | .2f}}–{{v n2_beyondfinal.json :: summary :: all6_mean :: MethodB_N2_BF_zN2 | .2f}}`) แล้วใช้สัญญาณจากด่านแรกของ `z(n, N2)` (`margin(q) = mean(z_n2[top10] - z_naive[top10]) > 0`) คัดสลับด่านสองอัตโนมัติระหว่าง `N2Tok` กับ `NaiveTok` [R71] พบว่า `Auto-Gate + Disk SQ4 mmap` ดันคะแนนโมเดล `0.57B` แบบไม่เทรนขึ้นเป็น **{{v autogate_fast.json :: summary :: all6_mean :: AG_SQ4_K50 | .2f}}** (`K=50`) และ **{{v autogate_fast.json :: summary :: all6_mean :: AG_SQ4_K100 | .2f}}** (`K=100`) — **แซงทั้ง `SitEmb-res0.5` 8B ({{v sitemb_eval_c1536.json :: summary :: all6_mean :: SitEmb-res0.5 | .1f}}) และ `SitEmb-zmax` ({{v sitemb_eval_c1536.json :: summary :: all6_mean :: SitEmb-zmax | .1f}})** โดยใช้ VRAM เพียง `2×` และเวลาค้น **{{v autogate_fast.json :: summary :: latency_comparison_ms :: football :: speedup1_Disk_SQ4_mmap_K50_ms | .2f}}–{{v autogate_fast.json :: summary :: latency_comparison_ms :: niti :: speedup1_Disk_SQ4_mmap_K50_ms | .2f}} ms** (อ่านไฟล์ flat `SQ4` บนดิสก์เฉพาะ Top-K ไม่สร้าง HNSW ให้ token) จึงเป็นแนวทางแก้ปัญหาคอขวดเวลาของ Cross-Encoder (+17% ในหัวข้อ 5.1); ทั้งนี้การทดลองลดขนาดแบบ `Sub-Chunk N2` และ `Anti-Centroid Pruned SQ4` [R71] รวมถึงการย่อหน้าต่าง `Compact N2 (64/±16)` [R72] ให้ผลต่ำกว่าบน `insurance` จึงไม่ใช้แทน `N2`
4. **ขอบเขตของส่วนนี้:** การทดลอง [R67–R72] เป็น **ส่วนเทียบงานล่าสุดและการศึกษานำร่องบน 6 ชุด / โมเดลเดียว (`jina-v3`)** เพื่อขยายมุมมองและชี้ทางแก้คอขวดเวลา ส่วนข้อสรุปหลักของรายงานฉบับนี้ยังคงอยู่ที่สถาปัตยกรรมสองมุมมอง `naive + N2` (`z-max` / `z-sum`) ซึ่งยืนยันครบทั้ง 22 ชุด 2 reranker 17 วิธีตัด chunk และคำตอบ LLM แล้ว

## 7. อภิปรายและข้อแนะนำ

**ทำไมผลต่างจาก paper late chunking**: benchmark ในต้นฉบับ (BEIR, LongEmbed) นับความถูกต้องระดับเอกสาร ใช้คะแนน max ของ chunk
และเอกสารสั้น จึงให้รางวัลกับบริบทร่วมที่ทุก chunk มี งานที่ต้องเลือก chunk ที่ถูกภายในเอกสารเผยด้านลบที่ benchmark เหล่านั้นมองไม่เห็น

**การวัดที่ทำให้ข้ออ้างเปลี่ยน**: ข้อสรุปของงานเปลี่ยนหลายครั้งเมื่อเพิ่มการตรวจ — (1) baseline P-text ทำให้รู้ว่าประโยชน์บนชุดชีวประวัติมาจาก "ข้อมูลหัวเอกสาร"
ไม่ใช่กลไก late chunking; (2) 10 ชุด held-out เพิ่มดูเหมือนบอกว่า ±32 จำเป็นแค่ insurance; (3) us_constitution ทำให้รู้ว่า z-max แย่กว่า naive ได้ {{calc [zpool.json :: B :: us_constitution / J3 :: naive] - [zpool.json :: B :: us_constitution / J3 :: z(n,N2)] | .0f}} จุด;
(4) กลุ่ม D และ CRAwLeR ทำให้ข้ออ้างบางส่วน**กลับมาแข็งขึ้น**: z(naive, N2) ผ่านชุดที่ไม่เคยดู และ ±32 จำเป็นจริงเมื่อเจอข้อมูลที่สร้างมาเพื่อกรณีนี้;
(5) กฎ chunk แรกที่ดูดีบน held-out กลายเป็นการได้ประโยชน์จากวิธีสร้าง benchmark เมื่อแยกวัดตามตำแหน่งของเฉลย;
(6) การเลือกเกณฑ์ของกฎระดับคลังแบบ leave-one-dataset-out เผยว่าเกณฑ์ที่ดูดีเมื่อดูทุกชุดพร้อมกันพังบน mldr และรอบยืนยันผ่านแบบเฉียดขอบ
ข้ออ้างในรายงานนี้คือส่วนที่เหลือหลังการตรวจเหล่านี้

| สถานการณ์ | ข้อแนะนำ |
|---|---|
| ไม่รู้ว่า chunk ครบในตัวหรือไม่ (กรณีทั่วไป) | **z(naive, N2)** |
| เหมือนข้างบน และคลังน่าจะเป็นเอกสารเกี่ยวกับ entity (first_gap สูงชัด ≥ 0.36) | z(naive, N2) + re-N2 ตามกฎระดับคลัง (4.7) — ระวังคลังที่เฉลยมักเป็น chunk แรก (แบบ mldr) |
| รู้ว่าไม่มีกรณีที่ข้อมูลอยู่ chunk ข้างๆ | z(naive, P-pool) (ดีกว่าเล็กน้อย, ไม่ต้องใช้ ±32) |
| รู้ว่าเป็นหน่วยโครงสร้างที่ครบในตัว (paragraph, มาตรา) | naive |
| รู้ว่า chunk อ้างถึงสิ่งที่อยู่ต้นเอกสาร (ชีวประวัติ, บทความเกี่ยวกับ entity) | P-text หรือ P-pool (P-text ง่ายกว่า ใช้กับ API embedding ทั่วไปได้) |
| รู้ว่าข้อมูลที่ขาดอยู่ chunk ข้างๆ (ข้อกำหนดต่อเนื่อง, กฎหมายที่อ้างข้ามมาตรา) | ±32 หรือ N2 (insurance, squad, CRAwLeR); ถ้าเอกสารยาวมากหัวเอกสารอาจทำร้าย ใช้ ±32 อย่างเดียว |
| รู้ว่าคำถามแทบไม่ถามถึงส่วนต้นเอกสาร | z(naive, N2) + กฎ head-min (แก้ "chunk แรกดูดคะแนน" แต่เสียเมื่อเฉลยเป็น chunk แรก) |
| หน่วยโครงสร้างยาวเกินโมเดล | แบ่งย่อย + บริบทภายในหน่วย |
| ใช้ pipeline มาตรฐานที่มี reranker อยู่แล้ว | dense เป็น z(naive, N2) + z-max ของคะแนน reranker แบบ chunk / หัว + chunk (zR); ถ้าข้อมูลอาจอยู่ chunk ข้างๆ ใช้ z(chunk, หัว + ±32 + chunk) — อย่าให้ reranker เห็นบริบทแบบเดียวโดยไม่รวมกับ chunk เปล่า (5.1) |
| ต้องการความแม่นระดับ token-level โดยไม่ใช้ Cross-Encoder (แนวทางนำร่อง 6.4) | `Auto-Gate + Disk SQ4 mmap` (มี SSD) หรือ `Online BF16 K=20` (Zero-Disk) ใช้สัญญาณ `margin(q)` จาก `z(n, N2)` สลับ token view อัตโนมัติ [R71, R72] |
| ไม่ว่ากรณีไหน | อย่าใช้ late ทั้งเอกสารกับงานที่ต้องเลือก chunk |

## 8. ข้อค้นพบข้างทาง

1. **Bug ของตัววัดใน GraLC-RAG** (หัวข้อ 1)
2. **Bug ใน nomic-embed-text-v1** (`NomicBertDynamicNTKRotaryEmbedding`): เมื่อเจอข้อความเกิน 2,048 token จะเขียนทับความถี่ของ rotary position แบบถาวร
   ข้อความสั้นที่ encode ภายหลังได้ embedding เพี้ยน (cosine 0.97–0.985) แก้ด้วยการ reset ก่อน forward ทุกครั้ง; ผล nomic ใน [R5], [R8] จึงไม่ใช้
3. **Content pooling** (ไม่รวม token ของ instruction ในการเฉลี่ย) ช่วย J3 บน NitiBench {{calc [content_pool.json :: niti_J3 :: B :: score] - [content_pool.json :: niti_J3 :: A :: score] | +.3f}} ถึง {{calc [content_pool.json :: niti_J3 :: C :: score] - [content_pool.json :: niti_J3 :: A :: score] | +.3f}} แต่แทบไม่เปลี่ยนบนชุดภาษาอังกฤษ [R15]
4. **ตัวเลขของ InSeNT ใน paper ทำซ้ำไม่ได้** จากโมเดล ข้อมูล และโค้ดที่ปล่อยออกมา (6.1)
5. ไฟล์ ConTEB esg-reports / us_constitution ที่ดาวน์โหลดผ่าน HF parquet API ได้ข้อความ error แทนข้อมูล (split ชื่อ `test` ไม่ใช่ `train`) — ต้องโหลดผ่าน `datasets`

## 9. ข้อจำกัด

- **ค่าที่ล็อกมาจากกลุ่ม A**; บน held-out ระยะห่างจากตัวที่ดีกว่าเพิ่มจาก {{v zpool.json :: summary :: A (เลือกค่า) :: regret_z(n,N2) :: 0 | .1f}} เป็น {{v zpool.json :: summary :: B (held-out ConTEB) :: regret_z(n,N2) :: 0 | .1f}} เฉลี่ย (มากสุด {{v zpool.json :: summary :: B (held-out ConTEB) :: regret_z(n,N2) :: 1 | .1f}}) — ตัวเลขกลุ่ม A มองโลกในแง่ดีเกินไป
- กรณีที่ข้อมูลอยู่ chunk ข้างๆ มีหลักฐาน 3 ชุด (insurance เอกสารเดียว {{v std_pipeline2.json :: A|insurance :: n_q | d}} คำถาม, squad, CRAwLeR-DK {{v std_pipeline2.json :: X|CRAwLeR-DK :: n_q | d}} คำถาม) ยังไม่รู้ว่าพบบ่อยแค่ไหนในข้อมูลจริง
- z-max แย่กว่า naive ได้ {{calc -min([v["z(n,N2)"] - v["naive"] for v in [zpool.json :: B :: *] + [zpool.json :: C :: *]]) | .1f}} จุดเมื่อบริบททำร้ายมาก (us_constitution J3; mldr J3 {{calc [big_j3.json :: mldr-conteb-eval :: z(n,N2)] - [big_j3.json :: mldr-conteb-eval :: naive] | .1f}} [R41]) และห่างจากตัวที่ดีกว่าได้ถึง {{calc max([max(v["naive"], v["N2"]) - v["z(n,N2)"] for v in [zpool.json :: B :: *]]) | .0f}} จุดเมื่อบริบทช่วยมาก (J3 scientists / physicists);
  สาเหตุหาได้แล้ว (4.6) วิธีแก้ที่ดีที่สุด (4.7) ยังขึ้นกับเกณฑ์ที่ไม่นิ่ง; ปรับ K / pool ไม่ช่วย (ไม่ไวต่อค่าเหล่านี้ [R39])
- กฎระดับคลัง (4.7) ยืนยันได้แค่ข้ามโมเดล ไม่ข้ามชุดข้อมูล และขอบของเกณฑ์ first_gap ซ้อนกับชุดที่ห้ามเปลี่ยน (mldr) — ใช้เป็นตัวเลือกเสริมเท่านั้น
- กลุ่ม D เป็นชุดที่ chunk ครบในตัวเป็นส่วนใหญ่ จึงยืนยันด้าน "ปกป้อง" มากกว่าด้าน "ได้ประโยชน์"
- การประเมินครบวงจร: 3 ชุด × ({{v e2e_scores.json :: football :: n | d}} ตรวจด้วยมือ + {{v e2e_big_scores.json :: football :: n | d}} วัดอัตโนมัติ) [R26, R37], LLM ตัวเดียวแบบ quantize หนัก, ผู้ตรวจคนเดียวคือ Claude, football ไม่มีคำตอบอ้างอิง
  (ใช้ F1 กับ chunk เฉลยแทน); บนชุดครบในตัว z-max ไม่ต่างจาก naive อย่างมีนัยสำคัญ
- pipeline มาตรฐาน (5.1) ใช้ BM25 / reranker / dense แบบเดียว; zR ออกแบบหลังเห็นผลรอบแรกจึงยังไม่ใช่การยืนยันที่ล็อกล่วงหน้า; แบบ ±32 ที่ reranker ถูกตัดท้ายที่ 512 token (dates {{v std_pipeline2.json :: B|dates :: frac_trunc | %.0f}}%, tech-qa {{v std_pipeline2.json :: B|tech-qa :: frac_trunc | %.0f}}%) และวัดคำตอบได้แค่ 3 ชุดที่ไม่มีกรณีข้อมูลอยู่ chunk ข้างๆ; แบบสามทางที่ดีที่สุด ({{v std_pipeline2.json :: * :: STD+ours+zR3 :: nDCG@10 | mean .1f}}) ไม่ได้ล็อกล่วงหน้า
  และบนคำตอบของ covid-qa แบบที่ใส่วิธีของเราแย่กว่า STD เล็กน้อยอย่างมีนัยสำคัญ
- เทียบ SOTA ได้เฉพาะโมเดล InSeNT ที่ปล่อยมาซึ่งให้ผลต่ำกว่า paper มาก และงานล่าสุด 3 ชิ้นบน 6 ชุด (`SitEmb-v1.5-Qwen3` 8B 4-bit [R67], `Fragmentation2026` [R68], `BeyondFinal2026` [R69]); ยังไม่ได้เทียบโมเดล contextual เชิงพาณิชย์ (voyage-context, pplx-embed-context)
  บน NitiBench วิธีนี้ไม่ได้ช่วย (z-max ≈ naive); โมเดลที่ดีที่สุดคือ multilingual-e5-large แบบ naive ({{v strong_models.json :: niti/ME5L :: naive | .1f}}) สูงกว่า BGE-M3 ({{v nitibench.json :: rows :: method=BGE-M3 :: MRR@10 | %.1f}}) [R36]
- หลายการทดลองใช้ข้อมูลส่วนย่อย (narrative-qa / dates / squad / mldr สุ่ม ≤ 3,000 คำถาม)
- ตัววัดของ Qasper (ครอบคลุม ≥ 50%) ลงโทษการแบ่ง paragraph ยาว ทิศทางบางผลจึงขึ้นกับตัววัด [R13]
- การทบทวนวรรณกรรม (6.2) ค้นเฉพาะ arXiv + OpenAlex ด้วยคำค้นที่กำหนด, คัดกรองโดย Claude คนเดียวจาก abstract และไม่รวมงานที่ไม่ใช่ภาษาอังกฤษ — อาจพลาดงานที่ใช้คำต่างไปหรือไม่ขึ้นสองแหล่งนี้;
  อ่านฉบับเต็มเฉพาะงานที่เกี่ยวที่สุด {{v litreview/matrix.json :: rows | count d}} งาน (อีก {{v litreview/matrix.json :: pending | count d}} งานติด paywall หรือเว็บปฏิเสธการอ่านอัตโนมัติ)
- R52 (ส่ง ±32 ให้ LLM) ไม่ได้คุมปริมาณข้อความ: แบบ n2 ส่งข้อความมากกว่า STD ที่จำนวน chunk เท่ากัน ผลที่ดีขึ้นจึงอาจมาจากปริมาณข้อความส่วนหนึ่ง (ยังไม่ได้เทียบที่งบ token เท่ากัน; ดู 6.2)
- ผลว่า N2 ล้วนใช้แทน z-max ที่ dense ได้ใน pipeline [R54, R56] มาจาก 22 ชุดเดิมและผู้สมัครชุดเดียวกัน (ยืนยันข้าม reranker สองตัวแล้ว แต่ยังไม่ข้ามข้อมูล และไม่ได้วัดคำตอบ LLM) โดย {{v dense_ablation.json :: summary :: posthoc_large_corpus :: n_small | d}} ชุดมีคลังไม่เกิน {{v dense_ablation.json :: summary :: posthoc_large_corpus :: min_chunks_exclusive | d}} chunk ซึ่งผู้สมัคร 50 ตัวเป็นสัดส่วนใหญ่ของคลัง การเลือก dense จึงมีโอกาสส่งผลน้อย
- การตัด chunk: ตัวเลขหลักในรายงานใช้ chunk ตามชุดข้อมูล. ไล่การตัดแบบไม่ใช้ LLM {{v chunk_robust.json :: verdict :: Q1 :: n | d}} แบบแล้วเฉพาะการค้นด้วย embedding บน jina-v3 และ 6 ชุดเดิม [R63]: z-max ไม่แพ้ naive เกินเกณฑ์ที่ล็อกบนการตัดเดียวกัน {{v chunk_robust.json :: verdict :: Q1 :: n_pass | d}} แบบ (N2 เดี่ยวผ่าน {{v chunk_robust.json :: observations :: rule_by_method :: N2 :: n_pass | d}} แบบ) แต่คะแนนยังเปลี่ยนมากตามการตัด และตัววัดเอนเข้าหาขอบ chunk เดิม. ใน pipeline BM25 + dense → reranker [R64] แบบหลัก (zsum) ผ่านเกณฑ์ {{v chunk_rerank.json :: verdict :: Q1 :: n_pass | d}} จาก {{v chunk_rerank.json :: verdict :: Q1 :: n | d}} แบบ — ที่ไม่ผ่านคือ fix512 และย่อหน้า (chunk ยาว ถูก reranker ตัดท้ายมาก). ให้คะแนนใหม่ที่ 1024 token [R65] แล้วผ่าน {{v chunk_rerank_ext.json :: verdict :: rules :: B :: n_pass | d}} จาก {{v chunk_rerank_ext.json :: verdict :: rules :: B :: n | d}} แบบ (ทดสอบบนข้อมูลชุดเดิม, ไม่ได้วัดเวลา); dense ที่มีบริบทยังเพิ่มจาก dense naive + zsum ตามเกณฑ์ {{v chunk_rerank_ext.json :: verdict :: A :: n_needed | d}} แบบ แต่ขนาดต่างกันมาก ({{v chunk_rerank_ext.json :: verdict :: A :: min_diff | +.1f}} ถึง {{v chunk_rerank_ext.json :: verdict :: A :: max_diff | +.1f}}; น้อยเมื่อ chunk ใหญ่). ยังไม่ได้ลองกับคำตอบ LLM, โมเดลค้นอื่น หรือการปรับ ±m ตามขนาด
- ConTEB football มี chunk หัวข้อ / ว่างจำนวนมาก; คุมแล้ว [R60]: รวมเข้ากับเนื้อหา naive ดีขึ้นเล็กน้อย ({{v heading_merge.json :: football/J3 :: R1 :: naive − orig :: 0 | +.1f}} บน jina-v3, ปิดช่องว่างได้สัดส่วน {{v heading_merge.json :: verdict :: closed | .2f}}) ประโยชน์ของ N2 จึงไม่ได้มาจาก chunk เหล่านั้นเป็นหลัก
  แต่ตัวเลข football ในรายงานวัดบน chunk ของชุดข้อมูลเดิม และบน chunk เดิมนั้น N2 ได้คะแนนต่ำกว่าบน chunk ที่รวมหัวข้อแล้ว (สังเกต, ไม่ได้ล็อกเป็นเกณฑ์)
- naive เฉลี่ยรวม token พิเศษขณะที่ N2 เฉลี่ยเฉพาะ chunk — คุมแล้ว [R57]: บน ConTEB กรณีที่บริบทช่วย ผลที่เหลือเมื่อ pooling เท่ากันคือ {{v pool_control.json :: summary :: H1 :: share_pct | .1f}}% ของผลเดิม;
  ยกเว้นภาษาไทยกับ jina-v3 ที่ naive แบบไม่รวม token พิเศษดีกว่าราว {{v pool_control.json :: per_exp :: A|niti|J3 :: diff :: pool :: 0 | .1f}}–{{v pool_control.json :: per_exp :: C|WangchanX|J3 :: diff :: pool :: 0 | .1f}} จุด baseline ของชุดไทยในรายงานจึงต่ำกว่าที่ทำได้
- กลไก "embedding กลืนกัน" (ข้อ 1 ของบทคัดย่อ) แสดงความสัมพันธ์ระหว่างระดับบริบทเท่านั้น; งานอื่นพบว่ารายเอกสารแทบไม่สัมพันธ์ (6.2) จึงยังไม่ใช่หลักฐานเชิงสาเหตุ
- ส่วนต่อยอด `N2 + BeyondFinal` / `Auto-Gate` [R70–R72] ทดลองเป็นนำร่องเฉพาะ 6 ชุด (`ConTEB 5 + NitiBench`) บนโมเดลเดียว (`jina-v3`) และ `Disk SQ4 mmap` วัดบนไฟล์ `~0.5–1.2 GiB` ที่อาจได้ประโยชน์จาก OS page cache (cold I/O บนคลังระดับสิบ GB จะมีค่า read เพิ่มขึ้น)

## 10. งานต่อ

- กฎระดับคลัง "z; ถ้า first_gap ≥ 0.30 ใช้ re-N2" ผ่านการยืนยันข้ามโมเดล [R45] แต่ต้อง (1) ยืนยันกับชุดข้อมูลใหม่ และ (2) หาสถิติที่แยก "เฉลยเป็น chunk แรกจริง" (mldr) ออกจาก "ชื่อดูดคะแนน" (ชีวประวัติ) ได้ดีกว่า first_gap ซึ่งซ้อนกันใกล้ขอบ
- แก้ "chunk แรกดูดคะแนน" โดยไม่ train: หาสัญญาณที่ไม่ใช้ LLM ซึ่งบอกว่าคำถามถามถึง "ตัว entity" หรือ "รายละเอียดในเอกสาร" เพื่อเลือก naive / N2 ต่อ query
  (กฎที่รู้ลักษณะข้อมูล เช่น กฎ chunk แรก หรือการตัดชื่อจาก query ลองแล้วและทำร้ายชุดอื่นเสมอ — หัวข้อ 4.6)
- เลือกอัตโนมัติว่าเอกสารยาวพอที่หัวเอกสารไม่ช่วย (CRAwLeR) แล้วใช้ ±32 แทน N2 — z(naive, ±32) แบบใช้กับทุกชุดลองแล้วแย่กว่า z(naive, N2) [R38, R39]
- ชุดที่สี่ที่ข้อมูลอยู่ chunk ข้างๆ (เช่น CRaQAn ซึ่งมี coreference ข้าม chunk) เพื่อดูว่ากรณีนี้พบบ่อยแค่ไหน
- attention mask แบบ block ใน forward เดียวต่อเอกสาร (ผลควรเท่า N2 แต่ encode เอกสารครั้งเดียว) เพื่อลดค่าใช้จ่ายของการสร้าง index [R40]
- ขยายการประเมินครบวงจร (LLM หลายตัว, ผู้ตรวจที่เป็นคน, ชุดที่มีคำตอบอ้างอิงแทน support F1 ของ football)
- pipeline มาตรฐาน: ยืนยัน zsum(c, n2) บนข้อมูลชุดใหม่ (ยืนยันข้าม reranker แล้ว [R53]), ยืนยันแบบสามทาง (chunk / หัว + chunk / ±32) แบบล็อกล่วงหน้า, วัดคำตอบของแบบ ±32 บนชุดที่ข้อมูลอยู่ chunk ข้างๆ (insurance / CRAwLeR ต้องมีคำตอบอ้างอิง), และยืนยันผลบน covid-qa ด้วยคำถามมากกว่า {{v std_pipeline_scores.json :: covid-qa :: n | d}} ข้อ (สาเหตุหาแล้ว [R50])
- ส่วนต่อยอด `Auto-Gate + Disk SQ4 mmap` [R71, R72]: ขยายจาก 6 ชุดนำร่องไปครบทั้ง 22 ชุด, ทดสอบข้ามโมเดล embedding อื่น (`bge-m3`, `mE5-large`), และวัด cold NVMe I/O บนคลังขนาดล้าน chunk

## ภาคผนวก: สคริปต์และผล

ตารางนี้สร้างจาก meta ของ `docs_src/RESULTS/` (สคริปต์ / ไฟล์ผล) และชื่อไฟล์ใน `logs/` — ไม่ได้พิมพ์เอง

{{table appendix}}

**สารบัญการวัดทั้งหมด**: `collect_results.py` (helper, ไม่ใช้ GPU) แตกทุกตัวเลขในไฟล์ผลข้างบนเป็นตารางเดียว `results/all_measurements.csv`
และสร้าง `MEASUREMENTS.md` (หัวข้อ R → สคริปต์ / ไฟล์ผล / ชุดข้อมูล / โมเดล / ตัววัด); ค้นได้ด้วย `collect_results.py find dataset=... R=...`

รันใน venv ของ `../paper_repro` (transformers 4.43 สำหรับโมเดล jina/nomic) ยกเว้น `run_bench.py`, `prep_chunk_data.py`, `e2e_score.py`, `e2e_big_score.py`, `insent_eval.py`, `std_pipeline.py`, `std_pipeline_score.py`
ที่ใช้ venv ของโฟลเดอร์นี้ (`uv run`); ข้อมูล ConTEB แปลงเป็น `data/conteb.json`, `data/conteb_heldout.json`, `data/conteb_extra.json` จาก parquet ใน `data/conteb/`
