# สารบัญการวัดทั้งหมด

*สร้างอัตโนมัติด้วย `collect_results.py` — อย่าแก้มือ; รันใหม่หลังมีผลใหม่*

- ทุกตัวเลขอยู่ใน `results/all_measurements.csv` (1 แถว = 1 ค่า, 53,672 ค่าจาก 98 ไฟล์)
- คอลัมน์ group / dataset / model / metric เดาจากชื่อ key; ส่วนที่ไม่รู้จักอยู่ใน method; `path` = ทางเดินใน JSON แบบเต็ม (ใช้ยืนยันได้เสมอ)
- ค้น: `.venv/Scripts/python.exe tools/collect_results.py find dataset=insurance R=49` หรือ `from collect_results import find`
- ความหมายของตัวเลขและวิธีวัดอยู่ในหัวข้อเดียวกันของ `RESULTS.md` (อ้างเป็น [R…]) — ไฟล์นี้เป็นแค่สารบัญ
- metric ว่าง = ไฟล์ไม่ได้ระบุชื่อตัววัดใน key (เช่น `{"naive": 0.69}`) — ดู `metric_hint` (ตัววัดที่หัวข้อนั้นใน RESULTS.md พูดถึงบ่อยสุด หรือ "(ตามชุด)" = ตัววัดหลักของชุดนั้น: NitiBench / WangchanX MRR@10, Qasper EvRecall@300, ชุดอื่น nDCG@10) แล้วยืนยันกับตารางใน RESULTS; สเกลบางไฟล์ 0–1 บางไฟล์ ×100
- ชื่อชุดข้อมูลทำให้เป็นแบบเดียวกัน (niti → NitiBench, mldr-conteb-eval → mldr ฯลฯ); ConTEB narrative-qa กับ narrative_qa_non_0:train (กลุ่ม D) เป็นคนละชุด
- กลุ่ม: A เลือกค่า, B / C held-out, D ไม่เคยดู, E ยืนยันกฎด้วยโมเดลใหม่, X CRAwLeR-DK (ดู REPORT หัวข้อ 2)
- โมเดล: J2s jina-v2-small, J2b jina-v2-base, J3 jina-embeddings-v3, ME5 multilingual-e5-base, ME5L multilingual-e5-large, Nom nomic-embed-text-v1, Nom15 nomic-embed-text-v1.5, MiniLM all-MiniLM-L6-v2, BGE-M3

| R | หัวข้อ | สคริปต์ | ไฟล์ผล | ค่า | ชุดข้อมูล | โมเดล | ตัววัดใน key | ตัววัดหลักของหัวข้อ |
|---|---|---|---|---|---|---|---|---|
| 1 | Qasper (test): หา evidence paragraph ภายใน paper | `run_bench.py` | `qasper.json` | 79 |  | MiniLM, BGE-M3 | Hit@1, Hit@3, Hit@5, Recall@1, Recall@3, Recall@5 … (+5) | All@5, Recall@5, Hit@1 |
| 2 | NitiBench-CCL: หามาตรากฎหมายไทยจากทั้งคลัง | `run_bench.py` | `nitibench.json` | 26 |  | ME5, BGE-M3 | MRR@10, MRR@10_CI | MRR@10, MRR@1 |
| 3 | เทียบวิธี chunking | `chunking_bench.py`, `prep_chunk_data.py` | `chunking_niti.json`, `chunking_qasper.json` | 203 |  |  | section (มาตรฐาน), MRR@10, EvRecall@200, EvRecall@500, All@200, All@500 … (+3) | MRR@10 |
| 4 | ทำไม late chunking ถึงแย่ลง | `diag_late_niti.py` | `diag_late_niti.json` | 32 |  |  | MRR@10 | MRR@10 |
| 5 | ลองหลายโมเดล + Qasper แยก paper สั้น/ยาว | `diag_late_qasper.py`, `diag_late_niti_models.py` | `diag_late_niti_models.json`, `diag_late_qasper.json` | 196 |  | J3, ME5, J2s, J2b, Nom | MRR@10, seconds, Hit@1, EvRecall@5 | MRR@10 |
| 6 | ลองปรับ late chunking แบบไม่ต้อง train | `improve_late_quick.py`, `beir_interp.py` | `beir_interp.json`, `improve_late_quick.json` | 112 | NFCorpus, SciFact, FiQA, Qasper | J2s, J3 |  | MRR@10, nDCG@10 |
| 7 | Layer แบบยุติธรรม + two-stage | `late_quick2.py` | `late_quick2.json` | 30 | Qasper, NFCorpus, SciFact | J2s, J3 | MRR@10 | Hit@1, MRR@10, nDCG@10 |
| 8 | ไล่ขนาด chunk บน Qasper | `size_sweep.py` | `size_sweep.json` | 144 |  | J2s, Nom |  |  |
| 9 | Late chunking แบบจำกัดบริบท (local window) | `local_window.py` | `local_window.json` | 96 |  | J2s, Nom |  | EvRecall@300 |
| 10 | Local context บน NitiBench และ BEIR | `margin_test.py` | `margin_test.json` | 76 | NitiBench, NFCorpus, SciFact | J3, ME5, J2s | MRR@10 | MRR@10, nDCG@10 |
| 11 | Adaptive margin ตามความยาว chunk | `adaptive_margin.py` | `adaptive_margin.json` | 100 | Qasper, NitiBench, NFCorpus, SciFact | J2s, Nom, ME5 | score |  |
| 12 | ทาง A: Structure-bounded late chunking | `bounded_late.py` | `bounded_late.json` | 366 | Qasper, NitiBench | J2s, Nom, ME5, J3 | score, section_naive, MRR@10, section-split128 | EvRecall@300, MRR@10 |
| 13 | แยกผลทาง A ตามความยาวหน่วยเฉลย | `length_breakdown.py` | `length_breakdown.json` | 108 | Qasper, NitiBench | J2s, Nom, ME5, J3 |  | F1 |
| 14 | Control ของทาง A | `controls.py` | `controls.json` | 228 | Qasper, NitiBench | J2s, Nom, ME5, J3 |  |  |
| 15 | ตรวจ content pooling | `content_pool.py` | `content_pool.json` | 96 | Qasper, NitiBench | J3, Nom, ME5 | score | MRR@10 |
| 16 | ทาง B: เอกสารไม่มีโครงสร้าง | `path_b.py` | `path_b.json` | 146 |  | J2s, Nom | score | EvRecall@300 |
| 17 | ตัวหาขอบที่ดีกว่า | `boundary.py` | `boundary.json` | 198 |  | J2s, Nom | Pk, WD, F1, score | Pk, WD, F1 |
| 18 | N1: ConTEB — chunk ที่ "ต้องใช้บริบท" | `conteb_eval.py` | `conteb_eval.json` | 114 | football, geography, covid-qa, insurance, narrative-qa, mldr | J2s | nDCG@10 | nDCG@10 |
| 19 | N2: บริบท = หัวเอกสาร + ช่วงรอบตัว | `head_local.py` | `head_local.json` | 234 | Qasper, NitiBench | J2s, J3 | score | nDCG@10, EvRecall@300, MRR@10 |
| 20 | N6: รวม naive + N2 | `fusion.py` | `fusion.json` | 49 | football, geography, insurance, covid-qa, narrative-qa, Qasper, NitiBench | J2s, J3 |  |  |
| 21 | ตรวจ max(naive, N2) เพิ่ม: BEIR, mE5, ConTEB ที่เหลือ | `fusion2.py` | `fusion2.json` | 59 | football, geography, insurance, covid-qa, NitiBench, narrative-qa | ME5, J3 |  | nDCG@10 |
| 22 | N7: รวม naive + N2 แบบปรับสเกล | `fusion3.py` | `fusion3.json` | 133 | NFCorpus fixed, NFCorpus sentences, SciFact fixed, SciFact sentences, football, geography, insurance, covid-qa … (+2) | J2s, J3, ME5 |  |  |
| 23 | z-max แบบใช้ได้กับคลังใหญ่ | `fusion_topn.py` | `fusion_topn.json` | 208 | football, geography, insurance, covid-qa, narrative-qa, NitiBench | J2s, ME5, J3 |  |  |
| 24 | ยืนยันกับชุดที่ไม่เคยใช้เลือกค่า (held-out) | `heldout.py` | `heldout.json` | 103 | us-presidents, scientists, companies, physicists, authors, dates, tech-qa, maritime-qa … (+1) | J2s, J3 |  | nDCG@10 |
| 25 | Held-out ด้านที่ naive ดีกว่า | `heldout2.py` | `heldout2.json` | 27 | mldr | ME5, J3, J2s |  | MRR@10, EvRecall@300, nDCG@10 |
| 26 | ประเมินแบบครบวงจร: retrieval → คำตอบของ LLM | `e2e_rag.py`, `e2e_score.py` | `e2e_manual_review.json`, `e2e_scores.json` | 51 | football, covid-qa, NitiBench |  | unknown, gold_in_top5, f1 | token F1, F1 |
| 27 | Baseline หัวเอกสารเป็นข้อความ | `prefix_baseline.py` | `fusion2.json`, `head_local.json`, `prefix_baseline.json`, `zpool.json` | 689 | football, geography, insurance, covid-qa, NitiBench, narrative-qa, Qasper, NFCorpus fixed … (+14) | ME5, J3, J2s | score |  |
| 28 | เทียบกับ SOTA ที่ train มา: InSeNT | `insent_eval.py` | `insent_eval_p1_e0.json`, `insent_eval_p1_e1.json`, `paper_reported.json` | 133 | football, geography, insurance, covid-qa, narrative-qa, NitiBench, crawler2026 | InSeNT-naive, InSeNT-late, insent, InSeNT | section_coverage_ratio, cost_ratio, mrr5_all, mrr5_answerable, recall3, mrr3 | nDCG@10, MRR@10 |
| 29 | ข้อมูลที่ขาดอยู่ chunk ข้างๆ: ทดสอบเพิ่มนอกจาก insurance | `neighbour_test.py` | `neighbour_test.json` | 261 | us_constitution, esg-reports, us-presidents, scientists, companies, physicists, authors, dates … (+2) | J2s, J3 |  | nDCG@10 |
| 30 | z(naive, P-pool) เทียบ z(naive, N2) ทุกกลุ่มชุด | `zpool.py` | `zpool.json` | 264 | NFCorpus fixed, NFCorpus sentences, SciFact fixed, SciFact sentences, football, geography, insurance, covid-qa … (+13) | J2s, J3, ME5 |  |  |
| 31 | งานช่วงกลางคืน 1–2: รวมคะแนนแบบอื่น และสาเหตุที่ z-max เสีย | `fusion_route.py`, `diag_zmax.py` | `diag_zmax.json`, `fusion_route.json` | 692 | scientists, physicists, authors, companies, us_constitution, us-presidents, dates, NFCorpus fixed … (+15) | J3, J2s, ME5 | cos_intra_naive, cos_intra_N2, gold_first |  |
| 32 | งานกลางคืน 2b: กฎ "chunk แรก" ใน z-max — ได้ผลบน benchmark แต่เป็นการแลก | `head_rule.py`, `head_rule_check.py` | `head_rule.json`, `head_rule_check.json` | 324 | football, geography, insurance, covid-qa, narrative-qa, NitiBench, us_constitution, esg-reports … (+11) | J2s, ME5, J3 |  |  |
| 33 | งานกลางคืน 3: z-max สามทาง / สี่ทาง | `threeway.py` | `threeway.json` | 504 | NFCorpus fixed, NFCorpus sentences, SciFact fixed, SciFact sentences, football, geography, insurance, covid-qa … (+15) | J2s, J3, ME5 |  |  |
| 34 | งานกลางคืน 4: ยืนยันกับกลุ่ม D — ชุดที่ไม่เคยดูเลย ค่าล็อกทั้งหมด | `groupD.py` | `groupD.json` | 116 | us_constitution:test_8k, us_constitution:hard_test_8k, narrative_qa_non_0:train, football-max:train, squad | J2s, J3 |  | nDCG@10 |
| 35 | งานกลางคืน 5: ชุดที่ข้อมูลอยู่ chunk ข้างๆ จริง — CRAwLeR-DK | `crawler_eval.py` | `crawler_eval.json` | 84 |  | J3, ME5 | ndcg10, recall10 | nDCG@10 |
| 36 | งานกลางคืน 6: โมเดลหลักที่แรงกว่า | `strong_models.py` | `strong_models.json` | 76 | football, geography, insurance, covid-qa, us-presidents, scientists, physicists, us_constitution … (+2) | Nom15, ME5L |  | MRR@10 |
| 37 | งานกลางคืน 8: ประเมินครบวงจรเพิ่ม — 120 คำถามใหม่ต่อชุด | `e2e_big.py`, `e2e_big_score.py` | `e2e_big_scores.json` | 48 | football, covid-qa, NitiBench |  | gold_in_top5, unknown, score | F1, support F1 |
| 38 | [นอกแผน] บริบทข้างๆ อย่างเดียว (ไม่มีหัวเอกสาร) แทน N2 | `local_ctx.py` | `local_ctx.json` | 405 | football, geography, insurance, covid-qa, narrative-qa, us_constitution, esg-reports, us-presidents … (+14) | J2s, ME5, J3 |  |  |
| 39 | [นอกแผน] ความไวของ z-max ต่อ K / pool บน held-out และ z(naive, ±32) บน CRAwLeR | `zmax_sens.py` | `zmax_sens.json` | 42 | CRAwLeR-DK | J3, ME5 |  | nDCG@10 |
| 40 | [นอกแผน] ค่าใช้จ่ายจริง | `cost_bench.py` | `cost_bench.json` | 28 | covid-qa, football | J2s, J3 |  |  |
| 41 | [นอกแผน] jina-v3 บน ConTEB mldr และ squad | `big_j3.py` | `big_j3.json` | 10 | mldr, squad |  |  | nDCG@10 |
| 42 | [นอกแผน] ตัดชื่อเฉพาะออกจาก query เฉพาะตอนค้น naive | `name_mask.py` | `name_mask.json` | 315 | football, geography, insurance, covid-qa, narrative-qa, us_constitution, esg-reports, us-presidents … (+14) | J2s, ME5, J3 |  |  |
| 43 | [นอกแผน] O9: เลือกบริบทของแต่ละ chunk จาก attention ของโมเดล แทนหัว + ±32 แบบตายตัว | `attn_ctx.py` | `attn_ctx.json` | 452 | insurance, covid-qa, football, geography, narrative-qa, NitiBench, CRAwLeR-DK | J2s, ME5, J3 |  | nDCG@10 |
| 44 | [นอกแผน] O10 + O11: เลือกวิธีระดับคลังด้วยสถิติที่ไม่ใช้เฉลย และแยกการเลือกเอกสารออกจากการ | `corpus_select.py`, `corpus_select_conservative.py` | `corpus_select.json` | 621 | football, geography, insurance, covid-qa, narrative-qa, NitiBench, us_constitution, esg-reports … (+16) | J2s, ME5, J3, Nom15, ME5L | score, first_gap, cos |  |
| 45 | [นอกแผน] O12: ยืนยันกฎที่ล็อกไว้กับโมเดลใหม่ 3 ตัว | `validate_rule.py` | `validate_rule.json` | 567 | football, geography, insurance, covid-qa, narrative-qa, us_constitution, esg-reports, us-presidents … (+13) | MiniLM, J2b, Nom | score, first_gap, cos |  |
| 46 | [นอกแผน] O13: ตัววัดแบบงาน chunking อื่น ครอบคลุมทุกการทดลอง | `metrics_ext.py` | `metrics_ext.json` | 6072 | football, geography, insurance, covid-qa, narrative-qa, NitiBench, us_constitution, esg-reports … (+16) | J2s, ME5, J3, Nom15, ME5L, MiniLM … (+2) | nDCG@10, MRR@10, Hit@1, Hit@3, Hit@5, Hit@10 … (+3) | Hit@1, Complete@10, Recall@5 |
| 47 | [นอกแผน] O14: QESChunker เขียนใหม่ตาม paper — เพดานของการปรับขอบ chunk เทียบกับวิธีของเรา | `qes_chunker.py` | `qes_chunker.json` | 180 |  | J2s, J3 | EvRecall@100, EvRecall@300, Complete@100, Complete@300, sec | EvRecall@300, Complete@300 |
| 48 | [นอกแผน] O15: ใส่วิธีของเราใน pipeline RAG มาตรฐาน — hybrid + reranker + LLM | `std_pipeline_prep.py`, `std_pipeline.py`, `std_pipeline_e2e.py`, `std_pipeline_score.py` | `std_pipeline.json`, `std_pipeline_scores.json` | 1418 | scientists, us_constitution:hard_test_8k, insurance, us_constitution:test_8k, authors, physicists, us_constitution, companies … (+14) |  | nDCG@10, MRR@10, Hit@1, Recall@5, gold_in_top5, unknown … (+1) | nDCG@10, support F1, F1 |
| 49 | [นอกแผน] O15 ต่อ: ให้ reranker เห็นช่วงรอบตัว ±32 token | `std_pipeline.py`, `std_pipeline_prep.py`, `std_pipeline_e2e.py`, `std_pipeline_score.py` | `std_pipeline2.json`, `std_pipeline2_scores.json` | 2550 | scientists, insurance, us_constitution:hard_test_8k, us_constitution:test_8k, physicists, authors, companies, us_constitution … (+14) |  | nDCG@10, MRR@10, Hit@1, Recall@5, frac_trunc, gold_in_top5 … (+2) | nDCG@10, Hit@1, Recall@5 |
| 50 | [นอกแผน] TODO #1: ทำไมคำตอบ covid-qa แย่ลงใน pipeline มาตรฐาน | `covid_drop.py` | `covid_drop.json`, `std_pipeline2.json`, `std_pipeline2_scores.json`, `std_pipeline_scores.json` | 2892 | scientists, insurance, us_constitution:hard_test_8k, us_constitution:test_8k, physicists, authors, companies, us_constitution … (+14) |  | f1_diff, unknown, precision, recall, gold_rank1, gold_pos_mean … (+14) | F1, token F1 |
| 51 | [นอกแผน] TODO #4 / #5 / #6: pipeline มาตรฐานเสียที่ขั้นไหน, วิธีรวมคะแนน reranker แบบอื่น, | `stage_diag.py`, `rerank_fusion.py`, `rerank_long.py` | `rerank_fusion.json`, `rerank_fusion1024.json`, `stage_diag.json` | 2130 | scientists, insurance, us_constitution:hard_test_8k, us_constitution:test_8k, physicists, authors, companies, us_constitution … (+14) |  | Hit@1 | Hit@1, nDCG@10 |
| 52 | [นอกแผน] TODO #8 / #16: คำตอบ LLM บนชุดที่ข้อมูลอยู่ chunk ข้างๆ (squad, insurance) และ co | `e2e_more.py` | `e2e_more_answers_n2.json`, `e2e_more_scores.json`, `e2e_more_scores_n2.json` | 196 | squad, insurance, covid-qa |  | score, unknown, gold_in_top5, support_f1 | F1, support F1, token F1 |
| 53 | [นอกแผน] TODO #7: ยืนยันการรวมคะแนน reranker กับ reranker ตัวที่สอง gte-multilingual-reran | `rerank_confirm.py` | `rerank_confirm.json` | 1718 | scientists, insurance, us_constitution:hard_test_8k, us_constitution:test_8k, physicists, authors, companies, us_constitution … (+14) | bge, gte | nDCG@10, MRR@10, Hit@1, Recall@5 | nDCG@10 |
| 54 | [นอกแผน] TODO #22: ablation ของ dense ใน pipeline มาตรฐาน — naive / z(naive, N2) / N2 ล้วน | `dense_ablation.py` | `dense_ablation.json`, `dense_ablation_cache.json`, `dense_ablation_cand.json` | 9558 | scientists, insurance, us_constitution:hard_test_8k, us_constitution:test_8k, physicists, authors, companies, us_constitution … (+14) |  | nDCG@10, MRR@10, Hit@1, Recall@5 |  |
| 55 | [นอกแผน] TODO #23: ตรวจคำอธิบายของ R54 — BM25 / reranker ที่เห็น chunk เปล่า ทำหน้าที่แทนม | `dense_role.py` | `dense_role.json`, `dense_role_count.json` | 3865 | scientists, insurance, us_constitution:hard_test_8k, us_constitution:test_8k, physicists, authors, companies, us_constitution … (+14) |  | frac_lost, gap, frac_lost_mean | nDCG@10 |
| 56 | [นอกแผน] TODO #24: ยืนยันแบบประหยัด (dense N2 ล้วน) กับ reranker gte — ล็อกก่อนรัน | `dense_confirm_gte.py` | `dense_confirm_gte.json`, `dense_confirm_gte_count.json` | 1872 | scientists, insurance, us_constitution:hard_test_8k, us_constitution:test_8k, physicists, authors, companies, us_constitution … (+14) | gte, bge |  | nDCG@10 |
| 57 | [นอกแผน] TODO #20: คุม pooling — ผลของ N2 เทียบ naive มาจากบริบทหรือจากการเฉลี่ย token คนล | `pool_control.py` | `pool_control.json` | 2362 | football, geography, insurance, covid-qa, narrative-qa, us_constitution, esg-reports, us-presidents … (+16) | J2s, ME5, Nom15, ME5L, J3 | score, cos_min, cos_mean, score_abs, cos_mean_min, score_abs_max |  |
| 58 | [นอกแผน] TODO #28: เวลาตอบต่อคำถามจริง — pipeline มาตรฐาน เทียบวิธีของเรา (ล็อกเกณฑ์ก่อนรั | `latency_bench.py` | `latency_bench.json`, `latency_bench_conn.json` | 623 | scientists, insurance, us_constitution:hard_test_8k, us_constitution:test_8k, physicists, authors, companies, us_constitution … (+14) | bge, gte |  | nDCG@10 |
| 59 | [นอกแผน] TODO #29: ภาพประกอบ — chunk ถูกวางใน embedding space อย่างไร (naive / late / N2) | `embed_viz.py` | `embed_viz.json` | 60 | football, NitiBench |  | cosine, gap, cos_min_vs_cache |  |
| 60 | [นอกแผน] TODO #30: คุมการตัด chunk — รวม chunk หัวข้อ / ว่าง กับเนื้อหา (ล็อกเกณฑ์ก่อนรัน) | `heading_merge.py` | `heading_merge.json` | 290 | football, geography | J3, J2s, ME5 | gold_heading, gold_other | nDCG@10 |
| 61 | [นอกแผน] TODO #31: ช่องว่าง cosine ของ naive ทำนายคลังที่ต้องใช้บริบทได้ไหม (ล็อกเกณฑ์ก่อน | `gap_predictor.py` | `gap_predictor.json` | 1584 | football, geography, insurance, covid-qa, narrative-qa, NitiBench, us_constitution, esg-reports … (+16) | J2s, ME5, J3, Nom15, ME5L, J2b … (+2) | score, first_gap, cos, gap |  |
| 62 | [นอกแผน] TODO #33: ทดสอบเล็ก — ปรับความแรงของบริบทด้วย α บน attention (ล็อกเงื่อนไขหยุดก่อ | `alpha_context.py` | `alpha_context.json` | 69 | football, geography, insurance, covid-qa, narrative-qa, NitiBench |  | cos_a0_naive_mean | nDCG@10, MRR@10 |
| 63 | [นอกแผน] TODO #21 (ขั้น 1): ข้อสรุปยังจริงไหมเมื่อเปลี่ยนวิธีตัด chunk (17 แบบ ไม่ใช้ LLM; | `chunk_robust.py`, `chunk_methods.py` | `chunk_robust.json`, `chunk_robust_covid-qa.json`, `chunk_robust_football.json`, `chunk_robust_geography.json`, `chunk_robust_insurance.json`, `chunk_robust_narrative-qa.json`, `chunk_robust_niti.json` | 3065 | insurance, football, geography, covid-qa, narrative-qa, NitiBench |  | hit50, ndcg_orig | nDCG@10 |
| 64 | [นอกแผน] TODO #21 (ขั้น 3): ใน pipeline BM25 + dense → reranker วิธีของเรายังช่วยไหมเมื่อเ | `chunk_rerank.py` | `chunk_rerank.json` | 2723 | insurance, football, geography, covid-qa, narrative-qa, NitiBench |  | frac_trunc, hit50, frac_trunc_mean, gap_vs_R63 | nDCG@10 |
| 65 | [นอกแผน] TODO #21 (ขั้น 3 ต่อ): บนการตัดอื่น dense ของเรายังจำเป็นไหม และ reranker 1024 to | `chunk_rerank_ext.py` | `chunk_rerank_ext.json` | 2104 | insurance, football, geography, covid-qa, narrative-qa, NitiBench |  | simple_vs_STD_512, simple_vs_STD_1024, frac_long_mean | nDCG@10 |
| 66 | [นอกแผน] TODO #34: จับเวลาโหมดเบา (dense z-max + rerank chunk) จริง (ล็อกเกณฑ์ก่อนรัน) | `latency_light.py` | `latency_light.json` | 263 |  | bge, gte |  |  |
| 67 | [นอกแผน] เทียบกับ SitEmb-v1.5-Qwen3 (4-bit) บน ConTEB 5 ชุด + NitiBench | `sitemb_eval.py` | `sitemb_eval_c1536.json` | 124 | insurance, geography, narrative-qa, covid-qa, football, NitiBench |  | seconds, sec_per_chunk | nDCG@10, MRR@10 |
| 68 | [นอกแผน] ทำซ้ำและเทียบ clean implementation ของ *Evidence Fragmentation* | `frag_repro.py` | `fragmentation_repro.json` | 498 | football, geography, insurance, covid-qa, narrative-qa, NitiBench | jina3 | complete_to_recall_ratio_c1024_B2048 | nDCG@10, MRR@10 |
| 69 | [นอกแผน] ทำซ้ำและเทียบ clean implementation ของ *Beyond the Final Embedding* | `beyondfinal_eval.py` | `beyondfinal_repro.json` | 403 | esg-reports, covid-qa, esg_reports, football, geography, insurance, narrative-qa, NitiBench | qwen8b, jina3 | Recall@10, NDCG@10, MRR@10 | MRR@10, nDCG@10, Recall@10 |
| 70 | [นอกแผน] ทดสอบผสาน `N2 (head 128 + ±32)` กับ *Beyond Final Embedding* แบบ 2 ท่า | `n2_beyondfinal.py` | `n2_beyondfinal.json` | 407 | football, geography, insurance, covid-qa, narrative-qa, NitiBench |  |  | MRR@10, nDCG@10 |
| 71 | [นอกแผน] ทดสอบ 3 วิธีอัปเกรด `z(n, N2)`: `Sub-Chunk N2`, `Auto-Gate`, และ `Pruned SQ4` | `n2_upgrades.py` | `n2_upgrades.json` | 487 | football, geography, insurance, covid-qa, narrative-qa, NitiBench |  |  | nDCG@10, MRR@10 |
| 72 | [นอกแผน] ทดลองเร่งความเร็ว `Auto-Gate Stage-2` อย่างเป็นระบบทั้ง 5 วิธี | `autogate_fast.py` | `autogate_fast.json` | 529 | football, geography, insurance, covid-qa, narrative-qa, NitiBench |  | acc | nDCG@10, MRR@10 |
| P | ทำซ้ำ Table 1 ของ paper late chunking (`../paper_repro`) | `run_all.py` | `table1.json` | 12 |  | J2s, J2b |  | nDCG@10 |

## ไฟล์ผลที่ยังไม่ผูกกับหัวข้อ

- ไม่มี

## ไฟล์ที่ไม่ได้แตกเป็นตาราง (ข้อมูลดิบ)

- `*_answers.json` คำตอบของ LLM ต่อคำถาม, `*_top5.json` ลำดับ chunk ที่ส่งให้ LLM, `e2e_review.md` การตรวจคำตอบด้วยมือ
- `results/emb_cache/` embedding / คะแนน reranker (gitignore, สร้างใหม่ได้)
