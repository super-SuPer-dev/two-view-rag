<!-- สร้างอัตโนมัติด้วย docs.py build จาก docs_src/ + results/*.json — อย่าแก้ไฟล์นี้ตรงๆ (แก้ที่ docs_src/) -->
# exp/: สคริปต์การทดลอง แยกตามช่วงงาน

รันจาก `std_rag_bench/`: `.venv/Scripts/python.exe exp/<กลุ่ม>/<สคริปต์>.py` (venv ที่ใช้ดู docstring ของสคริปต์)
สคริปต์ import กันข้ามกลุ่มได้ (ส่วนหัวของทุกสคริปต์เพิ่ม `exp/*` และ `tools/` ใน sys.path); ผลเขียนที่ `results/`, log ที่ `logs/`

## 01_baseline: baseline มาตรฐาน + late chunking เบื้องต้น (Qasper, NitiBench)

| สคริปต์ | หัวข้อใน RESULTS.md |
|---|---|
| `beir_interp.py` | R6 |
| `chunking_bench.py` | R3 |
| `diag_late_niti.py` | R4 |
| `diag_late_niti_models.py` | R5 |
| `diag_late_qasper.py` | R5 |
| `improve_late_quick.py` | R6 |
| `late_quick2.py` | R7 |
| `local_window.py` | R9 |
| `prep_chunk_data.py` | R3 |
| `run_bench.py` | R1, R2 |
| `size_sweep.py` | R8 |

## 02_late_window: หน้าต่าง / ขอบเขตของ late chunking

| สคริปต์ | หัวข้อใน RESULTS.md |
|---|---|
| `adaptive_margin.py` | R11 |
| `boundary.py` | R17 |
| `bounded_late.py` | R12 |
| `content_pool.py` | R15 |
| `controls.py` | R14 |
| `length_breakdown.py` | R13 |
| `margin_test.py` | R10 |
| `path_b.py` | R16 |

## 03_conteb_fusion: ConTEB + รวมคะแนน naive / late (z-max)

| สคริปต์ | หัวข้อใน RESULTS.md |
|---|---|
| `conteb_eval.py` | R18 |
| `fusion.py` | R20 |
| `fusion2.py` | R21 |
| `fusion3.py` | R22 |
| `fusion_topn.py` | R23 |
| `head_local.py` | R19 |
| `heldout.py` | R24 |
| `heldout2.py` | R25 |

## 04_e2e: คำตอบ LLM ครบวงจร

| สคริปต์ | หัวข้อใน RESULTS.md |
|---|---|
| `e2e_big.py` | R37 |
| `e2e_big_score.py` | R37 |
| `e2e_more.py` | R52 |
| `e2e_rag.py` | R26 |
| `e2e_score.py` | R26 |

## 05_rule_extend: ขยายกฎ: held-out, กลุ่ม D, CRAwLeR, โมเดลอื่น

| สคริปต์ | หัวข้อใน RESULTS.md |
|---|---|
| `autogate_fast.py` | R72 |
| `beyondfinal_eval.py` | R69 |
| `crawler_eval.py` | R35 |
| `diag_zmax.py` | R31 |
| `fusion_route.py` | R31 |
| `groupD.py` | R34 |
| `head_rule.py` | R32 |
| `head_rule_check.py` | R32 |
| `insent_eval.py` | R28 |
| `n2_beyondfinal.py` | R70 |
| `n2_upgrades.py` | R71 |
| `neighbour_test.py` | R29 |
| `prefix_baseline.py` | R27 |
| `sitemb_eval.py` | R67 |
| `strong_models.py` | R36 |
| `threeway.py` | R33 |
| `zpool.py` | R30 |

## 06_analysis: วิเคราะห์: บริบทเฉพาะที่, ต้นทุน, attention, เลือกคลัง, ยืนยันกฎ

| สคริปต์ | หัวข้อใน RESULTS.md |
|---|---|
| `alpha_context.py` | R62 |
| `attn_ctx.py` | R43 |
| `big_j3.py` | R41 |
| `corpus_select.py` | R44 |
| `corpus_select_conservative.py` | R44 |
| `cost_bench.py` | R40 |
| `embed_viz.py` | R59 |
| `embed_viz3d.py` | ใช้ร่วม (import) |
| `frag_repro.py` | R68 |
| `gap_predictor.py` | R61 |
| `heading_merge.py` | R60 |
| `local_ctx.py` | R38 |
| `metrics_ext.py` | R46 |
| `name_mask.py` | R42 |
| `pool_control.py` | R57 |
| `qes_chunker.py` | R47 |
| `validate_rule.py` | R45 |
| `zmax_sens.py` | R39 |

## 07_std_pipeline: pipeline RAG มาตรฐาน (BM25 + dense → RRF → reranker)

| สคริปต์ | หัวข้อใน RESULTS.md |
|---|---|
| `covid_drop.py` | R50 |
| `dense_ablation.py` | R54 |
| `dense_confirm_gte.py` | R56 |
| `dense_role.py` | R55 |
| `latency_bench.py` | R58 |
| `latency_light.py` | R66 |
| `rerank_confirm.py` | R53 |
| `rerank_fusion.py` | R51 |
| `rerank_long.py` | R51 |
| `stage_diag.py` | R51 |
| `std_pipeline.py` | R48, R49 |
| `std_pipeline_e2e.py` | R48, R49 |
| `std_pipeline_prep.py` | R48, R49 |
| `std_pipeline_score.py` | R48, R49 |

## 08_chunking: ความทนของข้อสรุปต่อวิธีตัด chunk

| สคริปต์ | หัวข้อใน RESULTS.md |
|---|---|
| `chunk_methods.py` | R63 |
| `chunk_rerank.py` | R64 |
| `chunk_rerank_ext.py` | R65 |
| `chunk_robust.py` | R63 |
