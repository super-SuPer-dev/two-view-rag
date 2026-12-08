<!--meta
name: hybrid (BM25 + dense, RRF)
group: 3. pipeline RAG มาตรฐาน
order: 21
stages: query → BM25 ‖ dense → RRF → top-k
needs: ไม่ train, ไม่ใช้ LLM
our_R: 1, 2
paper: 
-->
## ทำอะไร
รวมอันดับจาก BM25 และ dense ด้วย Reciprocal Rank Fusion

## ข้อดี
- ทนกว่าตัวเดียว: ได้ทั้งคำตรงและความหมาย

## ข้อเสีย
- ถ้าตัวหนึ่งอ่อนมาก RRF ดึงผลรวมลง

## ใช้เมื่อ
ขั้นแรกของ pipeline มาตรฐาน ก่อน reranker

## ผลของเรา
- Qasper Recall@5 {{v qasper.json :: rows :: method=Hybrid (BM25+BGE-M3, RRF) :: Recall@5 | .3f}} (BGE-M3 อย่างเดียว {{v qasper.json :: rows :: method=BGE-M3 :: Recall@5 | .3f}})
- NitiBench MRR@10 {{v nitibench.json :: rows :: method=Hybrid (BM25+BGE-M3, RRF) :: MRR@10 | .3f}} (BGE-M3 อย่างเดียว {{v nitibench.json :: rows :: method=BGE-M3 :: MRR@10 | .3f}})
