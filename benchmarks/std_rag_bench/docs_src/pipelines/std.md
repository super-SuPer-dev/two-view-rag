<!--meta
name: STD: hybrid + reranker
group: 3. pipeline RAG มาตรฐาน
order: 22
stages: query → BM25 ‖ dense → RRF top-50 → cross-encoder reranker → top-5 → LLM
needs: ไม่ train, LLM เป็นผู้ตอบ
our_R: 48
paper: 
-->
## ทำอะไร
pipeline ที่ใช้กันจริง: hybrid หา 50 ตัว แล้ว cross-encoder (bge-reranker-v2-m3) เรียงใหม่ ส่ง 5 ตัวแรกให้ LLM

## ข้อดี
- แม่นกว่า dense อย่างเดียวบนชุดส่วนใหญ่

## ข้อเสีย
- ทั้ง BM25 และ reranker เห็นแค่ข้อความของ chunk จึงไม่แก้ปัญหา chunk ขาดบริบท

## ใช้เมื่อ
ฐานของระบบ RAG ทั่วไป — แล้วเติมวิธีของเราที่ dense และ reranker

## ผลของเรา
- ค่าเฉลี่ย {{v std_pipeline.json :: * | count d}} ชุด nDCG@10 {{v std_pipeline.json :: * :: STD :: nDCG@10 | mean .1f}}
- football: STD {{v std_pipeline.json :: A|football :: STD :: nDCG@10 | .1f}} vs dense z-max อย่างเดียว {{v std_pipeline.json :: A|football :: D-z :: nDCG@10 | .1f}}
