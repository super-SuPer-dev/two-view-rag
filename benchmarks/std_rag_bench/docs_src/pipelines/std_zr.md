<!--meta
name: STD + ours + zR
group: 3. pipeline RAG มาตรฐาน
order: 23
stages: query → BM25 ‖ dense z(naive, N2) → RRF top-50 → reranker(chunk) ‖ reranker(หัว + chunk) → z-max → top-5
needs: ไม่ train, LLM เป็นผู้ตอบ
our_R: 48
paper: 
-->
## ทำอะไร
ใส่หลักเดียวกันสองจุด: dense เป็น z(naive, N2) และ reranker ให้คะแนนทั้งแบบ chunk อย่างเดียวกับแบบหัว + chunk แล้วรวมด้วย z-max

## ข้อดี
- ดีขึ้นอย่างมีนัยสำคัญบนชุดส่วนใหญ่ ไม่มีค่าที่ต้องปรับ

## ข้อเสีย
- ออกแบบหลังเห็นผลรอบแรก; reranker ทำงานสองรอบ
- insurance (ข้อมูลอยู่ chunk ข้างๆ) ยังพัง

## ใช้เมื่อ
มี reranker อยู่แล้ว และข้อมูลไม่มีกรณี chunk ข้างๆ

## ผลของเรา
- nDCG@10 เฉลี่ย {{v std_pipeline.json :: * :: STD :: nDCG@10 | mean .1f}} → {{v std_pipeline.json :: * :: STD+ours+zR :: nDCG@10 | mean .1f}}; ดีขึ้นมีนัยสำคัญ {{calc count([c for c in [std_pipeline.json :: * :: STD+ours+zR − STD] if c[1] > 0]) | d}} / แย่ลง {{calc count([c for c in [std_pipeline.json :: * :: STD+ours+zR − STD] if c[2] < 0]) | d}} ชุด
