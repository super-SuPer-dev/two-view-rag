## บทคัดย่อ

**สองมุมมองของ chunk: เติมบริบทแบบจำกัดให้ระบบ RAG โดยไม่ใช้ LLM และไม่ fine-tune**

ระบบ Retrieval-Augmented Generation (RAG) ค้นข้อมูลทีละ chunk แต่ chunk ที่ตัดออกมาอาจขาดข้อมูลที่บอกว่ากำลังพูดถึงอะไร Late chunking เติมบริบทด้วยการอ่านทั้งเอกสาร ซึ่งช่วยเมื่อ chunk ขาดข้อมูล (ConTEB football: nDCG@10 จาก 26.0 เป็น 53.6) แต่ทำร้ายหนักเมื่อ chunk ครบในตัว (NitiBench: MRR@10 จาก 0.688 เหลือ 0.291) งานนี้เสนอให้ระบบดูแต่ละ chunk สองแบบ คือ chunk เปล่า และ chunk ที่เห็นบริบทจำกัด (หัวเอกสารกับข้อความรอบข้างด้านละ 32 token) แล้วรวมคะแนนทั้งตอนค้นด้วย embedding และตอน rerank บน 22 ชุดข้อมูล วิธีนี้ได้ nDCG@10 สูงกว่า pipeline มาตรฐาน (BM25, embedding และ reranker) เฉลี่ย 8.9 และ 10.9 จุดบน reranker สองตัว เมื่อเปลี่ยนวิธีตัด chunk เป็น 17 แบบบน 6 ชุด ระบบผ่านเกณฑ์ความทนในการดึงข้อความทุกแบบเมื่อ reranker รับข้อความได้ 1024 token ในชุดประกันภัยที่ข้อมูลอยู่ท่อนข้างเคียง เมื่อส่งบริบทให้ LLM เหมือนกันทั้งสองระบบ การค้นด้วยวิธีนี้เพิ่มสัดส่วนคำตอบตัวเลขที่ถูกจาก 19% เป็น 99% แต่อีกสองชุดที่วัดคำตอบไม่ต่างอย่างมีนัยสำคัญ ต้นทุนคือเก็บ embedding สองชุด และเวลาตอบต่อคำถามเพิ่ม 17% เมื่อส่ง chunk เปล่าให้ LLM (ไม่ผ่านเกณฑ์ที่ตั้งไว้ว่าต่ำกว่า 10%) และ 74% เมื่อส่งบริบทด้วย สำหรับระบบที่ต้องการความเร็ว มีโหมดเบาที่ใช้บริบทเฉพาะตอนค้น ซึ่งวัดแล้วเวลาตอบแทบไม่เพิ่ม (ช่วงค้นเพิ่ม 0.3 ms ที่มัธยฐาน) แต่ได้คะแนนเพิ่มเฉลี่ยเพียง 0.8 และ 1.0 จุด ผลทั้งหมดยังต้องยืนยันบนชุดข้อมูลใหม่

**คำสำคัญ:** Retrieval-Augmented Generation, late chunking, contextual embedding, document chunking, reranking

---

## Abstract

**Two Views of a Chunk: Bounded Context for RAG without LLMs or Fine-Tuning**

Retrieval-Augmented Generation (RAG) retrieves individual chunks, yet a chunk may lack the information that identifies what it is about. Late chunking adds context by encoding the whole document. This helps when chunks are incomplete (ConTEB football: nDCG@10 from 26.0 to 53.6) but severely hurts when they are self-contained (NitiBench: MRR@10 from 0.688 to 0.291). We propose viewing every chunk in two ways, on its own and with bounded context (the document head and 32 tokens on each side), and combining the scores both at embedding retrieval and at reranking. Over 22 datasets, this raises nDCG@10 over a standard pipeline (BM25, dense retrieval and a reranker) by 8.9 and 10.9 points on average with two rerankers. Across 17 chunking configurations on six datasets, the system meets our retrieval robustness criterion in every case when the reranker accepts 1024 tokens. On an insurance dataset where the missing information sits in a neighbouring passage, when both systems send the added context to the LLM, our retrieval raises the share of correct numeric answers from 19% to 99%, whereas the other two answer-quality datasets show no significant difference. The costs are a second set of embeddings and a longer per-question response time: 17% when plain chunks are sent to the LLM, which misses our pre-set limit of 10%, and 74% when the context is sent as well. For latency-sensitive use, a light mode applies the context at retrieval only; its measured response time is practically unchanged (a median of 0.3 ms more before the LLM), but it gains only 0.8 and 1.0 points on average. All findings still require confirmation on new datasets.

**Keywords:** Retrieval-Augmented Generation, late chunking, contextual embedding, document chunking, reranking
