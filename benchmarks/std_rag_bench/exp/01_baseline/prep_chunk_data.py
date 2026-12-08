"""แปลง Qasper / NitiBench จาก parquet เป็น JSON สำหรับ chunking_bench.py

(chunking_bench.py รันใน venv ของ paper_repro ที่มีโค้ด late chunking กับ jina-embeddings-v3 อยู่แล้ว
 แต่ venv นั้นอ่าน parquet ไม่ได้ เพราะ pyarrow ต้องใช้ numpy 2 ส่วน transformers 4.43 ต้องใช้ numpy 1)

ใช้: uv run python exp/01_baseline/prep_chunk_data.py
"""
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/01_baseline/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]
import json
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data"

# ---------------- Qasper ----------------
df = pd.read_parquet(DATA / "qasper_test.parquet")
papers, qs = [], []
for _, r in df.iterrows():
    paras = []
    for sname, plist in zip(r["full_text"]["section_name"], r["full_text"]["paragraphs"]):
        for p in plist:
            p = (p or "").strip()
            if p:
                paras.append({"text": p, "section": (sname or "").strip(),
                              "top": (sname or "").split(":::")[0].strip()})
    pid = len(papers)
    papers.append({"id": r["id"], "title": r["title"], "paras": paras})
    index = {}
    for i, p in enumerate(paras):
        index.setdefault(p["text"], i)
    qas = r["qas"]
    for qi, q in enumerate(qas["question"]):
        for a in qas["answers"][qi]["answer"]:  # annotator คนแรกที่ตอบได้และ evidence ตรงกับ paragraph
            if a["unanswerable"]:
                continue
            ev = sorted({index[e.strip()] for e in a["evidence"] if e.strip() in index})
            if ev:
                qs.append({"q": q.strip(), "pid": pid, "gold": ev,
                           "n_sec": len({paras[g]["top"] for g in ev})})
                break
(DATA / "qasper_chunk.json").write_text(json.dumps({"papers": papers, "questions": qs}, ensure_ascii=False),
                                        encoding="utf-8")
print(f"qasper: {len(papers)} papers, {len(qs)} questions")

# ---------------- NitiBench ----------------
st = pd.read_parquet(DATA / "nitibench_statute.parquet")
laws: dict[str, list] = {}
for i, r in enumerate(st.itertuples()):
    laws.setdefault(r.law_name.strip(), []).append({"idx": i, "num": str(r.section_num), "text": r.section_content})
key = {(r.law_name.strip(), str(r.section_num).strip()): i for i, r in enumerate(st.itertuples())}
nq = []
for r in pd.read_parquet(DATA / "nitibench_ccl.parquet").itertuples():
    g = [key.get((l["law_name"].strip(), str(l["section_num"]).strip())) for l in r.relevant_laws]
    g = [x for x in g if x is not None]
    if g:
        nq.append({"q": r.question, "gold": g})
docs = [{"law": k, "sections": v} for k, v in laws.items()]
(DATA / "niti_chunk.json").write_text(json.dumps({"laws": docs, "questions": nq, "n_sections": len(st)},
                                                 ensure_ascii=False), encoding="utf-8")
print(f"niti: {len(docs)} laws, {len(st)} sections, {len(nq)} questions")
