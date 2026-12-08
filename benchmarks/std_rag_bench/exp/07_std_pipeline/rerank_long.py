"""[นอกแผน] TODO #6: reranker ตัดท้ายที่ 512 token — ให้คะแนนใหม่ที่ max_length 1024 เฉพาะคู่ที่ยาวเกิน 512 [R49]

bge-reranker-v2-m3 เป็น xlm-roberta ที่ max_position_embeddings 8,194 (config) จึงรับ 1,024 ได้
อ่านคะแนนเดิม emb_cache/stdpipe_rr_<tag>.pkl (key = (ลำดับคำถาม, ลำดับ chunk, ชนิดข้อความ)), สร้างข้อความเดิมจาก key,
นับความยาวคู่ (query, passage) ด้วย tokenizer ของ reranker; คู่ที่ยาวเกิน 512 ให้คะแนนใหม่ที่ 1,024 (คู่อื่นคะแนนเดิม เพราะไม่ถูกตัดอยู่แล้ว)
→ emb_cache/stdpipe_rr1024_<tag>.pkl; แล้วรัน rerank_fusion.py 1024 เพื่อเทียบ

ใช้: .venv/Scripts/python.exe exp/07_std_pipeline/rerank_long.py
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/07_std_pipeline/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import pickle
import sys
import time
from pathlib import Path

import torch
from sentence_transformers import CrossEncoder

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
CACHE = HERE / "results" / "emb_cache"
MAXLEN = 1024


def text_of(obj, c, k):
    if k == "c":
        return obj["chunks"][c]
    if k == "h":
        return obj["prefix"][c] + "\n" + obj["chunks"][c]
    return obj[k][c]


def main():
    T0 = time.time()
    m = CrossEncoder("BAAI/bge-reranker-v2-m3", max_length=MAXLEN, device="cuda", model_kwargs={"torch_dtype": torch.float16})
    files = [f for f in sorted(CACHE.glob("stdpipe_*.pkl"), key=lambda p: p.stat().st_size) if not f.stem.startswith("stdpipe_rr")]
    for f in files:
        tag = f.stem[len("stdpipe_"):]
        out_f = CACHE / f"stdpipe_rr{MAXLEN}_{tag}.pkl"
        if out_f.exists():
            continue
        t0 = time.time()
        obj = pickle.loads(f.read_bytes())
        rr = pickle.loads((CACHE / f"stdpipe_rr_{tag}.pkl").read_bytes())
        keys = list(rr)
        pairs = [(obj["qtexts"][qi], text_of(obj, c, k)) for qi, c, k in keys]
        long_idx = []
        for b in range(0, len(pairs), 8192):
            L = m.tokenizer([q for q, _ in pairs[b:b + 8192]], [p for _, p in pairs[b:b + 8192]], truncation=False)["input_ids"]
            long_idx += [b + i for i, x in enumerate(L) if len(x) > 512]
        new = dict(rr)
        if long_idx:
            long_idx.sort(key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
            s = m.predict([pairs[i] for i in long_idx], batch_size=16, show_progress_bar=False)
            for i, v in zip(long_idx, s):
                new[keys[i]] = float(v)
        out_f.write_bytes(pickle.dumps(new))
        print(f"  {obj['grp']}|{obj['name']:30s} คู่ทั้งหมด {len(keys):7d}, ยาวเกิน 512: {len(long_idx):6d} ({100 * len(long_idx) / len(keys):4.1f}%)"
              f"  [{time.time() - t0:.0f}s]", flush=True)
    print(f"รวม {time.time() - T0:.0f}s")


if __name__ == "__main__":
    main()
