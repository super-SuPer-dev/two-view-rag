"""เทียบกับ SOTA ที่ train มา: InSeNT (Conti et al., EMNLP 2025; illuin-conteb/modernbert-large-insent)
บนข้อมูลชุดเดียวกับที่เราใช้ (ConTEB 5 ชุด + NitiBench) ด้วยตัววัดเดียวกัน

วิธีใช้โมเดลทำตามโค้ดของผู้เขียน (contextual_embeddings/models/long_context_model.py):
  เอกสาร = "search_document: " + "[SEP]".join(chunks) → forward ครั้งเดียว → mean-pool token ระหว่าง [SEP] (ไม่รวม [SEP])
  query  = "search_query: " + q; normalize ทั้งคู่
  เอกสารยาวเกิน 8,192 token: แบ่งเป็นกลุ่ม chunk ติดกันที่พอดี โดยซ้อน 10 chunk แล้วเก็บ embedding ครั้งแรกที่เจอ
  (ผู้เขียนมีฟังก์ชันนี้ในโค้ดแต่ API หลักไม่เรียก; ConTEB ส่วนใหญ่ไม่ยาวเกิน)
เพิ่ม: InSeNT-naive (chunk เดี่ยว) และ z-max(InSeNT-naive, InSeNT-late) แบบสุ่ม 1,000 เหมือน REPORT 4.3
ไม่ใช่การ train ของเรา: ใช้โมเดลที่ผู้เขียนปล่อยมาเป็นตัวเทียบเท่านั้น

ใช้: uv run python exp/05_rule_extend/insent_eval.py   (venv ของโฟลเดอร์นี้: transformers 5 รองรับ ModernBERT)
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/05_rule_extend/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
DATA, RES = HERE / "data", HERE / "results"
DEV = "cuda"
MAXLEN, OVERLAP, MAXQ = 8192, 10, 3000
# ตัวเลือก (ค่าเริ่มต้นตาม eval_conteb.py ของผู้เขียน: ไม่ใส่ prefix, --extend-context = ไม่ตัดเอกสารยาว)
#   python exp/05_rule_extend/insent_eval.py [prefix=0|1] [extend=0|1] [sets=football,insurance,...]
ARGS = dict(a.split("=", 1) for a in sys.argv[1:])
PREFIX, EXTEND = ARGS.get("prefix", "0") == "1", ARGS.get("extend", "1") == "1"
SETS = ARGS.get("sets", "football,geography,insurance,covid-qa,narrative-qa,niti").split(",")
if EXTEND:
    MAXLEN = 10 ** 9
torch.cuda.set_per_process_memory_fraction(0.85)
T0 = time.time()

st = SentenceTransformer("illuin-conteb/modernbert-large-insent", device=DEV,
                         model_kwargs={"torch_dtype": getattr(torch, ARGS.get("dtype", "bfloat16")), "attn_implementation": ARGS.get("attn", "sdpa")},
                         config_kwargs={"reference_compile": False})  # transformers 4.48: ปิด torch.compile (ไม่มี triton บน Windows)
tok, model = st.tokenizer, st[0].auto_model.eval()
SEP = tok.sep_token_id
# มี prefix: ตัด [CLS] + prefix ออกก่อน pool; ไม่มี prefix: chunk แรกรวม [CLS] (ตามโค้ดผู้เขียน)
N_PRE = len(tok("search_document:", add_special_tokens=True)["input_ids"]) - 1 if PREFIX else 0
QP, DP = ("search_query: ", "search_document: ") if PREFIX else (None, None)


@torch.no_grad()
def late_doc(chunks):
    ids = tok((DP or "") + tok.sep_token.join(chunks), add_special_tokens=True)["input_ids"]
    x = torch.tensor([ids], device=DEV)
    h = model(input_ids=x, attention_mask=torch.ones_like(x)).last_hidden_state[0].float()
    seps = [i for i, t in enumerate(ids) if t == SEP]
    assert len(seps) == len(chunks), (len(seps), len(chunks))
    starts = [N_PRE] + [s + 1 for s in seps[:-1]]
    return F.normalize(torch.stack([h[a:max(b, a + 1)].mean(0) for a, b in zip(starts, seps)]), dim=-1).cpu()


def late_long(chunks):
    lens = [len(tok(c, add_special_tokens=False)["input_ids"]) + 1 for c in chunks]
    if sum(lens) + N_PRE + 2 <= MAXLEN:
        return late_doc(chunks)
    budget = MAXLEN - N_PRE - 8
    chunks = [c if l <= budget else tok.decode(tok(c, add_special_tokens=False)["input_ids"][:budget - 1]) for c, l in zip(chunks, lens)]
    lens = [min(l, budget) for l in lens]
    out, i = [None] * len(chunks), 0
    while i < len(chunks):
        j, tot = i, 0
        while j < len(chunks) and tot + lens[j] <= budget:
            tot += lens[j]; j += 1
        E = late_doc(chunks[i:j])
        for k in range(i, j):
            if out[k] is None:
                out[k] = E[k - i]
        if j >= len(chunks):
            break
        i = max(i + 1, j - OVERLAP)
    return torch.stack(out)


def zmax_sampled(Sn, S2, K=1000, pool_n=100, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randperm(Sn.shape[1], generator=g)[:min(K, Sn.shape[1])].to(Sn.device)
    norm = lambda S: (S - S[:, idx].mean(1, keepdim=True)) / (S[:, idx].std(1, keepdim=True) + 1e-9)
    n = min(pool_n, Sn.shape[1])
    pool = torch.zeros_like(Sn, dtype=torch.bool)
    pool.scatter_(1, Sn.topk(n, dim=1).indices, True); pool.scatter_(1, S2.topk(n, dim=1).indices, True)
    return torch.where(pool, torch.maximum(norm(Sn), norm(S2)), torch.full_like(Sn, -1e9))


def load(name):
    """คืน docs (list ของ list chunk), labels (ต่อ chunk), queries, gold (list ต่อ query)"""
    if name == "niti":
        N = json.loads((DATA / "niti_chunk.json").read_text(encoding="utf-8"))
        docs = [[s["text"] for s in law["sections"]] for law in N["laws"]]
        labels = [s["idx"] for law in N["laws"] for s in law["sections"]]
        return docs, labels, [q["q"] for q in N["questions"]], [set(q["gold"]) for q in N["questions"]]
    D = json.loads((DATA / "conteb.json").read_text(encoding="utf-8"))[name]
    by: dict[str, list] = {}
    for r in D["docs"]:
        d, c = r["chunk_id"].rsplit("_", 1)
        by.setdefault(d, []).append((int(c), r["chunk_id"], r["chunk"]))
    docs, labels = [], []
    for items in by.values():
        items.sort()
        docs.append([ch for _, _, ch in items]); labels += [cid for _, cid, _ in items]
    qs = D["queries"]
    if len(qs) > MAXQ:  # เหมือน conteb_eval.build
        idx = np.random.default_rng(0).choice(len(qs), MAXQ, replace=False)
        qs = [qs[i] for i in sorted(idx)]
    return docs, labels, [q["query"] for q in qs], [{q["chunk_id"]} for q in qs]


if __name__ == "__main__":
    R = {}
    print(f"(×100: ConTEB nDCG@10, NitiBench MRR@10)  prefix={PREFIX} extend={EXTEND}")
    out_f = RES / f"insent_eval_p{int(PREFIX)}_e{int(EXTEND)}.json"
    for name in SETS:
        t0 = time.time()
        docs, labels, qtext, gold = load(name)
        labels = np.array(labels)
        Q = st.encode(qtext, prompt=QP, normalize_embeddings=True, convert_to_tensor=True, batch_size=64).float()
        En = st.encode([c for d in docs for c in d], prompt=DP, normalize_embeddings=True,
                       convert_to_tensor=True, batch_size=16).float()
        El = torch.cat([late_long(d) for d in docs]).to(DEV)
        assert El.shape[0] == En.shape[0] == len(labels)
        Sn, Sl = Q @ En.T, Q @ El.T
        niti = name == "niti"
        row = {}
        for k, S in (("InSeNT-naive", Sn), ("InSeNT-late", Sl), ("z-max", zmax_sampled(Sn, Sl))):
            top = S.topk(10, dim=1).indices.cpu().numpy()
            row[k] = round(100 * float(np.mean([next(((1 / (i + 1)) if niti else (1 / math.log2(i + 2))
                                                      for i, x in enumerate(labels[r]) if x in g), 0.0)
                                                for r, g in zip(top, gold)])), 2)
        R[name] = row
        print(f"  {name:13s} " + " | ".join(f"{k} {v:5.1f}" for k, v in row.items()) + f"  [{time.time() - t0:.0f}s]", flush=True)
        out_f.write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
        torch.cuda.empty_cache()
    print(f"รวม {time.time() - T0:.0f}s")
