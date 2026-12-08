"""ส่วนที่ใช้ร่วมกันของ [G3 dense_bgem3] กับ [G3 fresh_data] (ทั้งสองล็อกก่อนรัน)

  M3Encoder      BAAI/bge-m3 (MIT): ข้อความ → [CLS] (วิธีใช้มาตรฐานของ bge-m3);
                 ลำดับ HL-Pool (สร้างด้วย build_hl_pool_sequence ของไลบรารีเดียวกับ jina-v3) → ทั้ง [CLS] และค่าเฉลี่ยของ token ของ chunk
  dense_lists    dense top-100 ต่อคำถาม: มุมมองเดียว = คะแนนตรงๆ, สองมุมมอง = z-max แบบเดียวกับ [G3 std_pipeline_prep] (threeway.zmax_k)
  RERANKERS      ตั้งเหมือน [G3 std_pipeline, rerank_confirm]: CrossEncoder fp16, max_length 512, batch 64
  score_missing  ให้คะแนนเฉพาะคู่ (คำถาม, chunk, ชนิดข้อความ) ที่ยังไม่มีใน cache; บันทึกทุก 4,096 คู่ (ทำต่อจากที่ค้างได้)
  run_config     จัดลำดับผู้สมัคร 50 ตัวด้วยคะแนน reranker แบบเดียว / z-sum ของสองแบบ แล้วคืนตัววัดต่อคำถาม
"""
from __future__ import annotations

import bisect
import pickle
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
try:
    import two_view_rag  # noqa: F401
except ImportError:  # env jina ไม่ได้ติดตั้งไลบรารี: ใช้จาก src/ ของ repo นี้
    sys.path.insert(0, str(REPO / "src"))

M3 = "BAAI/bge-m3"
RERANKERS = {"bge": "BAAI/bge-reranker-v2-m3", "gte": "Alibaba-NLP/gte-multilingual-reranker-base"}
HEAD, MARGIN, TOPN, RERANK_N = 128, 32, 100, 50


def load(p: Path, default):
    return pickle.loads(p.read_bytes()) if p.exists() else default


def tok_span(st, en, a, b):
    """token แรก / หลังตัวสุดท้ายที่ทับช่วงตัวอักษร [a, b) — ผลเท่ากับ two_view_rag.encoder._char_span_to_token_span แต่ใช้ bisect"""
    i = bisect.bisect_right(en, a)
    j = bisect.bisect_left(st, b) - 1
    return (i, j + 1) if i <= j else (0, 1)


class M3Encoder:
    def __init__(self, device="cuda"):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch, self.device = torch, device
        self.tok = AutoTokenizer.from_pretrained(M3)
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(M3, torch_dtype=dtype).to(device).eval()
        self.revision = getattr(self.model.config, "_commit_hash", None)

    def _run(self, seqs, spans, budget=32768, max_batch=128):
        """คืน ([CLS], ค่าเฉลี่ยของ token ใน spans) ที่ normalize แล้ว เรียงตามลำดับที่ส่งเข้า"""
        torch, F = self.torch, self.torch.nn.functional
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        dim = self.model.config.hidden_size
        cls, mean = np.zeros((len(seqs), dim), np.float32), np.zeros((len(seqs), dim), np.float32)
        pad, i = self.tok.pad_token_id, 0
        while i < len(order):
            j = i + 1
            while j < len(order) and j - i < max_batch and (j - i + 1) * len(seqs[order[j]]) <= budget:
                j += 1
            idx = order[i:j]
            ml = len(seqs[idx[-1]])
            ids = torch.full((len(idx), ml), pad, dtype=torch.long)
            att = torch.zeros((len(idx), ml), dtype=torch.long)
            pm = torch.zeros((len(idx), ml), dtype=torch.float32)
            for r, k in enumerate(idx):
                ids[r, :len(seqs[k])] = torch.tensor(seqs[k], dtype=torch.long)
                att[r, :len(seqs[k])] = 1
                pm[r, spans[k][0]:spans[k][1]] = 1
            with torch.no_grad():
                h = self.model(input_ids=ids.to(self.device), attention_mask=att.to(self.device))[0].float()
            pm = pm.to(self.device)
            mu = (h * pm[..., None]).sum(1) / pm.sum(1, keepdim=True).clamp(min=1)
            cls[idx] = F.normalize(h[:, 0], dim=-1).cpu().numpy()
            mean[idx] = F.normalize(mu, dim=-1).cpu().numpy()
            i = j
        return cls, mean

    def encode_texts(self, texts, max_length=8192):
        """embedding มาตรฐานของ bge-m3 (dense = [CLS] ที่ normalize แล้ว)"""
        ids = self.tok(list(texts), truncation=True, max_length=max_length)["input_ids"]
        return self._run(ids, [(0, len(s)) for s in ids])[0]

    def encode_hl(self, docs, spans_per_doc, head=HEAD, margin=MARGIN, max_length=8192):
        """ลำดับ HL-Pool ของทุก chunk (ตามลำดับ chunk) → (HL-CLS, HL-mean)"""
        from two_view_rag.context import build_hl_pool_sequence
        seqs, pools = [], []
        cls_id, sep_id = self.tok.cls_token_id, self.tok.sep_token_id
        for t, sp in zip(docs, spans_per_doc):
            enc = self.tok(t, add_special_tokens=False, return_offsets_mapping=True)
            ids, off = enc["input_ids"], enc["offset_mapping"]
            st, en = [o[0] for o in off], [o[1] for o in off]
            for a, b in sp:
                if not ids:
                    seqs.append([cls_id, self.tok.pad_token_id, sep_id]); pools.append((1, 2)); continue
                s, e = tok_span(st, en, a, b)
                seq, ps, pe = build_hl_pool_sequence(ids, s, e, cls_id, sep_id, (), head, margin, max_length)
                seqs.append(seq); pools.append((ps, pe))
        return self._run(seqs, pools)


def dense_lists(Q, views: dict, combos: dict, topn=TOPN, device="cuda"):
    """Q: [nq, d]; views: {ชื่อ: [n_chunk, d]}; combos: {ชื่อรายการ: [ชื่อมุมมอง]} → {ชื่อรายการ: (idx [nq, topn], score)}
    มุมมองเดียว = Q @ E ตรงๆ; สองมุมมองขึ้นไป = threeway.zmax_k (สุ่ม 1,000 ตัวหา z-score + union top-100) เหมือน [G3 std_pipeline_prep]"""
    import torch
    from benchmarks.g2_hl_pool_tvr import threeway as tw
    Qt = torch.as_tensor(np.asarray(Q), dtype=torch.float16, device=device)
    Et = {k: torch.as_tensor(np.asarray(v), dtype=torch.float16, device=device) for k, v in views.items()}
    out = {k: ([], []) for k in combos}
    for b in range(0, Qt.shape[0], 250):
        S = {k: Qt[b:b + 250] @ E.T for k, E in Et.items()}
        for name, vs in combos.items():
            M = S[vs[0]] if len(vs) == 1 else tw.zmax_k([S[v] for v in vs])
            v, i = M.topk(min(topn, M.shape[1]), dim=1)
            out[name][0].append(i.cpu().numpy()); out[name][1].append(v.float().cpu().numpy())
        del S
    del Qt, Et
    torch.cuda.empty_cache()
    return {k: (np.concatenate(i), np.concatenate(v)) for k, (i, v) in out.items()}


def text_of(obj, k, c):
    return {"c": obj["chunks"][c], "h": obj["prefix"][c] + "\n" + obj["chunks"][c], "nb": obj["nb"][c], "n2": obj["n2"][c]}[k]


def needed(obj, H, plan):
    """plan: [(ชื่อรายการ H, (ชนิดข้อความ, ...))] → ชุด key (qi, c, ชนิด) ที่ config ต้องใช้"""
    from benchmarks.g3_std_pipeline.stage_diag import kind
    return {(qi, int(c), kind(obj, k, int(c))) for base, kinds in plan for qi, lst in enumerate(H[base])
            for c in lst[:RERANK_N] for k in kinds}


def load_reranker(rname):
    import torch
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANKERS[rname], max_length=512, device="cuda", model_kwargs={"torch_dtype": torch.float16})


def score_missing(model, obj, keys, have: dict, out_f: Path, label=""):
    """ให้คะแนนคู่ใน keys ที่ไม่อยู่ใน have; คะแนนใหม่เก็บใน out_f (ไม่แตะ cache เดิม)"""
    new = load(out_f, {})
    todo = sorted(set(keys) - set(have) - set(new), key=lambda k: (len(obj["qtexts"][k[0]]) + len(text_of(obj, k[2], k[1])), k))
    t0 = time.time()
    for b in range(0, len(todo), 4096):
        part = todo[b:b + 4096]
        s = model.predict([(obj["qtexts"][qi], text_of(obj, k, c)) for qi, c, k in part], batch_size=64, show_progress_bar=False)
        new.update({key: float(v) for key, v in zip(part, s)})
        out_f.write_bytes(pickle.dumps(new))
    print(f"  {label:36s} {len(todo):7d} คู่ใหม่ [{time.time() - t0:.0f}s]", flush=True)
    return new


def run_config(obj, lists, rr, base, how, ks):
    """ตัววัดต่อคำถาม {ตัววัด: array}; how = 'none' (ใช้ลำดับ lists[base] ตรงๆ), 'one' หรือ 'sum' (z-sum ของ logit)"""
    from benchmarks.g3_std_pipeline.rerank_fusion import fuse
    from benchmarks.g3_std_pipeline.stage_diag import kind, lg
    from benchmarks.g3_std_pipeline.std_pipeline import MET, metrics
    rows = []
    for qi, lst in enumerate(lists[base]):
        lst = [int(c) for c in lst]
        if how == "none":
            ranked = lst
        else:
            cand = lst[:RERANK_N]
            sc = fuse(how, [lg([rr[(qi, c, kind(obj, k, c))] for c in cand]) for k in ks])
            ranked = [cand[j] for j in np.argsort(-sc, kind="stable")] + lst[RERANK_N:]
        rows.append(metrics(ranked, obj["labels"], obj["gold"][qi]))
    return {m: np.array([r[m] for r in rows]) for m in MET}


def cand_recall(obj, lists, base, n=RERANK_N):
    """สัดส่วนคำถามที่มี chunk เฉลยอย่างน้อยหนึ่งตัวในผู้สมัคร n ตัวแรก"""
    return float(np.mean([bool({obj["labels"][int(c)] for c in lst[:n]} & set(g)) for lst, g in zip(lists[base], obj["gold"])]))


def boot(d, rng, n=1000):
    """ค่าเฉลี่ยจาก bootstrap ของคำถาม (n รอบ)"""
    return d[rng.integers(0, len(d), (n, len(d)))].mean(1)
