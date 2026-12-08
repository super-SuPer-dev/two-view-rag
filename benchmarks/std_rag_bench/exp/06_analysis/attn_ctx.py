"""[นอกแผน] O9: เลือกบริบทของแต่ละ chunk จาก attention ของโมเดลเอง (แทนหัวเอกสาร + ±32 แบบตายตัวของ N2)

แนวคิด: ให้ chunk "บอกเอง" ว่าต้องการบริบทส่วนไหน — ไม่ใช้ LLM ไม่ train ไม่ขึ้นกับภาษา
ขั้น 1 (ช่วงผู้สมัคร): [CLS] instr + หัวเอกสาร Hc token + [SEP] + chunk ± W token + [SEP] (ติดกันเมื่อช่วงรอบตัวทับหัว)
        forward ครั้งเดียว เก็บ attention จาก token ของ chunk ไปยัง token นอก chunk (เฉลี่ยทุก layer / head / token ของ chunk)
        แบ่ง token นอก chunk เป็นช่อง 16 token: H_k (หัวเอกสาร), L_k / R_k (ห่างจาก chunk k ช่อง ทางซ้าย / ขวา)
ขั้น 2 (เลือก): คะแนนช่อง = attention ต่อ token ของช่อง
        attn     : เรียงตามคะแนนดิบ
        attn-n   : หารด้วยค่าเฉลี่ยของช่องตำแหน่งเดียวกันทั้งชุด (ตัดผลของระยะทาง เช่น ALiBi ของ jina-v2 ที่ชอบ token ใกล้ตัว)
        attn-g2  : เหมือน attn-n แต่เลือกเฉพาะช่องที่ได้ ≥ 2 เท่าของค่าเฉลี่ย (จำนวนบริบทปรับเองได้ อาจไม่มีเลย)
        attn-r2  : คะแนนดิบ แต่เลือกเฉพาะช่องที่ได้ ≥ 2 เท่าของค่าเฉลี่ยของ token นอก chunk ทั้งหมดของ chunk นั้น (จำนวนปรับเองได้)
                   [เพิ่มหลังทดสอบโค้ดบน insurance / covid-qa J3 ซึ่งเห็นว่า attn-n / attn-g2 ไม่ได้ผล — ยังเลือกบนกลุ่ม A ตามกติกา]
        head+attn: หัวเอกสาร H token แบบ N2 (ตายตัว) + ช่องรอบตัว (L / R) ที่ attention สูงสุด 2m = 64 token แทน ±32
                   [ออกแบบหลังเห็นผลกลุ่ม A รอบแรก: attention เลือกบริบทข้างๆ ได้ดีแต่ไม่เลือกหัวเอกสารที่มีชื่อ entity]
        งบ token = เท่ากับ N2 (H + 2m: J2s / mE5 128, J3 192) เพื่อเทียบอย่างยุติธรรม
ขั้น 3: encode [CLS] instr + ช่องที่เลือก (เรียงตามตำแหน่งในเอกสาร, คั่น [SEP] เมื่อไม่ต่อกัน) + chunk แล้วเฉลี่ยเฉพาะ token ของ chunk
รวมกับ naive ด้วย z-max แบบเดิม (สุ่ม 1,000 + union top-100)

ขั้นตอน: เลือกแบบบนกลุ่ม A (14 การทดลองระดับ chunk) ก่อน (`attn_ctx.py A`) แล้วล็อกค่ารัน B / C / D / CRAwLeR (`attn_ctx.py rest`)
(B / C / D / CRAwLeR เคยถูกดูกับวิธีอื่นแล้ว จึงเป็นการยืนยันที่อ่อนกว่า held-out แรก)

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/06_analysis/attn_ctx.py A|rest
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/06_analysis/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "paper_repro"))
import diag_late_qasper as dq  # noqa: E402
import fusion_route as fr  # noqa: E402
import head_local as hl  # noqa: E402
import latechunk as lc  # noqa: E402
import local_ctx as lx  # noqa: E402
import margin_test as mt  # noqa: E402,F401  (ลงทะเบียน ME5)
import threeway as tw  # noqa: E402

CACHE = dq.RES / "emb_cache"
T0 = time.time()
SEG = 16
CAND = {"J2s": (256, 256), "J3": (256, 256), "ME5": (128, 128)}  # (Hc, W) ช่วงผู้สมัคร
BUDGET = {"J2s": 128, "ME5": 128, "J3": 192}  # = H + 2m ของ N2
SQCAP = {"J2s": 40e6, "ME5": 5e6, "J3": 12e6}  # B * L^2 สูงสุดต่อ batch ตอนเก็บ attention
VARIANTS = ["attn", "attn-n", "attn-g2", "attn-r2", "head+attn"]
HEAD = {"J2s": 64, "ME5": 64, "J3": 128}  # H ของ N2


# ------------------------------------------------------------------ ขั้น 1: ช่วงผู้สมัคร + attention
def cand_layout(n, s, e, Hc, W, budget_len):
    """คืน (pieces, (cs, ce)) — pieces = ลำดับของช่วง [a, b) ในเอกสาร หรือ None (= [SEP]); ตัด W / Hc ลงจนพอดี budget_len"""
    while True:
        a, b = max(0, s - W), min(n, e + W)
        if a <= Hc:
            pieces = [(0, b)]
        else:
            pieces = [(0, Hc), None, (a, b)]
        L = sum(1 if p is None else p[1] - p[0] for p in pieces)
        if L <= budget_len or (W == 0 and Hc == 0):
            return pieces, a, min(Hc, a)
        if W > 0:
            W = max(0, W - SEG)
        else:
            Hc = max(0, Hc - SEG)


def flatten(pieces, pre_ids, cls, sep, ids):
    seq, docpos = [cls] + pre_ids, [-1] * (1 + len(pre_ids))
    for p in pieces:
        if p is None:
            seq.append(sep); docpos.append(-1)
        else:
            seq += ids[p[0]:p[1]]; docpos += list(range(p[0], p[1]))
    seq.append(sep); docpos.append(-1)
    return seq, docpos


class AttnCapture:
    """mass[b, t] = attention เฉลี่ย (ทุก layer / head / token ของ chunk) จาก chunk ไปยังตำแหน่ง t"""

    def __init__(self, emb):
        self.emb, self.key = emb, emb.key
        self.R, self.acc, self.n = None, None, 0
        self.hooks = []
        if self.key == "J3":  # flash_attn ไม่ได้ติดตั้ง → โมเดลใช้ SelfAttention แบบ native; เก็บ qkv หลัง rotary แล้วคำนวณ softmax เอง
            for m in emb.model.modules():
                if type(m).__name__ == "SelfAttention":
                    self.hooks.append(m.register_forward_hook(self._hook, with_kwargs=True))
            assert self.hooks, "ไม่พบ SelfAttention ใน J3"

    def _hook(self, mod, args, kwargs, out):
        qkv = args[0]
        q, k = qkv[:, :, 0], qkv[:, :, 1]
        scale = mod.softmax_scale or 1.0 / math.sqrt(q.shape[-1])
        sc = torch.einsum("bthd,bshd->bhts", q, k * scale).float()
        kpm = kwargs.get("key_padding_mask")
        if kpm is not None:
            sc = sc.masked_fill(~kpm[:, None, None, :], -1e4)
        att = sc.softmax(-1)
        self.acc += torch.einsum("bt,bhts->bs", self.R, att) / att.shape[1]
        self.n += 1

    @torch.no_grad()
    def run(self, inp, mask, rows):
        B, L = inp.shape
        self.R = torch.zeros((B, L), device=inp.device)
        for j, (a, b) in enumerate(rows):
            self.R[j, a:b] = 1.0 / (b - a)
        self.acc, self.n = torch.zeros((B, L), device=inp.device), 0
        if self.key == "J3":
            self.emb.forward(inp, mask)
        else:
            out = self.emb.model(input_ids=inp, attention_mask=mask, output_attentions=True)
            for att in out.attentions:
                self.acc += torch.einsum("bt,bhts->bs", self.R, att.float()) / att.shape[1]
                self.n += 1
        return (self.acc / self.n).cpu().numpy()

    def close(self):
        for h in self.hooks:
            h.remove()


def batches(lengths, tok_budget, sqcap):
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    cur, mx = [], 0
    for i in order:
        m = max(mx, lengths[i])
        if cur and (m * (len(cur) + 1) > tok_budget or m * m * (len(cur) + 1) > sqcap):
            yield cur
            cur, m = [], lengths[i]
        cur.append(i); mx = m
    if cur:
        yield cur


def slot_of(p, s, e, a, hc):
    if p < s:
        return ("H", p // SEG) if (a > hc and p < hc) else ("L", (s - 1 - p) // SEG)
    return ("R", (p - e) // SEG)


@torch.no_grad()
def segment_scores(emb, ids_list, chunks_list, maxlen):
    """ต่อ chunk: list ของ (slot, p0, p1, คะแนนรวม) — แต่ละช่องเป็นช่วงต่อเนื่อง [p0, p1) ในเอกสาร"""
    Hc, W = CAND[emb.key]
    cls, sep = emb.tok.cls_token_id, emb.tok.sep_token_id
    pre = emb.tok(emb.d_instr, add_special_tokens=False)["input_ids"] if emb.d_instr else []
    items = []
    for di, (ids, chunks) in enumerate(zip(ids_list, chunks_list)):
        for s, e in chunks:
            s = min(s, len(ids) - 1)  # chunk ว่างท้ายเอกสาร: ใช้ token สุดท้าย 1 ตัว (เหมือน N2 ที่ pool อย่างน้อย 1 token)
            e2 = max(s + 1, min(e, len(ids), s + maxlen - len(pre) - 3))  # chunk ยาวเกินโมเดล: ตัดท้าย chunk
            pieces, a, hc = cand_layout(len(ids), s, e2, Hc, W, maxlen - len(pre) - 2)
            seq, docpos = flatten(pieces, pre, cls, sep, ids)
            cs = docpos.index(s)
            items.append((di, s, e2, a, hc, seq, docpos, (cs, cs + (e2 - s))))
    cap = AttnCapture(emb)
    out = [None] * len(items)
    for bt in batches([len(it[5]) for it in items], emb.budget, SQCAP[emb.key]):
        inp, mask = emb._pad([items[i][5] for i in bt])
        mass = cap.run(inp, mask, [items[i][7] for i in bt])
        for j, i in enumerate(bt):
            di, s, e, a, hc, seq, docpos, _ = items[i]
            seg: dict = {}
            for t, p in enumerate(docpos):
                if p < 0 or s <= p < e:
                    continue
                sl = slot_of(p, s, e, a, hc)
                d = seg.setdefault(sl, [[], 0.0]); d[0].append(p); d[1] += float(mass[j, t])
            out[i] = [(sl, min(ps), max(ps) + 1, sc) for sl, (ps, sc) in seg.items()]
    cap.close()
    return out


# ------------------------------------------------------------------ ขั้น 2: เลือกช่อง
def select_all(segs, budget, H):
    base: dict = {}
    for sg in segs:
        for sl, p0, p1, sc in sg:
            base.setdefault(sl, []).append(sc / (p1 - p0))
    base = {k: float(np.mean(v)) for k, v in base.items()}
    sel = {v: [] for v in VARIANTS}
    for sg in segs:
        per = lambda x: x[3] / (x[2] - x[1])  # noqa: E731  attention ต่อ token ของช่อง
        nrm = lambda x: per(x) / max(base[x[0]], 1e-12)  # noqa: E731
        tot = sum(x[2] - x[1] for x in sg)
        own = sum(x[3] for x in sg) / max(1, tot)  # ค่าเฉลี่ยต่อ token นอก chunk ของ chunk นี้
        raw_o, nrm_o = sorted(sg, key=lambda x: -per(x)), sorted(sg, key=lambda x: -nrm(x))
        for v, order, gate in (("attn", raw_o, None), ("attn-n", nrm_o, None),
                               ("attn-g2", nrm_o, lambda x: nrm(x) >= 2.0), ("attn-r2", raw_o, lambda x: per(x) >= 2.0 * own)):
            take, n = [], 0
            for x in order:
                if n >= budget or (gate is not None and not gate(x)):
                    break
                take.append((x[0], x[1], x[2])); n += x[2] - x[1]
            sel[v].append(take)
        take, n = [(("H", -1), 0, H)], 0  # head+attn: หัวตายตัว + ช่องรอบตัวตาม attention (นับเฉพาะ token ใหม่ที่ไม่ซ้ำกับหัว)
        for x in raw_o:
            if n >= budget - H:
                break
            if x[0][0] == "H" or x[2] <= H:
                continue
            take.append((x[0], max(x[1], H), x[2])); n += x[2] - max(x[1], H)
        sel["head+attn"].append(take)
    return sel


@torch.no_grad()
def encode_selected(emb, ids_list, chunks_list, sel, maxlen):
    cls, sep = emb.tok.cls_token_id, emb.tok.sep_token_id
    pre = emb.tok(emb.d_instr, add_special_tokens=False)["input_ids"] if emb.d_instr else []
    seqs, pos, i = [], [], 0
    for ids, chunks in zip(ids_list, chunks_list):
        for s, e in chunks:
            s = min(s, len(ids) - 1)
            e2 = max(s + 1, min(e, len(ids), s + maxlen - len(pre) - 3))
            P = sorted({p for _, p0, p1 in sel[i] for p in range(p0, min(p1, len(ids)))} | set(range(s, e2)))
            room = maxlen - len(pre) - 2
            gaps = lambda P: sum(1 for x, y in zip(P, P[1:]) if y != x + 1)  # noqa: E731  [SEP] ที่คั่นช่วงที่ไม่ต่อกัน
            while len(P) + gaps(P) > room:  # ตัดบริบทที่ไกล chunk ที่สุดออกก่อน
                far = max((p for p in P if not s <= p < e2), key=lambda p: min(abs(p - s), abs(p - e2)))
                P.remove(far)
            seq, ps_, prev = [cls] + pre, None, None
            for p in P:
                if prev is not None and p != prev + 1:
                    seq.append(sep)
                if p == s:
                    ps_ = len(seq)
                seq.append(ids[p]); prev = p
            seq.append(sep)
            seqs.append(seq); pos.append((ps_, ps_ + (e2 - s))); i += 1
    out = None
    for bt in emb._batches([len(x) for x in seqs]):
        inp, mask = emb._pad([seqs[j] for j in bt])
        h = emb.forward(inp, mask)
        cs = torch.cat([torch.zeros_like(h[:, :1]), h.cumsum(1)], 1)
        r = torch.arange(len(bt), device=h.device)
        s_ = torch.tensor([pos[j][0] for j in bt], device=h.device); e_ = torch.tensor([pos[j][1] for j in bt], device=h.device)
        v = F.normalize((cs[r, e_] - cs[r, s_]) / (e_ - s_).unsqueeze(-1), dim=-1).cpu()
        if out is None:
            out = torch.empty((len(seqs), v.shape[1]))
        out[bt] = v
    return out


def make_attn(emb, tag, texts, csp, ml):
    ids, tsp = hl.tok_spans(emb, texts, csp)
    segs = tw.cached(f"{tag}_attnseg", lambda: segment_scores(emb, ids, tsp, ml))  # ส่วนที่แพง (attention) cache แยก
    sel = select_all(segs, BUDGET[emb.key], HEAD[emb.key])
    E = {v: tw.cached(f"{tag}_attn_{v}", lambda v=v: encode_selected(emb, ids, tsp, sel[v], ml)) for v in VARIANTS}
    # สถิติว่าเลือกอะไร: สัดส่วน token จากหัวเอกสาร, จำนวน token บริบทเฉลี่ย, สัดส่วน chunk ที่ไม่ได้บริบทเลย
    st = {}
    for v in VARIANTS:
        n_tok = [sum(p1 - p0 for _, p0, p1 in t) for t in sel[v]]
        n_head = [sum(p1 - p0 for sl, p0, p1 in t if sl[0] == "H") for t in sel[v]]
        st[v] = {"head_frac": round(float(np.sum(n_head) / max(1, np.sum(n_tok))), 3),
                 "ctx_tok": round(float(np.mean(n_tok)), 1), "no_ctx": round(float(np.mean([x == 0 for x in n_tok])), 3)}
    return {"E": E, "stats": st}


# ------------------------------------------------------------------ งาน
def crawler_task():
    import crawler_eval as cw
    texts, csp, cids = cw.build()
    gold = [[q["chunk_id"]] for q in cw.C["queries"]]
    for key in ("J3", "ME5"):
        yield "X", "CRAwLeR-DK", key, f"crawler_DK_{key}", texts, csp, cids, gold, "ndcg", 512 if key == "ME5" else 8192


def tasks(stage):
    if stage == "crawler":  # [สำรวจ] CRAwLeR-DK อย่างเดียว — ไม่ได้ใช้เลือกวิธี (กลุ่ม A ไม่ผ่านแล้ว)
        return list(crawler_task())
    if stage == "test":  # ทดสอบโค้ด + จับเวลา (ผลถูก cache และใช้ต่อในรอบเต็ม)
        T = [t for t in lx.task_list() if t[0] == "A" and (t[1] == "insurance" or (t[1] == "covid-qa" and t[2] == "J3"))]
        return sorted(T, key=lambda x: ["J2s", "ME5", "J3"].index(x[2]))
    T = [t for t in lx.task_list() if (t[0] == "A") == (stage == "A")]
    if stage != "A":
        T += list(crawler_task())
    order = ["J2s", "ME5", "J3"]
    return sorted(T, key=lambda x: order.index(x[2]))


def main(stage):
    out_f = dq.RES / "attn_ctx.json"
    R = json.loads(out_f.read_text(encoding="utf-8")) if out_f.exists() else {}
    cur, emb = None, None
    for grp, name, key, tag, texts, csp, labels, gold, kind, ml in tasks(stage):
        t0 = time.time()
        if key != cur:
            del emb; gc.collect(); torch.cuda.empty_cache()
            emb = lc.Embedder(key) if key == "ME5" else hl.load(key); cur = key
        base = torch.load(CACHE / f"{tag}.pt")
        d = make_attn(emb, tag, texts, csp, ml)
        labels_a = np.array(labels)
        M: dict = {}
        for b in range(0, base["Q"].shape[0], 1000):
            Qb = base["Q"][b:b + 1000].to(dq.DEVICE)
            S = {"naive": Qb @ base["En"].to(dq.DEVICE).T, "N2": Qb @ base["E2"].to(dq.DEVICE).T}
            if "M32" in base:  # CRAwLeR มี ±32 อย่างเดียวใน cache: ใช้เทียบ
                S["±32"] = Qb @ base["M32"].to(dq.DEVICE).T
            S |= {v: Qb @ d["E"][v].to(dq.DEVICE).T for v in VARIANTS}
            S |= {f"z(n,{k})": tw.zmax_k([S["naive"], S[k]]) for k in ["N2", *VARIANTS, *(["±32"] if "±32" in S else [])]}
            for k, s in S.items():
                M.setdefault(k, []).append(fr.rank_metric(s, labels_a, gold[b:b + 1000], kind))
            del S; torch.cuda.empty_cache()
        M = {k: np.concatenate(v) for k, v in M.items()}
        R[f"{grp}|{name}|{key}"] = {k: round(100 * float(v.mean()), 2) for k, v in M.items()} | {"stats": d["stats"]}
        st = " ".join(f"{v}: หัว {s['head_frac']:.0%} / {s['ctx_tok']:.0f} tok / ไม่มี {s['no_ctx']:.0%}" for v, s in d["stats"].items())
        print(f"  [{grp}] {name:28s} {key:3s} " + " ".join(f"{k} {v:5.1f}" for k, v in R[f'{grp}|{name}|{key}'].items() if k != "stats")
              + f"  [{time.time() - t0:.0f}s]\n      {st}", flush=True)
        out_f.write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    del emb; gc.collect(); torch.cuda.empty_cache()
    keys = [k for k in next(iter(R.values())) if k != "stats"]
    if stage == "crawler":
        keys = [k for k in R[next(k for k in R if k.startswith("X|"))] if k != "stats"]
    for grp in ("A", "B", "C", "D", "B+C+D", "X"):
        rows = [v for k, v in R.items() if k.split("|")[0] in grp.split("+")]
        if not rows:
            continue
        rows = [r for r in rows if all(k in r for k in keys)]
        best = [max(r["naive"], r["N2"]) for r in rows]
        print(f"\n== {grp} ({len(rows)}): ค่าเฉลี่ย | เสียเทียบ max(naive, N2) เฉลี่ย / มากสุด | แย่กว่า naive สุด")
        for k in keys:
            reg = [b - r[k] for b, r in zip(best, rows)]
            print(f"  {k:12s} {np.mean([r[k] for r in rows]):5.1f} | {np.mean(reg):5.2f} / {np.max(reg):5.2f} | {min(r[k] - r['naive'] for r in rows):+5.1f}")
    print(f"รวม {time.time() - T0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "A")
