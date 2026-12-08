"""[นอกแผน] TODO #33: ทดสอบเล็ก — ปรับความแรงของบริบทด้วยการคูณมวล attention ที่ไปยัง token บริบทด้วย α (ไม่ train)

ทำไม: N2 ช่วยชุดที่ chunk ขาดข้อมูลแต่ทำร้ายชุดที่ครบในตัว; ถ้ามี α ค่าเดียวกลางๆ ที่ดีทั้งสองแบบจะได้ index ชุดเดียวที่ดีกว่า z-max (สองชุด)
งานที่ใกล้: DcLBC (bias ต่อ chunk แบบ train), PASTA (ปรับ attention ตอน inference ใน LLM) — ดู litreview/targeted/context_strength.md

วิธี: input เดียวกับ N2 (หัว H=128 + ±32) ใน jina-v3; ทุกชั้น self-attention บวก log α ให้ attention logit จาก query ที่ **ไม่ใช่** บริบท
      (chunk, [CLS], instruction, [SEP] ท้าย) ไปยัง key ที่เป็นบริบท (หัว, [SEP] คั่น, ช่วงรอบตัว) แล้ว softmax ตามปกติ; เฉลี่ยเฉพาะ token ของ chunk
      α = 1 คือ N2 เดิม; α = 0 บริบทไม่ไหลเข้า chunk (ใกล้ naive แต่ระยะตำแหน่งกับ instruction ต่างกัน จึงไม่เท่ากันเป๊ะ)

---- ล็อกก่อนรัน (commit ก่อน encode) ----
ชุด (jina-v3 เท่านั้น, 6 การทดลอง): ConTEB football / geography / insurance / covid-qa / narrative-qa (nDCG@10), NitiBench (MRR@10)
α ∈ {0, 0.25, 0.5, 0.75, 1}; ตัวเทียบ naive และ z-max(naive, N2) (สุ่ม 1,000 + union top-100 แบบเดิม)
ตรวจ: α = 1 ต้องตรงกับ N2 ที่เก็บไว้ (cosine ต่ำสุด ≥ 0.999 ในชุดที่มี cache) และ nDCG ต่างจากผลเดิมไม่เกิน 0.5
เงื่อนไขหยุด: ทำต่อ (ไปยืนยันบนชุด held-out) เมื่อมี α **ค่าเดียว** ใน {0.25, 0.5, 0.75} ที่
  ค่าเฉลี่ย 6 ชุด > ของ z-max  **และ**  กรณีแย่สุดเทียบ naive (min ของ α − naive) > ของ z-max
  ไม่งั้น = หยุด
คาดไว้ก่อนรัน: ไม่มี α ใดผ่าน
ข้อจำกัดที่รู้ก่อนรัน: เลือก α ดีที่สุดจากชุดเดียวกับที่วัด (มองบวกเกินจริง ใช้ได้แค่เป็นเกณฑ์หยุด); โมเดลเดียว; ชุดกลุ่มเลือกค่าเท่านั้น
-----------------------------------------

ใช้ (จาก std_rag_bench/): ../paper_repro/.venv/Scripts/python.exe exp/06_analysis/alpha_context.py
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/06_analysis/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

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
import conteb_eval as ce  # noqa: E402
import diag_late_qasper as dq  # noqa: E402
import fusion_route as fr  # noqa: E402
import head_local as hl  # noqa: E402
import local_ctx as lx  # noqa: E402
import threeway as tw  # noqa: E402

CACHE = dq.RES / "emb_cache"
H, MARGIN, ALPHAS = 128, 32, (0.0, 0.25, 0.5, 0.75, 1.0)
SETS = ("football", "geography", "insurance", "covid-qa", "narrative-qa", "niti")
STATE = {"alpha": 1.0, "ctx": None, "calls": 0}


def patched_forward(self, qkv, causal=None, key_padding_mask=None):
    """เหมือน SelfAttention.forward ใน mha.py ของ jina-v3 + บวก log α ให้ (query ไม่ใช่บริบท → key บริบท)"""
    batch_size, seqlen = qkv.shape[0], qkv.shape[1]
    causal = self.causal if causal is None else causal
    assert not causal
    q, k, v = qkv.unbind(dim=2)
    softmax_scale = self.softmax_scale or 1.0 / math.sqrt(q.shape[-1])
    scores = torch.einsum("bthd,bshd->bhts", q, k * softmax_scale)
    if key_padding_mask is not None:
        padding_mask = torch.full((batch_size, seqlen), -10000.0, dtype=scores.dtype, device=scores.device)
        padding_mask.masked_fill_(key_padding_mask, 0.0)
        scores = scores + padding_mask[:, None, None, :]
    c = STATE["ctx"]
    if c is not None:
        assert c.shape == (batch_size, seqlen), (c.shape, batch_size, seqlen)
        a = STATE["alpha"]
        value = -10000.0 if a == 0 else math.log(a)
        scores = scores + ((~c)[:, :, None] & c[:, None, :]).unsqueeze(1).to(scores.dtype) * value
        STATE["calls"] += 1
    attention = torch.softmax(scores, dim=-1, dtype=v.dtype)
    return torch.einsum("bhts,bshd->bthd", self.drop(attention), v)


@torch.no_grad()
def encode_alpha(emb, ids_list, chunks_list, alpha, maxlen=8192):
    """head_local เดิมทุกอย่าง แต่จำว่าตำแหน่งไหนเป็นบริบท แล้วตั้ง α ก่อน forward"""
    cls, sep = emb.tok.cls_token_id, emb.tok.sep_token_id
    instr = emb.tok(emb.d_instr, add_special_tokens=False)["input_ids"] if emb.d_instr else []
    pre = 1 + len(instr)
    seqs, pos, spans = [], [], []
    for ids, chunks in zip(ids_list, chunks_list):
        for s, e in chunks:
            a, b = max(0, s - MARGIN), min(len(ids), e + MARGIN)
            if a <= H:
                body = ids[0:b]
                ps, pe = pre + s, pre + e
            else:
                body = ids[0:H] + [sep] + ids[a:b]
                ps, pe = pre + H + 1 + (s - a), pre + H + 1 + (e - a)
            seq = [cls] + instr + body + [sep]
            end = pre + len(body)
            if len(seq) > maxlen:
                seq = seq[:maxlen - 1] + [sep]; pe = min(pe, maxlen - 1); end = min(end, maxlen - 1)
            pe = max(pe, ps + 1)
            seqs.append(seq); pos.append((ps, pe)); spans.append((pre, end))
    out = None
    for bt in emb._batches([len(x) for x in seqs]):
        inp, mask = emb._pad([seqs[i] for i in bt])
        ctx = torch.zeros_like(inp, dtype=torch.bool)
        for j, i in enumerate(bt):
            ctx[j, spans[i][0]:spans[i][1]] = True
            ctx[j, pos[i][0]:pos[i][1]] = False
        STATE.update(alpha=alpha, ctx=ctx)
        h = emb.forward(inp, mask)
        STATE["ctx"] = None
        cs = torch.cat([torch.zeros_like(h[:, :1]), h.cumsum(1)], 1)
        r = torch.arange(len(bt), device=h.device)
        s = torch.tensor([pos[i][0] for i in bt], device=h.device); e = torch.tensor([pos[i][1] for i in bt], device=h.device)
        v = F.normalize((cs[r, e] - cs[r, s]) / (e - s).unsqueeze(-1), dim=-1).cpu()
        if out is None:
            out = torch.empty((len(seqs), v.shape[1]))
        out[bt] = v
    return out


def data(name):
    if name == "niti":
        texts, csp = lx.niti_docs()
        labels = [s["idx"] for law in lx.NITI["laws"] for s in law["sections"]]
        return texts, csp, labels, [q["gold"] for q in lx.NITI["questions"]], [q["q"] for q in lx.NITI["questions"]], "mrr"
    ce.DATA = json.loads((dq.DATA / "conteb.json").read_text(encoding="utf-8"))
    docs, qs = ce.build(name)
    return ([d["text"] for d in docs], [d["spans"] for d in docs], [c for d in docs for c in d["cids"]],
            [q.get("gold", [q["chunk_id"]]) for q in qs], [q["query"] for q in qs], "ndcg")


def repro(P):
    """ต่างจากผลเดิมสูงสุดของ naive / α = 1 (N2)  [แก้หลังเห็นผล: ค่าเดิมของ NitiBench ใน fusion.json เก็บเป็นสัดส่วน 0–1
    ตัวตรวจรุ่นแรกจึงรายงาน 68.14 ผิดๆ; ค่าที่วัดและเกณฑ์ตัดสินไม่เกี่ยว]"""
    old = {}
    for f in ("fusion.json", "fusion2.json"):
        old.update(json.loads((dq.RES / f).read_text(encoding="utf-8")))
    diffs = []
    for s in SETS:
        if f"{s}_J3" in old:
            for mine, ref in (("naive", "naive"), ("1.0", "N2")):
                v = old[f"{s}_J3"][ref]
                diffs.append(abs(P[s][mine] - (100 * v if v <= 1 else v)))
    return {"repro_max_abs": round(max(diffs), 3), "repro_n": len(diffs)}


def recheck():
    f = dq.RES / "alpha_context.json"
    R = json.loads(f.read_text(encoding="utf-8"))
    R["verdict"].update(repro(R["per_set"]))
    f.write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    print("ตรวจใหม่:", json.dumps(R["verdict"], ensure_ascii=False))


def main():
    T0 = time.time()
    emb = hl.load("J3")
    mods = [m for m in emb.model.modules() if type(m).__name__ == "SelfAttention"]
    assert mods and not any(type(m).__name__ == "FlashSelfAttention" for m in emb.model.modules()), len(mods)
    cls_ = type(mods[0])
    cls_.forward = patched_forward
    print(f"  แก้ attention {len(mods)} ชั้น", flush=True)
    out_f = dq.RES / "alpha_context.json"
    R = {"n_attention_layers": len(mods), "per_set": {}}
    for name in SETS:
        texts, csp, labels, gold, qtexts, kind = data(name)
        lab = np.array(labels)
        Q = emb.encode(qtexts, task="query").to(dq.DEVICE)
        En = emb.encode([t[a:b] for t, sp in zip(texts, csp) for a, b in sp], task="passage")
        ids, tsp = hl.tok_spans(emb, texts, csp)
        E = {}
        for a in ALPHAS:
            before = STATE["calls"]
            E[a] = encode_alpha(emb, ids, tsp, a)
            assert STATE["calls"] > before  # attention ถูกแก้จริง
        score = lambda S: fr.rank_metric(S, lab, gold, kind)  # noqa: E731
        Sn = Q @ En.to(dq.DEVICE).T
        S = {a: Q @ E[a].to(dq.DEVICE).T for a in ALPHAS}
        per = {"naive": score(Sn), "z": score(tw.zmax_k([Sn, S[1.0]])), **{str(a): score(S[a]) for a in ALPHAS}}
        row = {k: round(100 * float(v.mean()), 2) for k, v in per.items()}
        row["cos_a0_naive_mean"] = round(float((E[0.0] * En).sum(1).mean()), 5)
        cf = CACHE / f"{name}_J3.pt"
        if cf.exists():
            d = torch.load(cf)
            row["check_cos_a1_vs_cached_N2_min"] = round(float((E[1.0] * F.normalize(d["E2"].float(), dim=-1)).sum(1).min()), 5)
        R["per_set"][name] = row
        out_f.write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"  {name:13s} " + " ".join(f"{k} {row[k]:.1f}" for k in per) + f" | cos(α0, naive) {row['cos_a0_naive_mean']:.4f}"
              + (f" | cos(α1, N2 เดิม) ต่ำสุด {row['check_cos_a1_vs_cached_N2_min']:.4f}" if cf.exists() else "") + f" [{time.time() - T0:.0f}s]", flush=True)
        torch.cuda.empty_cache()
    P = R["per_set"]
    methods = ["naive", "z"] + [str(a) for a in ALPHAS]
    R["summary"] = {m: {"mean": round(float(np.mean([P[s][m] for s in SETS])), 2),
                        "worst_vs_naive": round(float(min(P[s][m] - P[s]["naive"] for s in SETS)), 2)} for m in methods}
    z = R["summary"]["z"]
    passed = [str(a) for a in (0.25, 0.5, 0.75)
              if R["summary"][str(a)]["mean"] > z["mean"] and R["summary"][str(a)]["worst_vs_naive"] > z["worst_vs_naive"]]
    R["verdict"] = {"passed_alphas": passed, "continue": bool(passed), "prediction_pass": not passed, **repro(P)}
    out_f.write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    for m in methods:
        print(f"  {m:6s} เฉลี่ย {R['summary'][m]['mean']:6.2f} | แย่กว่า naive สุด {R['summary'][m]['worst_vs_naive']:+.2f}")
    print("ผลตัดสิน:", json.dumps(R["verdict"], ensure_ascii=False), f"รวม {time.time() - T0:.0f}s")


if __name__ == "__main__":
    recheck() if sys.argv[1:] == ["recheck"] else main()
