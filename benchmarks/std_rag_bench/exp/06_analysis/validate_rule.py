"""[นอกแผน] O12: ยืนยันกฎระดับคลังที่ล็อกไว้ใน [R44] กับโมเดลที่ไม่เคยใช้ในการเลือกกฎ

กฎ (ล็อกก่อนรัน, ห้ามเปลี่ยน): ใช้ z(naive, N2) เป็นค่าเริ่มต้น; ถ้า first_gap ≥ 0.30 ใช้ re-N2
  first_gap = สัดส่วน query ที่ naive จัด chunk แรกของเอกสารเป็นอันดับ 1 − ของ N2 (ไม่ใช้เฉลย)
  re-N2     = ลำดับเอกสารจาก top-100 ของ z-max, ภายในเอกสารเรียง chunk ด้วย N2
ค่าอื่นล็อกเดิม: N2 = หัว 64 + ±32 (เฉลี่ยเฉพาะ token ของ chunk), z-max สุ่ม 1,000 + union top-100

โมเดลใหม่ (mean pooling, มีในเครื่องแล้ว, ไม่เคยใช้กับ N2 / z-max / การเลือกกฎ):
  J2b   jinaai/jina-embeddings-v2-base-en (8,192 token)
  Nom   nomic-ai/nomic-embed-text-v1 (8,192 token; แก้ bug rotary ด้วย dq.fix_nomic_rotary)
  MiniLM sentence-transformers/all-MiniLM-L6-v2 (512 token)
ทั้งสามเป็นภาษาอังกฤษ → ใช้ชุดภาษาอังกฤษ 21 ชุด (ConTEB กลุ่ม A 5, B 10, mldr, กลุ่ม D 4, squad)
ข้อจำกัดที่รู้ก่อนรัน: ชุดข้อมูลเคยถูกดูแล้วกับโมเดลอื่น — นี่คือการยืนยันว่ากฎ "ข้ามโมเดล" ได้ ไม่ใช่ "ข้ามชุดข้อมูล"

เกณฑ์ผ่าน (ตั้งก่อนรัน) เทียบกฎกับ z(naive, N2) บนการทดลองใหม่ทั้งหมด:
  (a) ค่าเฉลี่ย ≥ ของ z    (b) เสียเทียบ max(naive, N2) เฉลี่ย ≤ ของ z
  (c) แย่กว่า naive สุด ต่ำกว่าของ z ไม่เกิน 1.0 จุด    (d) ทุกการทดลองที่กฎเปลี่ยนเป็น re-N2 เสียเทียบ z ไม่เกิน 2.0 จุด
ผ่าน = ครบทั้ง 4 ข้อ

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/06_analysis/validate_rule.py
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/06_analysis/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "paper_repro"))
import corpus_select as cs  # noqa: E402
import diag_late_qasper as dq  # noqa: E402
import fusion_route as fr  # noqa: E402
import head_local as hl  # noqa: E402
import latechunk as lc  # noqa: E402
import threeway as tw  # noqa: E402

ce = fr.ce
T0 = time.time()
TAU = 0.30
lc.MODELS["MiniLM"] = dict(name="sentence-transformers/all-MiniLM-L6-v2", q_instr="", d_instr="")
lc.TOKEN_BUDGET["MiniLM"] = 65536
MODELS = [("MiniLM", 512), ("J2b", 8192), ("Nom", 8192)]
if len(sys.argv) > 1:
    MODELS = [m for m in MODELS if m[0] in sys.argv[1:]]


def sets():
    conteb = json.loads((dq.DATA / "conteb.json").read_text(encoding="utf-8"))
    groupD = json.loads((dq.DATA / "conteb_groupD.json").read_text(encoding="utf-8"))
    for n in ["football", "geography", "insurance", "covid-qa", "narrative-qa"]:
        yield "A", n, conteb
    for n in fr.nt.SETS:
        yield "B", n, fr.nt.DATA
    yield "C", "mldr-conteb-eval", conteb
    for n in ["us_constitution:test_8k", "us_constitution:hard_test_8k", "narrative_qa_non_0:train", "football-max:train"]:
        yield "D", n, groupD
    yield "D", "squad-conteb-eval", conteb


def load(key):
    emb = lc.Embedder(key)
    if next(emb.model.parameters()).dtype == torch.float32:
        emb.model.half()
    if key == "Nom":
        dq.fix_nomic_rotary(emb)
    return emb


def main():
    out_f = dq.RES / "validate_rule.json"
    R = json.loads(out_f.read_text(encoding="utf-8")) if out_f.exists() else {}
    for key, ml in MODELS:
        emb = None
        for grp, name, data in sets():
            k = f"{grp}|{name}|{key}"
            if k in R:
                continue
            t0 = time.time()
            ce.DATA = data
            docs, qs = ce.build(name)
            texts, csp = [d["text"] for d in docs], [d["spans"] for d in docs]
            labels = [c for d in docs for c in d["cids"]]
            gold = [q.get("gold", [q["chunk_id"]]) for q in qs]
            if emb is None:
                emb = load(key)

            def make():
                ids, tsp = hl.tok_spans(emb, texts, csp)
                return {"Q": emb.encode([q["query"] for q in qs], task="query", max_length=ml),
                        "En": emb.encode([t[a:b] for t, sp in zip(texts, csp) for a, b in sp], task="passage", max_length=ml),
                        "E2": hl.head_local(emb, ids, tsp, 64, 32, ml)}
            tag = f"val_{name.replace(':', '_')}_{key}"
            tw.cached(tag, make)
            score, stats = cs.evaluate(tag, csp, labels, gold, "ndcg")
            R[k] = {"score": score, "stats": stats, "family": cs.family(name)}
            rule = "re-N2" if stats["first_gap"] >= TAU else "z"
            print(f"  [{grp}] {name:28s} {key:6s} naive {score['naive']:5.1f} N2 {score['N2']:5.1f} z {score['z']:5.1f} re-N2 {score['re-N2']:5.1f}"
                  f" | first_gap {stats['first_gap']:.3f} → {rule} {score[rule]:5.1f}  [{time.time() - t0:.0f}s]", flush=True)
            out_f.write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
            torch.cuda.empty_cache()
        del emb; gc.collect(); torch.cuda.empty_cache()
    ce.DATA = fr.nt.DATA
    report(R)
    print(f"รวม {time.time() - T0:.0f}s")


def report(R):
    rows = list(R.items())
    pick = {k: ("re-N2" if r["stats"]["first_gap"] >= TAU else "z") for k, r in rows}

    def summ(choose, keys):
        sc = np.array([R[k]["score"][choose(k)] for k in keys])
        best = np.array([max(R[k]["score"]["naive"], R[k]["score"]["N2"]) for k in keys])
        nv = np.array([R[k]["score"]["naive"] for k in keys])
        return sc.mean(), (best - sc).mean(), (best - sc).max(), (sc - nv).min()
    for label, keys in [("ทั้งหมด", [k for k, _ in rows])] + [(m, [k for k, _ in rows if k.endswith("|" + m)]) for m, _ in MODELS]:
        if not keys:
            continue
        print(f"\n== {label} ({len(keys)} การทดลอง): ค่าเฉลี่ย | เสียเฉลี่ย / มากสุด | แย่กว่า naive สุด")
        for nm, f in (("naive", lambda k: "naive"), ("N2", lambda k: "N2"), ("z", lambda k: "z"), ("re-N2", lambda k: "re-N2"), ("กฎ", lambda k: pick[k])):
            m, rm, rx, vn = summ(f, keys)
            print(f"  {nm:6s} {m:5.1f} | {rm:5.2f} / {rx:5.2f} | {vn:+5.1f}")
    keys = [k for k, _ in rows]
    z, g = summ(lambda k: "z", keys), summ(lambda k: pick[k], keys)
    sw = [k for k in keys if pick[k] != "z"]
    d_sw = [R[k]["score"]["re-N2"] - R[k]["score"]["z"] for k in sw]
    crit = {"(a) ค่าเฉลี่ย ≥ z": g[0] >= z[0] - 1e-9, "(b) เสียเฉลี่ย ≤ z": g[1] <= z[1] + 1e-9,
            "(c) แย่กว่า naive สุด ต่ำกว่า z ไม่เกิน 1.0": g[3] >= z[3] - 1.0, "(d) ทุกครั้งที่เปลี่ยน เสียเทียบ z ≤ 2.0": all(d >= -2.0 for d in d_sw)}
    print(f"\nเปลี่ยนเป็น re-N2 {len(sw)} / {len(keys)} การทดลอง: " + ", ".join(f"{k} {d:+.1f}" for k, d in zip(sw, d_sw)))
    for c, ok in crit.items():
        print(f"  {'ผ่าน' if ok else 'ไม่ผ่าน'}  {c}")
    print(f"ผลรวม: {'ผ่าน' if all(crit.values()) else 'ไม่ผ่าน'}")
    nsw = sorted((k for k in keys if pick[k] == "z"), key=lambda k: -R[k]["stats"]["first_gap"])[:5]
    print("ชุดที่ไม่เปลี่ยนแต่ first_gap สูงสุด: " + ", ".join(f"{k} {R[k]['stats']['first_gap']:.3f} (re-N2 − z {R[k]['score']['re-N2'] - R[k]['score']['z']:+.1f})" for k in nsw))


if __name__ == "__main__":
    main()
