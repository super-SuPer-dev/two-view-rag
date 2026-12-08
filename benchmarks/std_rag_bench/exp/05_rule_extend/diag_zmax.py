"""งาน 2: ทำไม z-max เสียบน J3 scientists / physicists (held-out B) — ใช้ cache ไม่ encode ใหม่
ดู (1) top-1 ของ z-max มาจาก index ไหน, อยู่เอกสารเดียวกับเฉลยไหม (2) รูปการกระจายคะแนน: z ของอันดับ 1, จำนวน chunk ในเอกสารเฉลย
ใช้: ../paper_repro/.venv/Scripts/python.exe exp/05_rule_extend/diag_zmax.py
"""
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/05_rule_extend/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]
import sys
from pathlib import Path
import numpy as np
import torch
sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "paper_repro"))
import diag_late_qasper as dq  # noqa: E402
import neighbour_test as nt  # noqa: E402
from fusion_route import zsamp, pool_mask  # noqa: E402

OUT = {"diag": {}, "first_chunk": {}}  # เพิ่ม 2026-11-28: เก็บทุกตัวเลขที่พิมพ์ลง results/diag_zmax.json
for name, key in [("scientists", "J3"), ("physicists", "J3"), ("authors", "J3"), ("scientists", "J2s"), ("companies", "J3"), ("us_constitution", "J3")]:
    docs, qs = nt.ce.build(name)
    labels = np.array([c for x in docs for c in x["cids"]]); docid = np.array([c.rsplit("_", 1)[0] for c in labels])
    d = torch.load(dq.RES / "emb_cache" / f"heldoutB_{name}_{key}.pt")
    Q = d["Q"].to(dq.DEVICE); Sn, S2 = Q @ d["En"].to(dq.DEVICE).T, Q @ d["E2"].to(dq.DEVICE).T
    zn, z2 = zsamp(Sn), zsamp(S2)
    zm = torch.maximum(zn, z2)
    gi = np.array([int(np.where(labels == q["chunk_id"])[0][0]) for q in qs])
    t_n, t_2, t_m = Sn.argmax(1).cpu().numpy(), S2.argmax(1).cpu().numpy(), zm.argmax(1).cpu().numpy()
    from_naive = (zn.max(1).values > z2.max(1).values).cpu().numpy()
    ok2, okm = t_2 == gi, t_m == gi
    bad = ok2 & ~okm  # N2 ถูก แต่ z-max ผิด
    same_doc = docid[t_m[bad]] == docid[gi[bad]]
    gdoc_n = np.array([(docid == docid[g]).sum() for g in gi])
    # ความคล้ายของ chunk ในเอกสารเดียวกัน (N2 vs naive)
    def intra(E):
        E = torch.nn.functional.normalize(E.float(), dim=-1)
        sims = []
        for dd in set(docid):
            idx = np.where(docid == dd)[0]
            if len(idx) > 1:
                M = E[idx] @ E[idx].T
                sims.append(((M.sum() - len(idx)) / (len(idx) * (len(idx) - 1))).item())
        return np.mean(sims)
    print(f"{name:15s} {key}: chunks {len(labels)}, docs {len(set(docid))}, q {len(qs)} | top1 ถูก naive {np.mean(t_n == gi):.2f} N2 {ok2.mean():.2f} z-max {okm.mean():.2f}"
          f" | N2 ถูก z-max ผิด {bad.sum()} ข้อ: top-1 มาจาก naive {from_naive[bad].mean():.2f}, อยู่เอกสารเดียวกับเฉลย {same_doc.mean() if bad.any() else float('nan'):.2f}")
    print(f"     z อันดับ1 เฉลี่ย naive {zn.max(1).values.mean():.2f} N2 {z2.max(1).values.mean():.2f} | z ของเฉลยใน N2 {z2[torch.arange(len(gi)), torch.tensor(gi)].mean():.2f}"
          f" | cos ภายในเอกสาร naive {intra(d['En']):.3f} N2 {intra(d['E2']):.3f} | chunk/เอกสาร {gdoc_n.mean():.1f}")
    OUT["diag"][f"{name}/{key}"] = {
        "n_chunks": int(len(labels)), "n_docs": int(len(set(docid))), "n_q": int(len(qs)),
        "top1_naive": float(np.mean(t_n == gi)), "top1_N2": float(ok2.mean()), "top1_zmax": float(okm.mean()),
        "n2_right_zmax_wrong": int(bad.sum()), "bad_from_naive": float(from_naive[bad].mean()) if bad.any() else None,
        "bad_same_doc": float(same_doc.mean()) if bad.any() else None,
        "z_top1_naive": float(zn.max(1).values.mean()), "z_top1_N2": float(z2.max(1).values.mean()),
        "z_gold_N2": float(z2[torch.arange(len(gi)), torch.tensor(gi)].mean()),
        "cos_intra_naive": float(intra(d["En"])), "cos_intra_N2": float(intra(d["E2"])), "chunks_per_doc": float(gdoc_n.mean())}

print("\n-- ตรวจสมมติฐาน: top-1 ผิดของ z-max คือ chunk แรกของเอกสาร (มีชื่อ entity) หรือไม่")
for name, key in [("scientists", "J3"), ("physicists", "J3"), ("authors", "J3"), ("us-presidents", "J3"), ("companies", "J3"), ("dates", "J2s")]:
    docs, qs = nt.ce.build(name)
    labels = np.array([c for x in docs for c in x["cids"]]); pos = np.array([int(c.rsplit("_", 1)[1]) for c in labels])
    d = torch.load(dq.RES / "emb_cache" / f"heldoutB_{name}_{key}.pt")
    Q = d["Q"].to(dq.DEVICE); Sn, S2 = Q @ d["En"].to(dq.DEVICE).T, Q @ d["E2"].to(dq.DEVICE).T
    zm = torch.maximum(zsamp(Sn), zsamp(S2))
    gi = np.array([int(np.where(labels == q["chunk_id"])[0][0]) for q in qs])
    t_m, t_n, t_2 = zm.argmax(1).cpu().numpy(), Sn.argmax(1).cpu().numpy(), S2.argmax(1).cpu().numpy()
    wrong = t_m != gi
    print(f"{name:14s} {key}: z-max ผิด {wrong.sum()} ข้อ, ในนั้น top-1 เป็น chunk แรก {np.mean(pos[t_m[wrong]] == 0):.2f}"
          f" | เฉลยเป็น chunk แรก {np.mean(pos[gi] == 0):.2f} | naive top-1 เป็น chunk แรก {np.mean(pos[t_n] == 0):.2f}, N2 {np.mean(pos[t_2] == 0):.2f}")
    OUT["first_chunk"][f"{name}/{key}"] = {"zmax_wrong": int(wrong.sum()), "wrong_top1_first": float(np.mean(pos[t_m[wrong]] == 0)),
                                           "gold_first": float(np.mean(pos[gi] == 0)), "naive_top1_first": float(np.mean(pos[t_n] == 0)),
                                           "N2_top1_first": float(np.mean(pos[t_2] == 0))}
(dq.RES / "diag_zmax.json").write_text(__import__("json").dumps(OUT, indent=1, ensure_ascii=False), encoding="utf-8")
