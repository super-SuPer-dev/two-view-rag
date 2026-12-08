"""[นอกแผน] ภาพประกอบ (เชิงพรรณนา ไม่ใช่หลักฐานยืนยัน): chunk ถูกวางใน embedding space อย่างไร — naive / late ทั้งเอกสาร / N2

ชุด: ConTEB football (chunk ขาดบริบท, late ช่วย) และ NitiBench (chunk ครบในตัว, late ทำร้าย), jina-v3
naive / N2 = embedding ที่เก็บไว้ (emb_cache/<tag>.pt); late = คำนวณด้วย diag_late_qasper.late_pool แล้วเก็บ emb_cache/embviz_late_<tag>.pt
กติกาเลือกตัวอย่าง (ตั้งก่อนเห็นรูป ไม่เลือกเฉพาะที่สวย):
  เอกสาร = สุ่ม 6 ฉบับ (seed 0) จากเอกสารที่มี 8–40 chunk
  คำถาม  = สุ่ม 1 ข้อ (seed 0) จากคำถามที่ chunk เฉลยอยู่ใน 6 ฉบับนั้น (พิมพ์อันดับมัธยฐานของทุกข้อกลุ่มนี้ไว้เทียบว่าตัวอย่างเป็นตัวแทนแค่ไหน)
รูป (figs/):
  embviz_<ชุด>_pca.png   PCA 2 มิติ แยก fit ต่อวิธีบน chunk ของ 6 ฉบับ; สี + รูปจุด = เอกสาร; สเกลแกนเท่ากันทั้งสามช่อง; บอก % ความแปรผัน
  embviz_<ชุด>_query.png รูปเดียวกัน + คำถาม + chunk เฉลย + อันดับจริงในคลังเต็ม (คำนวณจากเต็มมิติ)
  embviz_cosine.png      การกระจายของ cosine ระหว่างคู่ chunk ในเอกสารเดียวกัน vs ต่างเอกสาร (สุ่มจากทั้งคลัง, เต็มมิติ)
ตรวจ: encode naive ของ 6 ฉบับใหม่ต้องตรงกับที่เก็บไว้ (cosine ≥ 0.999) ยืนยันว่าลำดับ chunk ตรงกัน
ผลตัวเลข: results/embed_viz.json

ใช้ (จาก std_rag_bench/, venv paper_repro):
  ../paper_repro/.venv/Scripts/python.exe exp/06_analysis/embed_viz.py encode   (GPU)
  ../paper_repro/.venv/Scripts/python.exe exp/06_analysis/embed_viz.py plot     (CPU)
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/06_analysis/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "paper_repro"))
import diag_late_qasper as dq  # noqa: E402
import local_ctx as lx  # noqa: E402

RES, CACHE, FIG = HERE / "results", HERE / "results" / "emb_cache", HERE / "figs"
SETS = {"football": "football_J3", "NitiBench": "niti_J3"}
METHODS = ("naive", "late", "N2")
N_DOC, MIN_C, MAX_C, N_PAIR = 6, 8, 40, 20000
COL = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#555555"]  # Okabe-Ito
MARK = ["o", "s", "^", "D", "v", "P"]


def data(name):
    """(ข้อความเอกสาร, ช่วง chunk, label ต่อ chunk, เฉลยต่อคำถาม)"""
    if name == "NitiBench":
        texts, csp = lx.niti_docs()
        labels = [s["idx"] for law in lx.NITI["laws"] for s in law["sections"]]
        gold = [q["gold"] for q in lx.NITI["questions"]]
    else:
        ce = lx.ce if hasattr(lx, "ce") else __import__("conteb_eval")
        ce.DATA = json.loads((dq.DATA / "conteb.json").read_text(encoding="utf-8"))
        docs, qs = ce.build(name)
        texts, csp = [d["text"] for d in docs], [d["spans"] for d in docs]
        labels = [c for d in docs for c in d["cids"]]
        gold = [q.get("gold", [q["chunk_id"]]) for q in qs]
    return texts, csp, labels, gold


def pick_docs(csp):
    ok = [i for i, s in enumerate(csp) if MIN_C <= len(s) <= MAX_C]
    assert len(ok) >= N_DOC, len(ok)
    return sorted(np.random.default_rng(0).choice(ok, N_DOC, replace=False).tolist())


def encode():
    import head_local as hl
    emb = hl.load("J3")
    for name, tag in SETS.items():
        texts, csp, labels, _ = data(name)
        L = torch.from_numpy(np.concatenate(dq.late_pool(emb, texts, csp))).float()
        En = torch.load(CACHE / f"{tag}.pt")["En"].float()
        assert L.shape == En.shape and len(labels) == len(En), (name, L.shape, En.shape, len(labels))
        start = np.cumsum([0] + [len(s) for s in csp])
        docs = pick_docs(csp)
        again = emb.encode([texts[d][a:b] for d in docs for a, b in csp[d]], task="passage").float()
        idx = [i for d in docs for i in range(start[d], start[d + 1])]
        cos = torch.nn.functional.cosine_similarity(again, En[idx])
        print(f"  {name}: late {tuple(L.shape)} | naive เทียบ cache cosine ต่ำสุด {cos.min():.5f}", flush=True)
        assert cos.min() > 0.999
        torch.save({"late": L, "cos_min": float(cos.min())}, CACHE / f"embviz_late_{tag}.pt")


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Tahoma", "DejaVu Sans"]
    FIG.mkdir(exist_ok=True)
    out, cos_data = {}, {}
    for name, tag in SETS.items():
        texts, csp, labels, gold = data(name)
        d = torch.load(CACHE / f"{tag}.pt")
        late = torch.load(CACHE / f"embviz_late_{tag}.pt")
        norm = lambda x: torch.nn.functional.normalize(x.float(), dim=-1).numpy()  # noqa: E731
        E = {"naive": norm(d["En"]), "late": norm(late["late"]), "N2": norm(d["E2"])}
        Q = norm(d["Q"])
        assert len(Q) == len(gold)
        doc_of = np.repeat(np.arange(len(csp)), [len(s) for s in csp])
        docs = pick_docs(csp)
        sub = np.where(np.isin(doc_of, docs))[0]
        lab = np.array(labels)
        qs = [i for i, g in enumerate(gold) if set(g) & set(lab[sub].tolist())]
        q = int(np.random.default_rng(0).choice(qs))

        def rank(m, qi):
            order = np.argsort(-(E[m] @ Q[qi]), kind="stable")
            return 1 + next(k for k, c in enumerate(order) if lab[c] in set(gold[qi]))

        R = {"docs": docs, "n_chunks": int(len(sub)), "n_docs_total": len(csp), "n_chunks_total": int(len(lab)),
             "query": q, "query_text": None, "n_queries_in_docs": len(qs), "pca_var_pct": {}, "rank": {}, "rank_median": {}, "cosine": {}}
        proj = {}
        for m in METHODS:
            X = E[m][sub]
            mu = X.mean(0)
            _, s, Vt = np.linalg.svd(X - mu, full_matrices=False)
            proj[m] = ((X - mu) @ Vt[:2].T, (Q[q] - mu) @ Vt[:2].T)
            R["pca_var_pct"][m] = round(float(100 * (s[:2] ** 2).sum() / (s ** 2).sum()), 1)
            R["rank"][m] = int(rank(m, q))
            R["rank_median"][m] = float(np.median([rank(m, i) for i in qs]))
        for kind in ("pca", "query"):
            pts = np.concatenate([proj[m][0] for m in METHODS] + ([np.stack([proj[m][1] for m in METHODS])] if kind == "query" else []))
            lo, hi = pts.min(0), pts.max(0)
            c, half = (lo + hi) / 2, 0.55 * float((hi - lo).max())
            fig, axes = plt.subplots(1, 3, figsize=(15, 6.0))
            for ax, m in zip(axes, METHODS):
                P, pq = proj[m]
                for j, doc in enumerate(docs):
                    sel = doc_of[sub] == doc
                    ax.scatter(P[sel, 0], P[sel, 1], c=COL[j], marker=MARK[j], s=34, alpha=0.8, label=f"เอกสาร {j + 1}")
                title = f"{m}  (PCA 2 แกนเก็บความแปรผัน {R['pca_var_pct'][m]}%)"
                if kind == "query":
                    g = np.array([lab[i] in set(gold[q]) for i in sub])
                    ax.scatter(P[g, 0], P[g, 1], s=230, facecolors="none", edgecolors="black", linewidths=2, label="chunk เฉลย")
                    ax.scatter(*pq, marker="*", s=320, c="#F0E442", edgecolors="black", label="คำถาม")
                    title = f"{m}  — อันดับจริงของเฉลย: {R['rank'][m]} จาก {len(lab):,}"
                ax.set_title(title, fontsize=11)
                ax.set_xlim(c[0] - half, c[0] + half); ax.set_ylim(c[1] - half, c[1] + half)
                ax.set_aspect("equal"); ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
            handles, names_ = axes[0].get_legend_handles_labels()
            fig.legend(handles, names_, loc="lower center", ncol=8, frameon=False)
            note = "ระยะใน 2 มิติเป็นภาพประมาณ" + (" — อันดับคำนวณจาก embedding เต็มมิติ" if kind == "query" else "")
            fig.suptitle(f"{name}: chunk ของ {N_DOC} เอกสาร ({len(sub)} chunk) · {note}", fontsize=13)
            fig.tight_layout(rect=(0, 0.12, 1, 0.95))
            fig.savefig(FIG / f"embviz_{name}_{kind}.png", dpi=170); plt.close(fig)
        # cosine เต็มมิติ: คู่ในเอกสารเดียวกัน vs ต่างเอกสาร จากทั้งคลัง
        rng = np.random.default_rng(0)
        multi = [i for i, s in enumerate(csp) if len(s) > 1]
        start = np.cumsum([0] + [len(s) for s in csp])
        weight = np.array([len(csp[i]) * (len(csp[i]) - 1) for i in multi], float)
        same = []
        for i in rng.choice(multi, N_PAIR, p=weight / weight.sum()):
            same.append(start[i] + rng.choice(len(csp[i]), 2, replace=False))
        same = np.array(same)
        diff = rng.integers(0, len(lab), (3 * N_PAIR, 2))
        diff = diff[doc_of[diff[:, 0]] != doc_of[diff[:, 1]]][:N_PAIR]
        cos_data[name] = {m: ((E[m][same[:, 0]] * E[m][same[:, 1]]).sum(1), (E[m][diff[:, 0]] * E[m][diff[:, 1]]).sum(1)) for m in METHODS}
        for m, (a, b) in cos_data[name].items():
            R["cosine"][m] = {"same_doc": round(float(a.mean()), 3), "diff_doc": round(float(b.mean()), 3), "gap": round(float(a.mean() - b.mean()), 3)}
        R["cos_min_vs_cache"] = round(late["cos_min"], 5)
        R.pop("query_text")
        out[name] = R
        print(name, json.dumps(R, ensure_ascii=False), flush=True)
    fig, axes = plt.subplots(len(SETS), 3, figsize=(15, 7.5), sharex=True)
    low = min(float(v.min()) for d_ in cos_data.values() for pair in d_.values() for v in pair)  # ไม่ตัดค่าต่ำทิ้ง
    bins = np.linspace(min(-0.1, low) - 0.01, 1.01, 100)
    for row, name in zip(axes, SETS):
        for ax, m in zip(row, METHODS):
            a, b = cos_data[name][m]
            ax.hist(a, bins, density=True, alpha=0.65, color="#0072B2", label="เอกสารเดียวกัน")
            ax.hist(b, bins, density=True, histtype="step", linewidth=1.6, color="#D55E00", label="ต่างเอกสาร")
            ax.set_title(f"{name} · {m}   (เฉลี่ย {a.mean():.2f} / {b.mean():.2f})", fontsize=11)
            ax.set_yticks([]); ax.set_xlabel("cosine")
    axes[0][0].legend(frameon=False)
    fig.suptitle("ความคล้ายของคู่ chunk (embedding เต็มมิติ)", fontsize=13)
    fig.tight_layout(); fig.savefig(FIG / "embviz_cosine.png", dpi=170); plt.close(fig)
    (RES / "embed_viz.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    {"encode": encode, "plot": plot}[sys.argv[1]]()
