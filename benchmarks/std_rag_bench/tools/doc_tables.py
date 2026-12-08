"""ตาราง markdown ที่สร้างจาก results/*.json — เรียกจากต้นฉบับด้วย {{table NAME k=v ...}} (ดู docs.py)

เพิ่มตารางใหม่: เขียนฟังก์ชันที่คืน string ของตาราง แล้วติด @table("ชื่อ"); อาร์กิวเมนต์มาเป็น string เสมอ
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[1]  # std_rag_bench/ (tools/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import json
import re
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results"
TABLES: dict = {}


def table(name):
    def deco(fn):
        TABLES[name] = fn
        return fn
    return deco


def J(name):
    return json.loads((RES / name).read_text(encoding="utf-8"))


def num(x, spec=".3f", sign=False):
    s = format(x, ("+" if sign else "") + spec)
    return s.replace("-", "−")


def md(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def bold_if(s, cond):
    return f"**{s}**" if cond else s


# ---------- R52: e2e_more.py ----------
E2E_LABEL = {"D-z": "D-z", "STD": "STD", "STD+ours": "STD + ours", "STD+ours+zR": "STD + ours + zR",
             "STD+ours+zN2R": "STD + ours + zN2R", "STD+ours+zsumN2": "STD + ours + zsumN2"}
SET_LABEL = {"squad": "squad (F1)", "insurance": "insurance (ตัวเลขตรง)", "covid-qa": "covid-qa (F1, {n} ข้อ)"}


@table("e2e_more")
def e2e_more(file="e2e_more_scores.json", main="STD+ours+zsumN2", ref2="STD+ours+zR"):
    """ชุด | แบบ | gold ใน top-5 | ตอบไม่ทราบ | คะแนน | เทียบ STD (95% CI) ดีขึ้น / แย่ลง"""
    S = J(file)
    rows = []
    for name, res in S.items():
        cfgs = [k for k in res if isinstance(res[k], dict)]
        best = max(res[c]["score"] for c in cfgs)
        for i, c in enumerate(cfgs):
            cmp = ""
            d = res.get(f"{c} − STD")
            if d:
                cmp = f"{num(d[0], sign=True)} ({num(d[1], sign=True)}, {num(d[2], sign=True)}) {d[3]} / {d[4]}"
            d2 = res.get(f"{c} − {ref2}")
            if c == main and d2:
                cmp += f"; เทียบ zR {num(d2[0], sign=True)} ({num(d2[1], sign=True)}, {num(d2[2], sign=True)}) {d2[3]} / {d2[4]}"
            if c == "STD":
                cmp = "–"
            r = res[c]
            rows.append([SET_LABEL.get(name, name).format(n=res["n"]) if i == 0 else "", bold_if(E2E_LABEL.get(c, c), c == main),
                         f"{r['gold_in_top5']:.2f}", f"{r['unknown']:.2f}", bold_if(num(r["score"]), r["score"] == best), cmp])
    return md(["ชุด", "แบบ", "gold ใน top-5", "ตอบไม่ทราบ", "คะแนน", "เทียบ STD (95% CI) ดีขึ้น / แย่ลง"], rows)


# ---------- R53: rerank_confirm.py ----------
RC_LABEL = {"STD": "STD", "STD+ours": "STD + ours", "STD+ours+zR": "STD + ours + zmax(c, h) = zR",
            "STD+ours+zN2R": "STD + ours + zmax(c, n2)", "STD+ours+zsumN2": "STD + ours + zsum(c, n2)"}


@table("rerank_confirm")
def rerank_confirm(file="rerank_confirm.json"):
    """แบบ | bge: เฉลี่ย, เทียบ STD ดีขึ้น/แย่ลง | gte: เฉลี่ย, เทียบ STD ดีขึ้น/แย่ลง"""
    S = J(file)["summary"]
    rr = list(S)
    rows = []
    for c in RC_LABEL:
        row = [RC_LABEL[c]]
        for r in rr:
            row.append(num(S[r][c], ".1f"))
            d = S[r].get(f"{c} − STD")
            row.append(f"{num(d['mean'], '.2f', True)}, {d['sig_up']} / {d['sig_down']}" if d else "–")
        rows.append(row)
    head = ["แบบ (22 ชุด, nDCG@10)"] + [x for r in rr for x in (f"{r} เฉลี่ย", f"{r} เทียบ STD: ต่าง, ดีขึ้น / แย่ลงมีนัยสำคัญ")]
    return md(head, rows)


@table("rerank_confirm_h")
def rerank_confirm_h(file="rerank_confirm.json"):
    """สมมติฐานที่ล็อก H1 / H2 + ผลตัดสินต่อ reranker"""
    S = J(file)["summary"]
    rows = []
    for r, s in S.items():
        h1, h2 = s["STD+ours+zsumN2 − STD"], s["STD+ours+zsumN2 − STD+ours+zR"]
        rows.append([r, f"{num(h1['mean'], '.2f', True)} ({h1['sig_up']} / {h1['sig_down']})",
                     f"{num(h2['mean'], '.2f', True)} ({h2['sig_up']} / {h2['sig_down']})", f"**{s['verdict']}**"])
    return md(["reranker", "H1: zsum(c, n2) − STD (ดีขึ้น / แย่ลง)", "H2: zsum(c, n2) − zmax(c, h) (ดีขึ้น / แย่ลง)", "ผลตัดสิน"], rows)


SHORT = {"STD": "STD", "STD+ours": "+ours", "STD+ours+zR": "zmax(c,h)", "STD+ours+zN2R": "zmax(c,n2)", "STD+ours+zsumN2": "zsum(c,n2)"}


@table("rerank_confirm_sets")
def rerank_confirm_sets(file="rerank_confirm.json", sets="", cfgs="STD,STD+ours+zR,STD+ours+zsumN2"):
    """ชุดที่เลือก (ว่าง = ทุกชุด) × แบบ × reranker (nDCG@10); ตัวหนา = สูงสุดของ reranker นั้น"""
    P = J(file)["per_set"]
    want = [k for k in sets.split(",") if k in P] or list(P)
    cs = cfgs.split(",")
    rr = list(next(iter(P.values())))
    rows = []
    for k in want:
        row = [k.split("|", 1)[1]]
        for r in rr:
            vals = [P[k][r][c]["nDCG@10"] for c in cs]
            row += [bold_if(num(v, ".1f"), v == max(vals)) for v in vals]
        rows.append(row)
    return md(["ชุด"] + [f"{r} {SHORT.get(c, c)}" for r in rr for c in cs], rows)


@table("e2e_more_compact")
def e2e_more_compact(cfgs="STD,STD+ours+zR,STD+ours+zsumN2", main="STD+ours+zsumN2"):
    """REPORT 5.1: ชุด × context ที่ส่งให้ LLM (chunk / n2) × แบบหลัก"""
    cs = cfgs.split(",")
    A, B = J("e2e_more_scores.json"), J("e2e_more_scores_n2.json")
    lab = {"squad": "squad (F1, {n})", "insurance": "ตอบตัวเลขถูก, {n}", "covid-qa": "covid-qa (F1, {n})"}
    lab["insurance"] = "insurance (ตอบตัวเลขถูก, {n})"
    rows = []
    for name in ["insurance", "squad", "covid-qa"]:
        for ctx, S in (("chunk", A), ("**หัว + ±32 + chunk**", B)):
            if name not in S:
                continue
            r = S[name]
            d = r.get(f"{main} − STD")
            cmp = f"{num(d[0], sign=True)} ({num(d[1], sign=True)}, {num(d[2], sign=True)}), ดีขึ้น {d[3]} / แย่ลง {d[4]}" if d else ""
            rows.append([lab[name].format(n=r["n"]) if ctx == "chunk" else "", ctx]
                        + [num(r[c]["score"]) if c in r else "" for c in cs] + [cmp])
    return md(["ชุด (คะแนน)", "context ที่ส่งให้ LLM"] + [E2E_LABEL.get(c, c) for c in cs] + [f"{E2E_LABEL[main]} เทียบ STD (95% CI)"], rows)


# ---------- R54: dense_ablation.py ----------
DA_LABEL = {"naive": "dense naive", "z": "dense z(naive, N2)", "n2only": "dense N2 ล้วน"}


@table("dense_ablation")
def dense_ablation(file="dense_ablation.json"):
    """มุมมองของ reranker × dense สามแบบ (nDCG@10 เฉลี่ย) + cand@50 + ก่อน rerank; ตัวหนา = สูงสุดของแถว"""
    S = J(file)["summary"]
    ds = list(S["mean"])

    def row(label, vals):
        return [label] + [bold_if(num(v, ".2f"), v == max(vals)) for v in vals]

    rows = [row(v, [S["mean"][d][v]["nDCG@10"] for d in ds]) for v in S["mean"][ds[0]]]
    rows += [row("ก่อน rerank: dense อย่างเดียว", [S["before_rerank"][d]["D"] for d in ds]),
             row("ก่อน rerank: BM25 + dense → RRF", [S["before_rerank"][d]["H"] for d in ds]),
             row("cand@50 (%)", [S["cand@50"][d] for d in ds])]
    return md([f"มุมมองของ reranker ({S['n_sets']} ชุด)"] + [DA_LABEL[d] for d in ds], rows)


@table("dense_ablation_q")
def dense_ablation_q(file="dense_ablation.json"):
    """คำถามหลักที่ล็อก + การวิเคราะห์เพิ่มเฉพาะคลังใหญ่"""
    S = J(file)["summary"]
    big = S["posthoc_large_corpus"]
    rows = []
    for q, x in S["primary"].items():
        b = big["primary"][q]
        rows.append([q, x["pair"].replace("z − ", "z − ").replace("n2only", "N2 ล้วน"), x["view"],
                     f"{num(x['mean'], '.2f', True)} ({x['sig_up']} / {x['sig_down']})", f"**{x['verdict']}**",
                     f"{num(b['mean'], '.2f', True)} ({b['sig_up']} / {b['sig_down']})"])
    return md(["ข้อ", "เทียบ", "reranker", f"{S['n_sets']} ชุด: ต่างเฉลี่ย (ดีขึ้น / แย่ลง)", "ผลตัดสินตามที่ล็อก",
               f"เพิ่มภายหลัง: {big['n_sets']} ชุดที่คลัง > {big['min_chunks_exclusive']} chunk"], rows)


@table("dense_ablation_sets")
def dense_ablation_sets(file="dense_ablation.json", view="c", sets=""):
    """ต่อชุด: จำนวน chunk, nDCG@10 และ cand@50 ของ dense สามแบบ, z − N2 ล้วน (95% CI)"""
    P = J(file)["per_set"]
    want = [k for k in sets.split(",") if k in P] or list(P)
    ds = ["naive", "z", "n2only"]
    rows = []
    for k in want:
        r = P[k]
        vals = [r[d][view]["nDCG@10"] for d in ds]
        x = r["diff"]["z − n2only"][view]
        rows.append([k.split("|", 1)[1], r["n_chunks"]] + [bold_if(num(v, ".1f"), v == max(vals)) for v in vals]
                    + [" / ".join(num(r["cand@50"][d], ".1f") for d in ds),
                       f"{num(x[0], '.1f', True)} ({num(x[1], '.1f', True)}, {num(x[2], '.1f', True)})"])
    return md(["ชุด", "chunk"] + [f"{DA_LABEL[d]} ({view})" for d in ds] + ["cand@50: naive / z / N2", "z − N2 ล้วน (95% CI)"], rows)


# ---------- R55: dense_role.py ----------
DR_P = {"P1": ("BM25 ทำหน้าที่แทน", "g(D, c) − g(H, c)"), "P2": ("มุมมอง chunk ของ reranker ทำหน้าที่แทน", "g(D, n2) − g(D, c)"),
        "P3": ("ถอดทั้งสองแล้วช่องว่างกลับมา", "g(D, n2)")}


@table("dense_role_p")
def dense_role_p(file="dense_role.json"):
    """ข้อที่ล็อก P1–P3: ส่วนต่างเฉลี่ย, จำนวนชุดที่ต่างอย่างมีนัยสำคัญ, ผ่านเกณฑ์ไหม (ทุกชุด และเฉพาะคลังใหญ่)"""
    S = J(file)["summary"]
    rows = []
    for p, (what, expr) in DR_P.items():
        row = [p, what, expr]
        for label in ("all", "large"):
            x = S[label]["contrast"][p]
            row.append(f"{num(x['mean'], '.2f', True)} ({x['sig_up']} / {x['sig_down']}) {'ผ่าน' if x['pass'] else 'ไม่ผ่าน'}")
        rows.append(row)
    return md(["ข้อ", "ทดสอบว่า", "ส่วนต่าง", f"{S['all']['n_sets']} ชุด (ดีขึ้น / แย่ลง)", f"{S['large']['n_sets']} ชุดคลังใหญ่"], rows)


@table("dense_role_pool")
def dense_role_pool(file="dense_role.json"):
    """ช่องว่าง g = z − N2 ล้วน (เฉลี่ยทุกชุด) และ cand@K ตามขนาดผู้สมัคร, มี / ไม่มี BM25"""
    S = J(file)["summary"]["all"]
    rows = []
    for src, lab in (("D", "D: dense อย่างเดียว"), ("H", "H: BM25 + dense")):
        for K in (10, 20, 50):
            gaps = [num(S["gap"][f"{src}|{v}|{K}"]["mean"], ".2f", True) for v in ("c", "n2", "zsum(c,n2)")]
            cz, cn = S["cand"][f"{src}|z|{K}"], S["cand"][f"{src}|n2only|{K}"]
            rows.append([lab, K] + gaps + [num(cz, ".1f"), num(cn, ".1f"), num(cz - cn, ".2f", True)])
    return md(["ผู้สมัคร", "K", "g ที่ c", "g ที่ n2", "g ที่ zsum(c,n2)", "cand@K z", "cand@K N2 ล้วน", "ต่าง"], rows)


@table("dense_role_sets")
def dense_role_sets(file="dense_role.json", sets=""):
    """ต่อชุด: g ที่ (D,c) (D,n2) (H,c) พร้อมเครื่องหมายนัยสำคัญ, ส่วนต่าง cand@50 และคำถามที่ N2 พลาด"""
    P = J(file)["per_set"]
    want = [k for k in sets.split(",") if k in P] or list(P)
    rows = []
    for k in want:
        r = P[k]

        def g(key, r=r):
            m, lo, hi = r["gap"][key]
            s = num(m, ".2f", True)
            return f"**{s}**" if lo > 0 or hi < 0 else s

        c, m = r["cand"], r["mechanism"]
        rows.append([k.split("|", 1)[1], g("D|c|50"), g("D|n2|50"), g("H|c|50"), num(c["D|z|50"] - c["D|n2only|50"], ".2f", True),
                     num(c["H|z|50"] - c["H|n2only|50"], ".2f", True), f"{m['n_lost']} / {m['lost_bm25_has']}"])
    return md(["ชุด", "g (D, c)", "g (D, n2)", "g (H, c)", "cand@50 z − N2: D", "cand@50 z − N2: H", "N2 พลาด / BM25 มีเฉลย"], rows)


# ---------- R56: dense_confirm_gte.py ----------
@table("dense_confirm_h")
def dense_confirm_h(file="dense_confirm_gte.json"):
    """ข้อที่ล็อก H1 / G / H2 ต่อ reranker: ส่วนต่างเฉลี่ย N2 ล้วน − z (95% CI), จำนวนชุดที่ต่าง, ผลตัดสิน"""
    R = J(file)
    rows = []
    for rname, s in R["summary"].items():
        v = s["verdict"]
        cell = {}
        for h, view in (("H1", "zsum(c,n2)"), ("H2", "c")):
            x = s["all"]["diff"][f"n2only − z|{view}"]
            cell[h] = f"{num(x['mean'], '.2f', True)} ({num(x['ci_lo'], '.2f', True)}, {num(x['ci_hi'], '.2f', True)}) {'ผ่าน' if v[h] else 'ไม่ผ่าน'}"
        x = s["all"]["diff"]["n2only − z|zsum(c,n2)"]
        rows.append([rname, cell["H1"], f"แย่สุด {num(x['worst'], '.2f', True)} ({x['worst_set'].split('|', 1)[1]}) {'ผ่าน' if v['G'] else 'ไม่ผ่าน'}",
                     cell["H2"], f"**{v['result']}**"])
    return md(["reranker", f"H1: zsum, ขอบล่าง CI > −{R['delta']}", f"G: ไม่มีชุดแย่เกิน {R['guard']} อย่างมีนัยสำคัญ", "H2: มุมมอง c", "ผลตัดสิน (H1 + G)"], rows)


@table("dense_confirm_level")
def dense_confirm_level(file="dense_confirm_gte.json"):
    """nDCG@10 เฉลี่ยของ dense สามแบบ × มุมมอง × reranker (ทุกชุด และคลังใหญ่)"""
    S = J(file)["summary"]
    ds = ["naive", "z", "n2only"]
    rows = []
    for rname in S:
        for label in ("all", "large"):
            g = S[rname][label]
            for v in ("c", "zsum(c,n2)"):
                vals = [g["level"][f"{d}|{v}"] for d in ds]
                rows.append([rname, f"{g['n_sets']} ชุด", v] + [bold_if(num(x, ".2f"), x == max(vals)) for x in vals])
    return md(["reranker", "ชุด", "มุมมอง"] + [DA_LABEL[d] for d in ds], rows)


@table("dense_confirm_sets")
def dense_confirm_sets(file="dense_confirm_gte.json", rr="gte", sets=""):
    """ต่อชุด: z, N2 ล้วน และส่วนต่าง (95% CI) ที่ zsum และ c"""
    R = J(file)
    P, D = R["per_set"][rr], R["summary"][rr]["all"]["diff"]
    want = [k for k in sets.split(",") if k in P] or list(P)
    rows = []
    for k in want:
        row = [k.split("|", 1)[1], P[k]["n_q"]]
        for v in ("zsum(c,n2)", "c"):
            m, lo, hi = D[f"n2only − z|{v}"]["per_set"][k]
            row += [num(P[k]["level"][f"z|{v}"], ".1f"), num(P[k]["level"][f"n2only|{v}"], ".1f"),
                    f"{num(m, '.2f', True)} ({num(lo, '.2f', True)}, {num(hi, '.2f', True)})"]
        rows.append(row)
    return md(["ชุด", "คำถาม", "z (zsum)", "N2 (zsum)", "ต่าง (95% CI)", "z (c)", "N2 (c)", "ต่าง (95% CI)"], rows)


# ---------- R57: pool_control.py ----------
PC_GROUP = {"main": "ConTEB (ชุดหลัก)", "E": "E: บริบทช่วย > 5 จุด", "other": "ไทย / เดนมาร์ก", "all": "ทั้งหมด"}


@table("pool_control")
def pool_control(file="pool_control.json"):
    """ค่าเฉลี่ยของ orig / pool / ctx / zpool ต่อกลุ่มการทดลอง และต่อโมเดล (ชุดหลัก)"""
    S = J(file)["summary"]

    def cell(x):
        return f"{num(x['mean'], '.2f', True)} ({x['sig_up']} / {x['sig_down']})"

    rows = [[PC_GROUP[g], S[g]["n"]] + [cell(S[g][n]) for n in ("orig", "pool", "ctx", "zpool")] for g in PC_GROUP]
    rows += [[f"ชุดหลัก: {m}", b["n"]] + [cell(b[n]) for n in ("orig", "pool", "ctx", "zpool")] for m, b in S["by_model"].items()]
    return md(["กลุ่ม", "การทดลอง", "orig = N2 − naive", "pool = naive-c − naive", "ctx = N2 − naive-c", "zpool = z(naive-c) − z(naive)"], rows)


@table("pool_control_sets")
def pool_control_sets(file="pool_control.json", sets=""):
    """การทดลองที่เลือก (คั่นด้วย ; ในรูป กลุ่ม|ชุด|โมเดล): คะแนน 5 แบบ และ pool (95% CI)"""
    R = J(file)["per_exp"]
    want = [k for k in sets.split(";") if k in R] or list(R)
    names = ["naive-all", "naive-c", "N2", "z-all", "z-c"]
    rows = []
    for k in want:
        r = R[k]
        m, lo, hi = r["diff"]["pool"]
        rows.append([r["set"].split(":")[0], r["model"]] + [num(r["score"][n], ".1f") for n in names]
                    + [f"{num(m, '.2f', True)} ({num(lo, '.2f', True)}, {num(hi, '.2f', True)})"])
    return md(["ชุด", "โมเดล", "naive", "naive-c", "N2", "z(naive, N2)", "z(naive-c, N2)", "pool (95% CI)"], rows)


# ---------- R63: chunk_robust.py ----------
CHUNK_LABEL = {"orig": "orig (ของชุดข้อมูล)", "fix64": "fix64 (token คงที่)", "fix128": "fix128", "fix256": "fix256", "fix512": "fix512",
               "over128": "over128 (ซ้อน 25%)", "over256": "over256 (ซ้อน 25%)", "sent3": "sent3 (3 ประโยค)", "sent5": "sent5",
               "para": "para (ย่อหน้า)", "rec256": "rec256 (recursive)", "struct": "struct (รวมหัวข้อ)", "tiling": "tiling (TextTiling)",
               "sem-fixed": "sem-fixed (ความหมาย)", "sem-adapt": "sem-adapt (ความหมาย)", "multi": "multi (สองขนาด RRF)", "parent": "parent (ค้นเล็ก คืนใหญ่)"}


@table("chunk_robust_configs")
def chunk_robust_configs(file="chunk_robust.json"):
    R = J(file)["per_config"]
    methods = ("naive", "P-text", "late", "N2", "z-max")
    rows = []
    for c, r in R.items():
        best = max(r["mean"][m] for m in methods)
        z = r["z-max − naive"]
        rows.append([CHUNK_LABEL[c]] + [bold_if(num(r["mean"][m], ".1f"), r["mean"][m] == best) for m in methods]
                    + [num(z["mean_missing"], ".1f", True), f"{num(z['worst'], '.1f', True)} ({z['worst_set']})", "ผ่าน" if r["Q1_pass"] else "ไม่ผ่าน"])
    return md(["การตัด"] + list(methods) + ["z-max − naive: ชุดขาดบริบท", "z-max − naive: แย่สุด (ชุด)", "Q1"], rows)


@table("chunk_robust_rules")
def chunk_robust_rules(file="chunk_robust.json"):
    R = J(file)
    n = len(R["per_config"])
    rows = [[m, f"{r['n_pass']} / {n}", num(r["worst"], ".1f", True)] for m, r in R["observations"]["rule_by_method"].items()]
    return md(["วิธี (เทียบ naive ของการตัดเดียวกัน)", "จำนวนการตัดที่ผ่านกติกา Q1", "ผลต่างแย่สุดจากทุกการตัด × ชุด"], rows)


@table("chunk_robust_sets")
def chunk_robust_sets(file="chunk_robust.json"):
    S = J(file)["observations"]["per_set"]
    rows = []
    for s, r in S.items():
        row = [s]
        for m in ("naive", "z-max"):
            v = r[m]
            row += [num(v["orig"], ".1f"), f"{num(v['min'], '.1f')} ({v['min_config']})", f"{num(v['max'], '.1f')} ({v['max_config']})"]
        rows.append(row)
    return md(["ชุด", "naive: orig", "naive: ต่ำสุด", "naive: สูงสุด", "z-max: orig", "z-max: ต่ำสุด", "z-max: สูงสุด"], rows)


# ---------- R64: chunk_rerank.py ----------
CR_PIPES = ("STD", "STD+ours", "STD+ours+zsumN2")


@table("chunk_rerank_configs")
def chunk_rerank_configs(file="chunk_rerank.json"):
    R = J(file)["per_config"]
    rows = []
    for c, r in R.items():
        best = max(r["mean"][p] for p in CR_PIPES)
        d = r["ours − STD"]
        tr = r["frac_trunc_mean"]
        rows.append([CHUNK_LABEL[c]] + [bold_if(num(r["mean"][p], ".1f"), r["mean"][p] == best) for p in CR_PIPES]
                    + [num(d["mean_missing"], ".1f", True), f"{num(d['worst'], '.1f', True)} ({d['worst_set']})",
                       "–" if tr is None else f"{100 * tr:.0f}%", "ผ่าน" if r["Q1_pass"] else "**ไม่ผ่าน**"])
    return md(["การตัด", "STD", "STD + ours", "STD + ours + zsum", "(zsum) − STD: ชุดขาดบริบท", "(zsum) − STD: แย่สุด (ชุด)",
               "คู่ที่ reranker ตัดท้าย (เฉลี่ย)", "Q1"], rows)


@table("chunk_rerank_same")
def chunk_rerank_same(file="chunk_rerank.json"):
    R = J(file)["observations"]["same_questions"]
    rows = [[CHUNK_LABEL[c], num(r["dense_naive_mean"], ".1f"), num(r["dense_zmax_mean"], ".1f"), num(r["STD_mean"], ".1f"), num(r["ours_mean"], ".1f"),
             num(r["dense_missing"], ".1f", True), num(r["pipeline_missing"], ".1f", True)] for c, r in R.items()]
    return md(["การตัด", "dense naive", "dense z-max", "STD", "STD + ours + zsum", "ช่องว่างชุดขาดบริบท: dense", "ช่องว่างชุดขาดบริบท: pipeline"], rows)


@table("chunk_rerank_sets")
def chunk_rerank_sets(file="chunk_rerank.json"):
    S = J(file)["observations"]["per_set"]
    rows = []
    for s, r in S.items():
        row = [s]
        for p in ("STD", "STD+ours+zsumN2"):
            v = r[p]
            row += [num(v["orig"], ".1f"), f"{num(v['min'], '.1f')} ({v['min_config']})", f"{num(v['max'], '.1f')} ({v['max_config']})"]
        rows.append(row)
    return md(["ชุด", "STD: orig", "STD: ต่ำสุด", "STD: สูงสุด", "zsum: orig", "zsum: ต่ำสุด", "zsum: สูงสุด"], rows)


# ---------- R65: chunk_rerank_ext.py ----------
@table("chunk_ext_dense")
def chunk_ext_dense(file="chunk_rerank_ext.json"):
    R = J(file)["per_config"]
    rows = []
    for c, r in R.items():
        m, a = r["mean"]["512"], r["A"]
        rows.append([CHUNK_LABEL[c], num(m["STD"], ".1f"), num(m["STD+zsum"], ".1f"), num(m["STD+ours+zsum"], ".1f"),
                     num(a["mean"], ".2f", True), f"{a['sig_up']} / {a['sig_down']}", "ใช่" if a["needed"] else "ไม่"])
    return md(["การตัด", "STD", "STD + zsum", "STD + ours + zsum", "ours − (STD + zsum)", "ชุดดีขึ้นชัด / แย่ลงชัด", "dense จำเป็น"], rows)


@table("chunk_ext_1024")
def chunk_ext_1024(file="chunk_rerank_ext.json"):
    R = J(file)["per_config"]
    rows = []
    for c, r in R.items():
        a, b = r["mean"]["512"], r["mean"]["1024"]
        d5, d1 = r["ours_vs_STD_512"], r["B"]
        f = r["frac_long_mean"]
        rows.append([CHUNK_LABEL[c], "–" if f is None else f"{100 * f:.0f}%", num(a["STD+ours+zsum"], ".1f"), num(b["STD+ours+zsum"], ".1f"), num(b["STD"], ".1f"),
                     f"{num(d5['worst'], '.1f', True)} ({d5['worst_set']})", f"{num(d1['worst'], '.1f', True)} ({d1['worst_set']})",
                     ("ผ่าน" if d5["pass"] else "**ไม่ผ่าน**") + " → " + ("ผ่าน" if d1["pass"] else "**ไม่ผ่าน**")])
    return md(["การตัด", "คู่ยาวเกิน 512", "ours: 512", "ours: 1024", "STD: 1024", "แย่สุดเทียบ STD: 512", "แย่สุดเทียบ STD: 1024", "Q1: 512 → 1024"], rows)


@table("chunk_ext_sets")
def chunk_ext_sets(file="chunk_rerank_ext.json", configs="fix512,para"):
    R = J(file)["per_set"]
    rows = []
    for c in configs.split(","):
        for s, v in R.items():
            x = v["configs"][c]
            rows.append([c, s] + [num(x[L][p], ".1f") for p in ("STD", "STD+ours+zsum") for L in ("512", "1024")])
    return md(["การตัด", "ชุด", "STD: 512", "STD: 1024", "ours: 512", "ours: 1024"], rows)


# ---------- REPORT ภาคผนวก: หัวข้อ → สคริปต์ → ไฟล์ผล → log (จาก meta ของ docs_src) ----------
@table("appendix")
def appendix():
    import docs
    root = Path(__file__).resolve().parents[1]
    where = {p.name: p.relative_to(root).as_posix() for p in (root / "exp").rglob("*.py")}
    logs = sorted(p.name for p in (root / "logs").glob("*.txt"))
    stems = sorted({p[:-3] for p in where}, key=len, reverse=True)
    owner = {lname: next((s for s in stems if lname.startswith(s + "_")), None) for lname in logs}  # สคริปต์ชื่อยาวสุดที่ตรง
    rows = []
    for fn, r, title, meta in docs.sections():
        if r is None:
            continue
        body = (docs.RSRC / fn).read_text(encoding="utf-8")
        scripts = [x.strip() for x in meta.get("scripts", "").split(",") if x.strip()]
        res = [x.strip() for x in meta.get("results", "").split(",") if x.strip()]
        lg = sorted({lname for lname in logs if owner[lname] in {sc[:-3] for sc in scripts}} | {lname for lname in logs if re.search(r"(?<![\w.])" + re.escape(lname), body)} | {x.strip() for x in meta.get("logs", "").split(",") if x.strip()})
        short = re.sub(r"\s*\(`.*$", "", title).replace("[นอกแผน] ", "")
        rows.append([f"R{r}", short[:70], ", ".join(f"`{where.get(sc, sc)}`" for sc in scripts) or "–",
                     ", ".join(f"`{x}`" for x in res) or "–", ", ".join(f"`{x}`" for x in lg) or "–"])
    return md(["R", "หัวข้อ", "สคริปต์", "ผล (`results/`)", "log (`logs/`)"], rows)


import doc_tables_report  # noqa: E402,F401  ตารางของ REPORT (ลงทะเบียนเข้า TABLES)
