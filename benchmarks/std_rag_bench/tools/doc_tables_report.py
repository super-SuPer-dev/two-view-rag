"""ตารางของ REPORT.md ที่คำนวณจาก results/*.json (ค่าเฉลี่ยข้ามชุด, ส่วนต่าง, จำนวนชุดที่ดีขึ้น / แย่ลงมีนัยสำคัญ)

ลงทะเบียนเข้า doc_tables.TABLES (doc_tables import ไฟล์นี้ท้ายไฟล์); ชื่อแถว / ป้ายเป็นส่วนแสดงผล ตัวเลขทุกตัวมาจาก JSON
"""
from __future__ import annotations

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[1]  # std_rag_bench/ (tools/)
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

from doc_tables import J, bold_if, md, num, table  # noqa: E402


def short(key):
    """'A|covid-qa' → 'covid-qa', 'D|narrative_qa_non_0:train' → 'narrative_qa_non_0'"""
    return key.split("|", 1)[-1].split(":train")[0]


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def per_set_diff(P, a, b, metric="nDCG@10"):
    return {k: P[k][a][metric] - P[k][b][metric] for k in P if isinstance(P[k], dict) and a in P[k] and b in P[k]}


def sig(P, a, b):
    """(ดีขึ้น, แย่ลง) มีนัยสำคัญ จาก CI ที่เก็บไว้ใน key 'a − b' (หรือ 'b − a' กลับด้าน); None ถ้าไม่มี CI"""
    up = dn = 0
    found = False
    for k, v in P.items():
        if not isinstance(v, dict):
            continue
        if f"{a} − {b}" in v:
            _, lo, hi = v[f"{a} − {b}"][:3]
        elif f"{b} − {a}" in v:
            lo, hi = -v[f"{b} − {a}"][2], -v[f"{b} − {a}"][1]
        else:
            continue
        found = True
        up += lo > 0
        dn += hi < 0
    return (up, dn) if found else None


# ---------- REPORT 5.1 [R48]: ค่าเฉลี่ย 22 ชุด ----------
R48_ROWS = [("D-naive", "dense naive", False), ("D-z", "dense z(naive, N2)", False), ("STD", "**STD** (มาตรฐาน: hybrid + rerank)", False),
            ("STD+ours", "STD + ours (ที่ dense)", False), ("STD+ctxR", "STD + ctxR", False), ("STD+zR", "STD + zR", False),
            ("STD+ours+zR", "**STD + ours + zR**", True)]


@table("r48_summary")
def r48_summary(file="std_pipeline.json"):
    P = J(file)
    rows = []
    for cfg, lab, bold in R48_ROWS:
        m = mean(P[k][cfg]["nDCG@10"] for k in P)
        if cfg == "STD":
            rows.append([lab, num(m, ".1f"), "–", "–", "–"])
            continue
        d = per_set_diff(P, cfg, "STD")
        s = sig(P, cfg, "STD")
        worst = min(d, key=d.get)
        best = max(d, key=d.get)
        w = f"{num(d[worst], '.1f', True)} ({short(worst)})"
        if d[best] > 10:  # แสดงชุดที่ดีสุดเมื่อแกว่งมาก (เช่น dense อย่างเดียว)
            w += f"; ดีสุด {num(d[best], '.1f', True)} ({short(best)})"
        cells = [num(m, ".1f"), num(mean(d.values()), ".1f", True), f"{s[0]} / {s[1]}" if s else "", w if s else ""]
        if not s:
            cells = [num(m, ".1f"), "", "", ""]
        rows.append([lab] + [bold_if(c, bold) if c and i < 3 else c for i, c in enumerate(cells)])
    return md(["pipeline (ค่าเฉลี่ย 22 ชุด)", "nDCG@10", "ส่วนต่างจาก STD", "ดีขึ้น / แย่ลง มีนัยสำคัญ", "แย่สุด"], rows)


# ---------- REPORT 5.1 [R48]: ครบวงจร 120 คำถาม ----------
@table("r48_e2e")
def r48_e2e(file="std_pipeline_scores.json", cfgs="D-z,STD,STD+ours+ctxR,STD+ours+zR"):
    S = J(file)
    lab = {"D-z": "dense z(naive, N2)", "STD": "STD", "STD+ours+ctxR": "STD + ours + ctxR", "STD+ours+zR": "STD + ours + zR"}
    sets = [("football", "football support F1 (ไม่ทราบ)"), ("covid-qa", "covid-qa F1"), ("niti", "NitiBench F1")]
    cs = cfgs.split(",")
    best = {s: max(S[s][c]["score"] for c in cs) for s, _ in sets}
    rows = []
    for c in cs:
        row = [lab.get(c, c)]
        for s, _ in sets:
            r = S[s][c]
            cell = bold_if(num(r["score"]), r["score"] == best[s])
            if s == "football":
                cell += f" ({100 * r['unknown']:.0f}%)"
            d = S[s].get(f"{c} − STD")
            if d:
                sg = d[1] > 0 or d[2] < 0
                txt = f"{num(d[0], sign=True)} " + ("มีนัยสำคัญ" if sg else "ns")
                cell += ", " + bold_if(txt, d[2] < 0)  # แย่ลงมีนัยสำคัญ = ตัวหนา ให้เห็นชัด
            row.append(cell)
        rows.append(row)
    return md([""] + [h for _, h in sets], rows)


# ---------- REPORT 5.1 [R49]: ±32 ที่ reranker ----------
R49_ROWS = [("STD+ours+zR", "STD + ours + zR (ข้างบน)", False, False), ("STD+nbR", "STD + rerank ด้วย ±32 + chunk อย่างเดียว", False, False),
            ("STD+ours+zN2R", "**STD + ours + z(chunk, หัว + ±32 + chunk)** (ล็อก)", False, True),
            ("STD+ours+zR3", "STD + ours + z(chunk, หัว + chunk, ±32 + chunk) (สำรวจ)", True, True)]


@table("r49_pm32")
def r49_pm32(file="std_pipeline2.json", ins="A|insurance"):
    P = J(file)
    best_n = max(mean(P[k][c]["nDCG@10"] for k in P) for c, *_ in R49_ROWS)
    best_r = max(mean(P[k][c]["Recall@5"] for k in P) for c, *_ in R49_ROWS)
    best_i = max(P[ins][c]["nDCG@10"] for c, *_ in R49_ROWS)
    rows = []
    for c, lab, _, vs_zr in R49_ROWS:
        n, r = mean(P[k][c]["nDCG@10"] for k in P), mean(P[k][c]["Recall@5"] for k in P)
        s = sig(P, c, "STD")
        ex = ""
        if vs_zr:
            d = per_set_diff({k: v for k, v in P.items() if k != ins}, c, "STD+ours+zR")
            ex = num(mean(d.values()), ".2f", True)
        elif c == "STD+ours+zR":
            ex = "–"
        rows.append([lab, bold_if(num(n, ".1f"), n == best_n), bold_if(num(r, ".1f"), r == best_r), f"{s[0]} / {s[1]}",
                     bold_if(num(P[ins][c]["nDCG@10"], ".1f"), P[ins][c]["nDCG@10"] == best_i), ex])
    return md(["pipeline (22 ชุด)", "nDCG@10", "Recall@5", "เทียบ STD: ดีขึ้น / แย่ลง", short(ins), "ไม่นับ insurance เทียบ STD+ours+zR"], rows)


# ---------- REPORT 5.1 [R51]: รวมคะแนน reranker ----------
@table("r51_fusion")
def r51_fusion(pipe="std_pipeline2.json", fusion="rerank_fusion.json"):
    P = J(pipe)
    F = {r["key"]: r for r in J(fusion)}
    zsum = {k: F[k]["zsum(c,n2)"] for k in F}
    std = {k: P[k]["STD"]["nDCG@10"] for k in P}
    rows_def = [("D-z", "dense z(naive, N2) อย่างเดียว"), ("STD", "STD"), ("STD+ours+zR", "STD + ours + zR = zmax(c, h)"),
                ("STD+ours+zN2R", "STD + ours + zmax(c, หัว + ±32) (ล็อกใน R49)"), ("zsum", "**STD + ours + zsum(c, หัว + ±32)** (สำรวจ)")]
    val = {c: ({k: P[k][c]["nDCG@10"] for k in P} if c != "zsum" else zsum) for c, _ in rows_def}
    best = {k: max(val[c][k] for c in val if c != "D-z") for k in ("A|football", "A|insurance")}
    rows = []
    for c, lab in rows_def:
        v = val[c]
        m = mean(v.values())
        vs_std = "–" if c == "STD" else num(mean(v[k] - std[k] for k in std), ".1f", True)
        if c in ("STD+ours+zN2R", "zsum"):  # CI ต่อชุดจาก rerank_fusion.json [R51] (ชุด bootstrap เดียวกันทั้งสองแถว)
            key = {"STD+ours+zN2R": "zmax(c,n2)", "zsum": "zsum(c,n2)"}[c] + " − zmax(c,h)"
            up = sum(F[k][key][1] > 0 for k in F)
            dn = sum(F[k][key][2] < 0 for k in F)
            vz = f"{up} / {dn}"
        else:
            vz = "–" if c == "STD+ours+zR" else ""
        bold = c == "zsum"
        rows.append([lab, bold_if(num(m, ".1f"), bold), bold_if(vs_std, bold), bold_if(vz, bold),
                     bold_if(num(v["A|football"], ".1f"), c != "D-z" and v["A|football"] == best["A|football"]), num(v["A|insurance"], ".1f"),
                     f"{num(v['C|WangchanX'], '.1f')} / {num(v['A|NitiBench'], '.1f')}"])
    return md(["pipeline (22 ชุด, nDCG@10)", "เฉลี่ย", "เทียบ STD", "เทียบ STD + ours + zR: ดีขึ้น / แย่ลง", "football", "insurance", "ชุดไทย (WangchanX / NitiBench)"], rows)


# ---------- REPORT 5 [R26]: 60 คำถาม + ตรวจด้วยคน ----------
M3 = ["naive", "N2", "z-max"]


def triple(vals, spec, best=max):
    """'a / b / c' โดยตัวหนาตัวที่ดีที่สุด (เท่ากันได้หลายตัว) — ค่าที่ปัดแล้วใช้ตัดสิน"""
    s = [num(v, spec) for v in vals]
    b = best(s, key=float)
    return " / ".join(bold_if(x, x == b) for x in s)


@table("r26_e2e")
def r26_e2e(file="e2e_scores.json", review="e2e_manual_review.json"):
    S, R = J(file), J(review)
    lab = {"football": "ConTEB football (chunk ขาดชื่อนักเตะ)", "covid-qa": "ConTEB covid-qa (chunk ครบในตัว)", "niti": "NitiBench (chunk ครบในตัว)"}
    rows = []
    for k in ["football", "covid-qa", "niti"]:
        f1 = triple([S[k][m]["f1"] for m in M3], ".3f") if "f1" in S[k]["naive"] else "– (ไม่มีคำตอบอ้างอิง)"
        cor = triple([R[k][m]["correct"] for m in M3], ".0f")
        rows.append([lab[k], triple([S[k][m]["gold_in_top5"] for m in M3], ".2f"), f"{cor} จาก {R[k]['n_differ']}", f1])
    return md(["ชุด", "gold ใน top-5 (naive / N2 / z-max)", "ตอบถูก จากข้อที่คำตอบต่างกัน (naive / N2 / z-max)", "token F1 (naive / N2 / z-max)"], rows)


# ---------- REPORT 5 [R37]: 120 คำถามใหม่ ----------
@table("r37_e2e")
def r37_e2e(file="e2e_big_scores.json"):
    S = J(file)
    lab = {"football": "football", "covid-qa": "covid-qa", "niti": "NitiBench"}
    rows = []
    for k in ["football", "covid-qa", "niti"]:
        d = S[k]["z-max − naive"]
        txt = f"{num(d[0], sign=True)} ({num(d[1], sign=True)}, {num(d[2], sign=True)})"
        rows.append([lab[k], triple([S[k][m]["gold_in_top5"] for m in M3], ".2f"), triple([S[k][m]["unknown"] for m in M3], ".2f", min),
                     triple([S[k][m]["score"] for m in M3], ".3f"), bold_if(txt, d[1] > 0)])
    return md(["ชุด", "gold ใน top-5 (naive / N2 / z-max)", "ตอบไม่ทราบ (naive / N2 / z-max)", "คะแนน (naive / N2 / z-max)", "z-max − naive (95% CI)"], rows)


# ---------- REPORT 6.1 [R28]: InSeNT ----------
# ของเรา: (ไฟล์, path, ป้าย) ต่อชุด — ค่าที่ดีที่สุดของ jina-v3 (narrative-qa ใช้ J2s เพราะ J3 ไม่ได้รันชุดนี้)
R28_OURS = {"football": ("prefix_baseline.json", ["ConTEB football / J3", "N2"], "N2 / z-max"),
            "insurance": ("prefix_baseline.json", ["ConTEB insurance / J3", "N2"], "N2"),
            "geography": ("fusion2.json", ["geography_J3", "N2"], "N2"),
            "covid-qa": ("prefix_baseline.json", ["ConTEB covid-qa / J3", "z(n,N2)"], "z-max"),
            "narrative-qa": ("prefix_baseline.json", ["ConTEB narrative-qa / J2s", "z(n,N2)"], "z-max, J2s")}


@table("r28_insent")
def r28_insent(file="insent_eval_p1_e0.json", paper="paper_reported.json"):
    S, P = J(file), J(paper)["conti2025_insent"]["InSeNT"]
    rows = []
    for k, (f, path, lab) in R28_OURS.items():
        ours = J(f)
        for p in path:
            ours = ours[p]
        better_naive = S[k]["InSeNT-naive"] > S[k]["InSeNT-late"] + 1  # แสดงแบบ naive เมื่อดีกว่าชัด (> 1 จุด)
        rel = num(S[k]["InSeNT-late"], ".1f") + (f" (แบบ naive {num(S[k]['InSeNT-naive'], '.1f')})" if better_naive else "")
        best = ours > max(S[k]["InSeNT-late"], S[k]["InSeNT-naive"])  # ตัวหนา = ชนะ InSeNT ทั้งสองแบบ
        rows.append([k, rel, num(P[k], ".1f"), bold_if(num(ours, ".1f"), best) + f" ({lab})"])
    return md(["ConTEB", "InSeNT ที่ปล่อยมา (ข้อมูลเดียวกับเรา)", "InSeNT ใน paper", "ของเรา (jina-v3, ไม่ train)"], rows)


# ---------- REPORT 4.1 [R19, R27, R30]: แยกส่วนประกอบของบริบท (19 การทดลอง กลุ่ม A) ----------
R27_ORDER = ["BEIR NFCorpus fixed / J2s", "BEIR NFCorpus sentences / J2s", "BEIR SciFact fixed / J2s", "BEIR SciFact sentences / J2s",
             "BEIR SciFact fixed / J3", "ConTEB football / J2s", "ConTEB football / ME5", "ConTEB football / J3", "ConTEB geography / J2s",
             "ConTEB geography / ME5", "ConTEB insurance / J2s", "ConTEB insurance / ME5", "ConTEB insurance / J3", "ConTEB covid-qa / J2s",
             "ConTEB covid-qa / ME5", "ConTEB covid-qa / J3", "ConTEB narrative-qa / J2s", "NitiBench / ME5", "NitiBench / J3"]
R27_COLS = ["naive", "late", "P-text", "P-pool", "N2", "z(n,N2)", "z(n,P-pool)"]


def r27_late(key):
    """late chunking ทั้งเอกสารของแถวนั้น: BEIR จาก fusion2.json, ConTEB / NitiBench จาก head_local.json; mE5 ไม่มี (None)"""
    ds, model = key.rsplit(" / ", 1)
    if model == "ME5":
        return None
    if ds.startswith("BEIR"):
        _, name, chunking = ds.split()
        return J("fusion2.json")[f"beir_{name}_{model}_{chunking}"]["full_late"]
    if ds == "NitiBench":
        return 100 * J("head_local.json")[f"niti_{model}"]["ทั้งเอกสาร"]["score"]
    return J("head_local.json")[f"conteb_{ds.split()[1]}_{model}"]["ทั้งเอกสาร"]["score"]


@table("r27_prefix")
def r27_prefix():
    P, Z = J("prefix_baseline.json"), J("zpool.json")["A"]
    vals = {}
    for k in R27_ORDER:
        v = {c: P[k][c] for c in ("naive", "P-text", "P-pool", "N2", "z(n,N2)")}
        v["late"], v["z(n,P-pool)"] = r27_late(k), Z[k]["z(n,P-pool)"]
        vals[k] = v

    def row(label, model, v):
        s = {c: (num(v[c], ".1f") if v[c] is not None else "–") for c in R27_COLS}
        best = max(float(x) for x in s.values() if x != "–")
        return [label, model] + [bold_if(s[c], s[c] != "–" and float(s[c]) == best) for c in R27_COLS]
    rows = []
    for k in R27_ORDER:
        ds, model = k.rsplit(" / ", 1)
        rows.append(row(ds, {"ME5": "mE5"}.get(model, model), vals[k]))
    for label, keys in ((f"**ค่าเฉลี่ย {len(R27_ORDER)}**", R27_ORDER),
                        (None, [k for k in R27_ORDER if "insurance" not in k])):
        avg = {c: (mean(vals[k][c] for k in keys) if c != "late" else None) for c in R27_COLS}
        rows.append(row(label or f"ค่าเฉลี่ยไม่รวม insurance ({len(keys)})", "", avg))
    return md(["ชุด", "โมเดล", "naive", "late", "P-text", "P-pool", "N2", "z(n, N2)", "z(n, P-pool)"], rows)


# ---------- REPORT 4.2 [R22]: เสียเทียบ max(naive, N2) ของวิธีรวมคะแนน ----------
def regret(P, m, a="naive", b="N2"):
    """[เสียเฉลี่ย, เสียมากสุด] ของ m เทียบ max(a, b) ต่อชุด"""
    r = [max(v[a], v[b]) - v[m] for v in P.values() if isinstance(v, dict) and m in v]
    return mean(r), max(r)


@table("r22_regret")
def r22_regret(file="fusion3.json"):
    P = {k: v for k, v in J(file).items() if isinstance(v, dict) and "naive" in v}
    rows = []
    for lab, ms, bold in (("naive อย่างเดียว", ["naive"], False), ("N2 อย่างเดียว", ["N2"], False), ("max (cosine ตรงๆ)", ["max"], False),
                          ("sum / z-sum / RRF", ["sum", "z-sum", "rrf"], False), ("**z-max**", ["z-max"], True)):
        rs = [regret(P, m) for m in ms]
        rows.append([lab, bold_if(" / ".join(num(r[0], ".1f") for r in rs), bold), bold_if(" / ".join(num(r[1], ".1f") for r in rs), bold)])
    return md(["วิธี", "เสียเฉลี่ย", "เสียมากสุด"], rows)


# ---------- REPORT 4.5 [R34]: กลุ่ม D ----------
@table("r34_groupD")
def r34_groupD(file="groupD.json"):
    S = J(file)["summary"]
    rows = []
    for m, lab in (("naive", "naive"), ("N2", "N2"), ("P-pool", "P-pool"), ("z(n,N2)", "**z(naive, N2)**"), ("z(n,Pp,N2)", "z(naive, P-pool, N2)")):
        s = S[m]
        bold = m == "z(n,N2)"
        w = "0" if s["worst_vs_naive"] == 0 else num(s["worst_vs_naive"], ".1f")
        cells = [num(s["mean"], ".1f"), f"{num(s['regret'][0], '.2f')} / {num(s['regret'][1], '.2f')}", w]
        rows.append([lab] + [bold_if(c, bold) for c in cells])
    return md(["วิธี", "ค่าเฉลี่ย", "เสียเทียบ max(naive, N2) เฉลี่ย / มากสุด", "แย่กว่า naive สุด"], rows)


# ---------- REPORT 4.5 [R35]: CRAwLeR-DK ----------
@table("r35_crawler")
def r35_crawler(file="crawler_eval.json"):
    S = J(file)
    meths = [("naive", "naive"), ("±32", "±32 อย่างเดียว"), ("P-pool", "P-pool"), ("N2", "N2"), ("z(n,N2)", "z(naive, N2)")]
    best = {mdl: max(S[mdl][m]["ndcg10"] for m, _ in meths) for mdl in ("J3", "ME5")}
    rows = []
    for m, lab in meths:
        cells = []
        for mdl in ("J3", "ME5"):
            v = S[mdl][m]
            cells.append(bold_if(f"{num(v['ndcg10'], '.1f')} / {num(v['recall10'], '.1f')}", v["ndcg10"] == best[mdl]))
        rows.append([lab] + cells)
    return md(["วิธี", "J3 nDCG@10 / R@10", "mE5 nDCG@10 / R@10"], rows)


# ---------- REPORT 4.7 [R44, R45]: เลือกวิธีระดับคลังด้วย first_gap ----------
def rule_stats(D, tau):
    """ค่าเฉลี่ย / เสียเทียบ max(naive, N2) เฉลี่ย, มากสุด / แย่กว่า naive สุด ของ z และของกฎ (first_gap ≥ τ → re-N2)"""
    ks = [k for k in D if isinstance(D[k], dict) and "score" in D[k]]

    def st(pick):
        v = [D[k]["score"][pick(k)] for k in ks]
        reg = [max(D[k]["score"]["naive"], D[k]["score"]["N2"]) - D[k]["score"][pick(k)] for k in ks]
        wv = [D[k]["score"][pick(k)] - D[k]["score"]["naive"] for k in ks]
        return mean(v), mean(reg), max(reg), min(wv)
    rule = lambda k: "re-N2" if D[k]["stats"]["first_gap"] >= tau else "z"  # noqa: E731
    return len(ks), st(lambda k: "z"), st(rule)


@table("r44_rule")
def r44_rule(tau="0.30"):
    t = float(tau)
    rows = []
    for f, lab in (("corpus_select.json", "การทดลองเดิม [R44]"), ("validate_rule.json", "การทดลองกับโมเดลใหม่ (กฎล็อกก่อนรัน) [R45]")):
        n, z, r = rule_stats(J(f), t)
        rule_lab = "**กฎ** (τ เลือกหลังเห็นทุกชุด)" if "R44" in lab else "**กฎ**"
        rows.append([f"{n} {lab}", "z(naive, N2)", num(z[0], ".1f"), f"{num(z[1], '.2f')} / {num(z[2], '.1f')}", num(z[3], ".1f")])
        rows.append(["", rule_lab, bold_if(num(r[0], ".1f"), True), bold_if(f"{num(r[1], '.2f')} / {num(r[2], '.1f')}", True), num(r[3], ".1f")])
    return md(["ชุดการทดลอง", "วิธี", "ค่าเฉลี่ย", "เสียเฉลี่ย / มากสุด", "แย่กว่า naive สุด"], rows)


R45_EDGE = [("jina-v2-base physicists", "validate_rule.json", "B|physicists|J2b"), ("nomic v1 mldr", "validate_rule.json", "C|mldr-conteb-eval|Nom"),
            ("jina-v3 mldr", "corpus_select.json", "C|mldr|J3")]


@table("r45_edge")
def r45_edge():
    rows = []
    for lab, f, k in R45_EDGE:
        d = J(f)[k]
        g = d["score"]["re-N2"] - d["score"]["z"]
        rows.append([lab, num(d["stats"]["first_gap"], ".3f"), f"{num(g, '.1f', True)} ({'ควรเปลี่ยน' if g > 0 else 'ห้ามเปลี่ยน'})"])
    return md(["ชุด", "first_gap", "ถ้าเปลี่ยนเป็น re-N2"], rows)


# ---------- REPORT 3.1 [R3–R5]: late ทั้งเอกสารทำร้ายเมื่อ chunk ครบในตัว ----------
def _group(vals, spec=".3f"):
    return " / ".join(num(v, spec) for v in vals)


@table("r3_harm")
def r3_harm():
    para = {r["mode"]: r for r in J("chunking_qasper.json")["rows"] if r["chunker"] == "paragraph (มาตรฐาน)"}
    Q, N, H = J("diag_late_qasper.json"), J("diag_late_niti_models.json"), J("head_local.json")
    spec = [("Qasper paragraph, EvRecall@500", "J3", [para["naive"]["EvRecall@500"]], [para["late"]["EvRecall@500"]]),
            ("Qasper MRR@10 (paper สั้น)", "J2s / J2b / J3", [Q[m]["naive"]["short"]["MRR@10"] for m in ("J2s", "J2b", "J3")],
             [Q[m]["late-paper"]["short"]["MRR@10"] for m in ("J2s", "J2b", "J3")]),
            ("NitiBench มาตรา, MRR@10", "J3", [H["niti_J3"]["naive"]["score"]], [H["niti_J3"]["ทั้งเอกสาร"]["score"]]),
            ("NitiBench กฎหมายสั้น (ใส่ window เดียวได้ทั้งฉบับ)", "J3 / mE5", [N[m]["short"]["naive"]["MRR@10"] for m in ("J3", "ME5")],
             [N[m]["short"]["late-law"]["MRR@10"] for m in ("J3", "ME5")])]
    rows = []
    for lab, model, nv, lt in spec:
        nb, lb = all(a > b for a, b in zip(nv, lt)), all(b > a for a, b in zip(nv, lt))  # ตัวหนาทั้งกลุ่มเมื่อชนะทุกโมเดล
        rows.append([lab, model, bold_if(_group(nv), nb), bold_if(_group(lt), lb)])
    return md(["ชุด", "โมเดล", "naive", "late ทั้งเอกสาร"], rows)


@table("r4_mechanism")
def r4_mechanism(file="diag_late_niti.json", part="short (<= 8,192 token)"):
    D = J(file)[part]
    order = [("late-self", "มาตราตัวเอง"), ("late-neighbors", "±1 มาตรา"), ("late-law", "ทั้งฉบับ")]
    best = {m: max(num(D[k][m], ".3f") for k, _ in order) for m in ("MRR@10", "adj_cos")}
    rows = [[lab] + [bold_if(num(D[k][m], ".3f"), num(D[k][m], ".3f") == best[m]) for m in ("MRR@10", "adj_cos")] for k, lab in order]
    return md(["บริบท", "MRR@10", "cosine ระหว่างมาตราติดกัน"], rows)


# ---------- REPORT 3.2 [R18]: ConTEB J3 ข้อมูลที่ chunk ขาด ----------
R18_SETS = [("football", "ต้นเอกสาร (ชื่อนักเตะ)"), ("geography", "ต้นเอกสาร (ชื่อเมือง)"), ("insurance", "chunk ข้างๆ"),
            ("covid-qa", "ไม่ขาด"), ("narrative-qa", "ไม่ขาด")]


@table("r18_conteb")
def r18_conteb(file="head_local.json", model="J3"):
    H = J(file)
    rows = []
    for k, missing in R18_SETS:
        s = [num(H[f"conteb_{k}_{model}"][c]["score"], ".1f") for c in ("naive", "±32", "ทั้งเอกสาร")]
        b = max(s, key=float)
        rows.append([k, missing] + [bold_if(x, x == b) for x in s])
    return md(["ชุด", "ข้อมูลที่ chunk ขาดอยู่ที่", "naive", "±32", "late ทั้งเอกสาร"], rows)


# ---------- REPORT 6.3 [R46]: ตัววัดของงาน chunking อื่นบน 132 การทดลอง ----------
R46_ROWS = [("naive", "naive"), ("N2", "N2"), ("z", "z(naive, N2)"), ("กฎ", "กฎระดับคลัง (4.7)")]
R46_COLS = ["nDCG@10", "MRR@10", "Hit@1", "Hit@5", "Recall@5"]


@table("r46_metrics")
def r46_metrics(file="metrics_ext.json"):
    M = {k: v for k, v in J(file).items() if isinstance(v, dict) and "naive" in v}
    multi = [k for k in M if M[k]["multi_gold"]]  # Complete@10 ต่างจาก Hit@10 เฉพาะชุดหลายเฉลย
    cols = {c: [num(mean(M[k][m][c] for k in M), ".1f") for m, _ in R46_ROWS] for c in R46_COLS}
    cols["Complete@10"] = [num(mean(M[k][m]["Complete@10"] for k in multi), ".1f") for m, _ in R46_ROWS]
    rows = [[lab] + [bold_if(cols[c][i], cols[c][i] == max(cols[c], key=float)) for c in cols] for i, (_, lab) in enumerate(R46_ROWS)]
    return md(["วิธี"] + R46_COLS + ["Complete@10 (ชุดหลายเฉลย)"], rows)


# ---------- REPORT 6.3 [R47]: เพดานของการปรับขอบ chunk (QESChunker ที่เขียนใหม่) ----------
R47_ROWS = [("paragraph|naive", "ตัดตาม paragraph + naive"), ("QES-oracle|naive", "QES-oracle (รู้เฉลย, ใช้จริงไม่ได้)"),
            ("QES-cv|naive", "QES-cv (แบบยุติธรรม)"), ("paragraph|z(n,N2)", "paragraph + z(naive, N2) ของเรา"),
            ("QES-oracle|z(n,N2)", "QES-oracle + z(naive, N2)")]


@table("r47_qes")
def r47_qes(file="qes_chunker.json", metric="EvRecall@300"):
    Q = J(file)
    rows = []
    for key, lab in R47_ROWS:
        cells = []
        for m in ("J2s", "J3"):
            v, base = Q[m][key], Q[m]["paragraph|naive"]
            s = num(v[metric], ".1f")
            if key != "paragraph|naive":
                lo, hi = v["d300_vs_paragraph_CI"]
                s += f" ({num(v[metric] - base[metric], '.1f', True)}{', ns' if lo <= 0 <= hi else ''})"
            cells.append(bold_if(s, key == "QES-oracle|naive"))  # ตัวหนา = แถวเพดานของการปรับขอบ
        rows.append([lab] + cells)
    return md([f"Qasper, {metric} (ค้นภายใน paper)", "J2s", "J3"], rows)


# ---------- REPORT 6.3: ตัวเลขที่งาน RL / optimization chunking รายงาน (paper_reported.json) ----------
# (key ใน paper_reported, ป้ายงาน, ป้ายชุด / ตัววัด, format, [(key วิธี, ป้ายนำหน้า) ของ วิธีของงาน / baseline / fixed / late])
R6_RL = [("smartchunk2026", "SmartChunk (RL)", "4 ชุด QA เฉลี่ย, QA acc / Recall@5", ".3f",
          [("SmartChunk", ""), ("MAL RAG", "MAL RAG "), ("fixed-size", ""), ("late chunking", "")]),
         ("litseg2026", "LitSeg-Lite (SFT + GRPO)", "GutenQA MRR / Hit@1", ".3f",
          [("LitSeg-Lite", ""), ("LumberChunker + Merge", "LumberChunker + Merge "), ("Token", "Token "), (None, "")]),
         ("qeschunker2026", "QESChunker (DP, ใช้เฉลย)", "QASPER complete-evidence recall@100", ".4f",
          [("QESChunker", ""), ("paragraph", "ตามขอบ paragraph "), ("fixed-size", ""), (None, "")])]


@table("r6_rl_papers")
def r6_rl_papers(file="paper_reported.json"):
    P = J(file)
    rows = []
    for key, lab, metric, spec, cols in R6_RL:
        cells = [pre + " / ".join(num(x, spec) for x in P[key][k]) if k else "–" for k, pre in cols]
        rows.append([lab, metric] + cells)
    return md(["งาน", "ชุด / ตัววัด", "วิธีของงาน", "baseline ที่ดีที่สุด", "fixed-size", "late chunking"], rows)


# ---------- เว็บ #18: ทำซ้ำ late chunking (Günther et al.) Table 1 — ตัวเลข paper จาก paper_repro/paper_values.py ----------
@table("repro_gunther_t1")
def repro_gunther_t1():
    import importlib.util
    import json
    pr = _ROOT.parent / "paper_repro"
    spec = importlib.util.spec_from_file_location("paper_values", pr / "paper_values.py")
    pv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pv)
    ours = json.loads((pr / "results" / "table1.json").read_text(encoding="utf-8"))
    rows = []
    for i, (pn, pl) in enumerate(pv.TABLE1):
        txt = ours["J2b"][i]["text"]
        lab = txt if len(txt) <= 48 else txt[:45] + "…"
        rows.append([lab, f"{num(pn, '.4f')} / {num(pl, '.4f')}", f"{num(ours['J2b'][i]['naive'], '.4f')} / {num(ours['J2b'][i]['late'], '.4f')}",
                     f"{num(ours['J2s'][i]['naive'], '.4f')} / {num(ours['J2s'][i]['late'], '.4f')}"])
    return md(["ประโยค (cosine กับคำว่า Berlin)", "paper: naive / late", "ของเรา jina-v2-base", "ของเรา jina-v2-small"], rows)


# ---------- REPORT 6.2: งานที่เกี่ยวข้อง — จาก docs_src/papers/*.md (meta related_order / cite / what / needs / relation) ----------
@table("related_work")
def related_work():
    import docs  # import ตอนเรียก (docs import โมดูลนี้ผ่าน doc_tables)
    rows = []
    for f in sorted((_ROOT / "docs_src" / "papers").glob("*.md")):
        meta, _ = docs.parse_meta(f.read_text(encoding="utf-8"))
        if meta.get("related_order"):
            rel, errs = docs.expand(meta.get("relation", ""), f"papers/{f.name}")
            if errs:
                raise ValueError("; ".join(errs))
            rows.append((float(meta["related_order"]), [meta.get("cite", meta.get("title", f.stem)), meta.get("what", ""), meta.get("needs", ""), rel]))
    return md(["งาน", "ทำอะไร", "ต้อง train / LLM", "เกี่ยวกับงานนี้อย่างไร"], [r for _, r in sorted(rows, key=lambda x: x[0])])
