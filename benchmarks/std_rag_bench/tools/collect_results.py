"""รวมการวัดทุกอันที่ทำมาไว้ที่เดียว (helper — ไม่รันโมเดล ไม่แตะ GPU)

อ่าน results/*.json ทุกไฟล์ (ยกเว้นคำตอบดิบ / top-5 ของ LLM) และ ../paper_repro/results/*.json แล้ว:
  1. แตกทุกตัวเลขเป็นตารางยาว 1 แถวต่อ 1 ค่า → results/all_measurements.csv
     คอลัมน์: R (หัวข้อใน RESULTS.md), file, path (ทางเดินใน JSON แบบเต็ม), group, dataset, model, method, metric, stat, value
     - group / dataset / model / metric เดาจากชื่อ key ด้วยคำศัพท์ที่รู้จัก ส่วนที่ไม่รู้จักไปอยู่ใน method (path เต็มเก็บไว้เสมอ)
     - stat = value (ค่าปกติ) / ci_lo / ci_hi (ช่วง CI ที่เก็บเป็นคู่) / diff (ส่วนต่าง [mean, lo, hi] แบบ std_pipeline) / n (จำนวน)
  2. สร้างสารบัญ MEASUREMENTS.md: ต่อหัวข้อ R — สคริปต์, ไฟล์ผล, จำนวนค่า, ชุดข้อมูล / โมเดล / ตัววัดที่พบ
     และไฟล์ผลที่ยังไม่ผูกกับหัวข้อไหน
การผูกไฟล์กับหัวข้อ: meta `scripts:` / `results:` ของ docs_src/RESULTS/RNNN.md (ไม่มีตารางผูกที่พิมพ์ไว้ในโค้ดแล้ว)

ใช้:  .venv/Scripts/python.exe tools/collect_results.py            (สร้าง csv + MEASUREMENTS.md)
      .venv/Scripts/python.exe tools/collect_results.py find dataset=football metric=nDCG@10 R=49
ใน Python:  from collect_results import load, find;  rows = find(dataset="insurance", model="J3")
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[1]  # std_rag_bench/ (tools/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[1]
RES_DIRS = [HERE / "results", HERE.parent / "paper_repro" / "results"]
OUT_CSV = HERE / "results" / "all_measurements.csv"
OUT_MD = HERE / "MEASUREMENTS.md"
SKIP = re.compile(r"((_answers|_top5)|latency_(bench|light)_(raw|encode|llm|v1)[^/]*)\.json$")  # คำตอบดิบ / top-5 / บันทึกรายคำขอ / รอบที่วัดผิด ไม่ใช่การวัด
COLS = ["R", "file", "path", "group", "dataset", "model", "method", "metric", "metric_hint", "stat", "value"]
# metric_hint = ตัววัดที่หัวข้อนั้นใน RESULTS.md พูดถึงบ่อยสุด (นับจากข้อความ) — เป็นคำใบ้สำหรับแถวที่ metric ว่าง ไม่ใช่ป้ายต่อค่า

# ---------- คำศัพท์สำหรับเดาคอลัมน์ ----------
MODELS = {"j2s", "j2b", "j3", "me5", "nom", "nom15", "nomic", "minilm", "minilm-l6", "bge", "bge-m3", "bgem3", "e5", "me5l", "e5-large",
          "jina-v2", "jina-v3", "insent", "gte"}
MODEL_PAT = re.compile(r"(jina|nomic|minilm|bge|e5|gte|qwen|insent)", re.I)
DATASETS = ["football-max", "football", "geography", "insurance", "covid-qa", "nitibench", "niti", "qasper", "wangchanx", "mldr", "squad",
            "scientists", "authors", "physicists", "companies", "us-presidents", "us_constitution", "maritime-qa", "tech-qa",
            "dates", "esg-reports", "narrative_qa", "narrative-qa", "crawler", "scifact", "nfcorpus", "fiqa", "arguana",
            "scidocs", "trec-covid", "quora", "conteb", "beir"]
METRIC_PAT = re.compile(r"^(ndcg|mrr|hit|recall|evrecall|complete|all@|f1|support|pk|wd|precision|acc|map|r@|p@|"
                        r"gold|unknown|score|cos|sim|gap|first_gap|frac|time|sec|ms|mb|gb|throughput)", re.I)
GROUPS = {"A", "B", "C", "D", "E", "X"}


def classify(seg: str):
    s = seg.strip(); lo = s.lower()
    if s in GROUPS:
        return "group"
    if lo in MODELS or (MODEL_PAT.search(s) and len(s) <= 40 and not re.search(r"[+(_/ ]", s)):
        return "model"
    if any(lo == d or lo.startswith(d + ":") or lo.startswith(d + "-conteb") or lo.startswith(d + "_non") or lo == d.replace("-", "_")
           for d in DATASETS) or lo.startswith("heldout") or lo.startswith("crawler"):
        return "dataset"
    if METRIC_PAT.match(s):
        return "metric"
    return None


QUALIFIERS = {"conteb", "beir", "heldoutb", "heldoutc", "groupd"}
# ชื่อมาตรฐาน (ชื่อเดิมยังอยู่ใน path) — narrative-qa ของ ConTEB กับ narrative_qa_non_0:train ของกลุ่ม D เป็นคนละชุด จึงไม่รวม
CANON_DS = {"niti": "NitiBench", "nitibench": "NitiBench", "qasper": "Qasper", "mldr-conteb-eval": "mldr", "squad-conteb-eval": "squad",
            "crawler": "CRAwLeR-DK", "crawler-dk": "CRAwLeR-DK", "wangchanx": "WangchanX", "nfcorpus": "NFCorpus", "scifact": "SciFact",
            "fiqa": "FiQA"}
CANON_MODEL = {"minilm-l6": "MiniLM", "me5-base": "ME5", "bge-m3": "BGE-M3"}


def canon(col, vals):
    if col == "dataset":
        vals = [CANON_DS.get(v.lower(), v) for v in vals]
        if len(vals) > 1:
            vals = [v for v in vals if v.lower() != "beir"]
    elif col == "model":
        vals = [CANON_MODEL.get(v.lower(), v) for v in vals]
    out = []
    for v in vals:
        if v not in out:
            out.append(v)
    return out


def split_seg(seg: str):
    """แยก key ที่รวมชุดข้อมูล + โมเดลไว้ด้วยกัน เช่น "football_ME5", "ConTEB football / ME5", "us_constitution:test_8k/J2s"
    คืน [(คอลัมน์, ค่า)]; คอลัมน์ None = ไม่รู้จัก (ไปอยู่ใน method)"""
    out = []
    for part in [p for p in re.split(r"\s*/\s*", seg) if p]:
        head, _, tail = part.rpartition("_")
        c = None if (head and classify(tail) == "model") else classify(part)
        if c:
            out.append((c, part)); continue
        if head and classify(tail) == "model":  # "football_ME5", "crawler_J3", "heldoutB_authors_J3"
            sub = split_seg(head)
            out += sub + [("model", tail)]; continue
        words = part.split()
        if len(words) > 1 and words[0].lower() in QUALIFIERS:  # "ConTEB football"
            out.append(("dataset", " ".join(words[1:]))); continue
        out.append((None, part))
    return out


# ---------- แตก JSON ----------
def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def walk(x, path, out):
    if isinstance(x, dict):
        for k, v in x.items():
            walk(v, path + [str(k)], out)
    elif isinstance(x, list):
        last = path[-1].lower() if path else ""
        if x and all(_num(v) for v in x):
            if len(x) == 2 and ("ci" in last or "−" in last or " - " in last or "vs" in last):
                out.append((path, "ci_lo", x[0])); out.append((path, "ci_hi", x[1]))
            elif len(x) == 3 and ("−" in last or " - " in last):
                out.append((path, "diff", x[0])); out.append((path, "ci_lo", x[1])); out.append((path, "ci_hi", x[2]))
            elif len(x) <= 50:
                for i, v in enumerate(x):
                    out.append((path + [f"[{i}]"], "value", v))
            else:  # รายการค่าต่อ query — เก็บแค่ค่าเฉลี่ยกับจำนวน
                out.append((path + ["mean"], "value", sum(x) / len(x))); out.append((path, "n", len(x)))
        else:
            for i, v in enumerate(x):
                if isinstance(v, dict):
                    ident = "|".join(str(v[k]) for k in v if isinstance(v[k], str)) or f"[{i}]"
                    walk({k: w for k, w in v.items() if not isinstance(w, str)}, path + [ident], out)
                else:
                    walk(v, path + [f"[{i}]"], out)
    elif _num(x):
        stat = "n" if path and path[-1].lower() in {"n", "n_q", "n_queries", "nq", "count", "n_docs", "n_chunks"} else "value"
        out.append((path, stat, x))


def rows_of(f: Path, R: str):
    data = json.loads(f.read_text(encoding="utf-8"))
    raw = []
    walk(data, [], raw)
    for path, stat, v in raw:
        cols = {"group": [], "dataset": [], "model": [], "method": [], "metric": []}
        for p in path:
            for seg in p.split("|"):
                if not seg:
                    continue
                if re.fullmatch(r"\[\d+\]", seg) or (classify(seg) == "metric"):
                    cols["method" if seg.startswith("[") else "metric"].append(seg); continue
                for c, sv in split_seg(seg):
                    if c == "dataset" and sv.lower().startswith(("heldoutb_", "heldoutc_", "groupd_")):
                        sv = sv.split("_", 1)[1]
                    cols[c or "method"].append(sv)
        if not cols["metric"] and cols["method"] and stat in ("value", "diff"):
            pass  # ค่าไม่มีชื่อตัววัดชัด (เช่น {"naive": 0.69}) — ตัววัดดูจากหัวข้อใน RESULTS.md
        yield {"R": R, "file": f.name, "path": " / ".join(path), "group": "|".join(cols["group"]),
               "dataset": "|".join(canon("dataset", cols["dataset"])), "model": "|".join(canon("model", cols["model"])),
               "method": " / ".join(cols["method"]),
               "metric": "|".join(cols["metric"]), "stat": stat, "value": v}


# ---------- ผูกไฟล์กับหัวข้อ ----------
METRIC_RE = re.compile(r"(?<![\w@])(nDCG@\d+|MRR@\d+|Hit@\d+|Recall@\d+|EvRecall@\d+|Complete@\d+|All@\d+|support F1|token F1|F1|Pk|WD)(?![\w@])")


def section_metrics():
    """R → ตัววัดที่ถูกพูดถึงบ่อยสุดในหัวข้อนั้นของ RESULTS.md (สูงสุด 3 ตัว)"""
    out, cur, buf = {}, None, []
    for line in (HERE / "RESULTS.md").read_text(encoding="utf-8").splitlines() + ["## 0. end"]:
        m = re.match(r"^## (\d+)\. ", line)
        if m or line.startswith("## "):
            if cur is not None:
                cnt = defaultdict(int)
                for x in METRIC_RE.findall("\n".join(buf)):
                    cnt[x] += 1
                out[cur] = "|".join(k for k, _ in sorted(cnt.items(), key=lambda kv: -kv[1])[:3])
            cur, buf = (m.group(1) if m else None), []
        else:
            buf.append(line)
    return out


def sections():
    """[(R, title, [scripts])] จาก meta ของ docs_src/RESULTS/RNNN.md (แหล่งเดียวกับ docs.py)"""
    import docs
    return [(r, title, [x.strip() for x in meta.get("scripts", "").split(",") if x.strip()])
            for _, r, title, meta in docs.sections() if r]


LABEL = {"table1.json": "P"}  # ../paper_repro: ทำซ้ำ Table 1 ของ paper late chunking (run_all.py) — ไม่มีหัวข้อใน RESULTS


def file_to_R(files):
    """ไฟล์ผล → หัวข้อ R จาก meta `results:` ของ docs_src/RESULTS/RNNN.md — แก้การผูกด้วย docs.py set N results=a.json,b.json"""
    import docs
    names = {f.name for f in files}
    m = defaultdict(list)
    for _, r, _, meta in docs.sections():
        for n in [x.strip() for x in meta.get("results", "").split(",") if x.strip()]:
            if r and n in names and r not in m[n]:
                m[n].append(r)
    for n, lab in LABEL.items():
        if n in names:
            m[n] = [lab]
    return m, sections()


def result_files():
    return [f for d in RES_DIRS if d.exists() for f in sorted(d.glob("*.json")) if not SKIP.search(f.name)]


# ---------- API ----------
def load():
    if not OUT_CSV.exists():
        build()
    with OUT_CSV.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["value"] = float(r["value"])
    return rows


def find(**kw):
    """find(dataset="football", metric="nDCG@10", R="49") — จับคู่แบบมีคำนั้นอยู่ (ไม่สนตัวพิมพ์); path= ค้นใน path เต็ม"""
    out = []
    for r in load():
        if all(str(v).lower() in str(r.get(k, "")).lower() for k, v in kw.items()):
            out.append(r)
    return out


def build():
    files = result_files()
    fmap, secs = file_to_R(files)
    allrows, per_file = [], {}
    hints = section_metrics()
    for f in files:
        R = ",".join(map(str, sorted(fmap.get(f.name, [])))) or "-"
        try:
            rs = list(rows_of(f, R))
            for r in rs:
                r["metric_hint"] = hints.get(R.split(",")[0], "")
                if not r["metric"] and not r["metric_hint"] and r["dataset"]:
                    # ธรรมเนียมของสคริปต์รวมคะแนน (fusion*.py, threeway.py ฯลฯ): NitiBench / WangchanX ใช้ MRR@10, Qasper EvRecall@300, ชุดอื่น nDCG@10
                    ds = r["dataset"].split("|")[0]
                    r["metric_hint"] = ("MRR@10" if ds in ("NitiBench", "WangchanX") else "EvRecall@300" if ds == "Qasper" else "nDCG@10") + " (ตามชุด)"
        except Exception as e:  # noqa: BLE001
            print(f"  ข้าม {f.name}: {e}")
            continue
        per_file[f.name] = rs
        allrows += rs
    OUT_CSV.parent.mkdir(exist_ok=True)
    with OUT_CSV.open("w", encoding="utf-8-sig", newline="") as fh:  # BOM ให้ Excel อ่านภาษาไทยได้
        w = csv.DictWriter(fh, COLS)
        w.writeheader()
        w.writerows(allrows)
    write_index(secs, fmap, per_file)
    print(f"  {len(files)} ไฟล์ผล, {len(allrows):,} ค่า → {OUT_CSV.relative_to(HERE)}, {OUT_MD.name}")


def _uniq(rs, col, k=12):
    seen = []
    for r in rs:
        for v in str(r[col]).split("|"):
            if v and v not in seen:
                seen.append(v)
    return ", ".join(seen[:k]) + (f" … (+{len(seen) - k})" if len(seen) > k else "")


def write_index(secs, fmap, per_file):
    hints = section_metrics()
    byR = defaultdict(list)
    for n, Rs in fmap.items():
        for R in Rs:
            byR[R].append(n)
    L = ["# สารบัญการวัดทั้งหมด", "",
         "*สร้างอัตโนมัติด้วย `collect_results.py` — อย่าแก้มือ; รันใหม่หลังมีผลใหม่*", "",
         f"- ทุกตัวเลขอยู่ใน `results/all_measurements.csv` (1 แถว = 1 ค่า, {sum(len(v) for v in per_file.values()):,} ค่าจาก {len(per_file)} ไฟล์)",
         "- คอลัมน์ group / dataset / model / metric เดาจากชื่อ key; ส่วนที่ไม่รู้จักอยู่ใน method; `path` = ทางเดินใน JSON แบบเต็ม (ใช้ยืนยันได้เสมอ)",
         "- ค้น: `.venv/Scripts/python.exe tools/collect_results.py find dataset=insurance R=49` หรือ `from collect_results import find`",
         "- ความหมายของตัวเลขและวิธีวัดอยู่ในหัวข้อเดียวกันของ `RESULTS.md` (อ้างเป็น [R…]) — ไฟล์นี้เป็นแค่สารบัญ",
         "- metric ว่าง = ไฟล์ไม่ได้ระบุชื่อตัววัดใน key (เช่น `{\"naive\": 0.69}`) — ดู `metric_hint` (ตัววัดที่หัวข้อนั้นใน RESULTS.md พูดถึงบ่อยสุด หรือ \"(ตามชุด)\" = ตัววัดหลักของชุดนั้น: NitiBench / WangchanX MRR@10, Qasper EvRecall@300, ชุดอื่น nDCG@10) แล้วยืนยันกับตารางใน RESULTS; สเกลบางไฟล์ 0–1 บางไฟล์ ×100",
         "- ชื่อชุดข้อมูลทำให้เป็นแบบเดียวกัน (niti → NitiBench, mldr-conteb-eval → mldr ฯลฯ); ConTEB narrative-qa กับ narrative_qa_non_0:train (กลุ่ม D) เป็นคนละชุด",
         "- กลุ่ม: A เลือกค่า, B / C held-out, D ไม่เคยดู, E ยืนยันกฎด้วยโมเดลใหม่, X CRAwLeR-DK (ดู REPORT หัวข้อ 2)",
         "- โมเดล: J2s jina-v2-small, J2b jina-v2-base, J3 jina-embeddings-v3, ME5 multilingual-e5-base, ME5L multilingual-e5-large,"
         " Nom nomic-embed-text-v1, Nom15 nomic-embed-text-v1.5, MiniLM all-MiniLM-L6-v2, BGE-M3", "",
         "| R | หัวข้อ | สคริปต์ | ไฟล์ผล | ค่า | ชุดข้อมูล | โมเดล | ตัววัดใน key | ตัววัดหลักของหัวข้อ |", "|---|---|---|---|---|---|---|---|---|"]
    for R, title, scripts in secs:
        t = re.sub(r"\s*\(`.*$", "", title).replace("|", "/")
        fs = sorted(byR.get(R, []))
        rs = [r for n in fs for r in per_file.get(n, [])]
        L.append(f"| {R} | {t[:90]} | {', '.join(f'`{s}`' for s in scripts) or '–'} | {', '.join(f'`{n}`' for n in fs) or '– (ดูตารางใน RESULTS.md)'} "
                 f"| {len(rs) or ''} | {_uniq(rs, 'dataset', 8)} | {_uniq(rs, 'model', 6)} | {_uniq(rs, 'metric', 6)} | {hints.get(str(R), '').replace('|', ', ')} |")
    for n, lab in LABEL.items():
        rs = per_file.get(n, [])
        if rs:
            L.append(f"| {lab} | ทำซ้ำ Table 1 ของ paper late chunking (`../paper_repro`) | `run_all.py` | `{n}` | {len(rs)} "
                     f"| {_uniq(rs, 'dataset', 8)} | {_uniq(rs, 'model', 6)} | {_uniq(rs, 'metric', 6)} | nDCG@10 |")
    orphan = sorted(n for n in per_file if not fmap.get(n))
    L += ["", "## ไฟล์ผลที่ยังไม่ผูกกับหัวข้อ", ""] + ([f"- `{n}` ({len(per_file[n])} ค่า)" for n in orphan] or ["- ไม่มี"])
    L += ["", "## ไฟล์ที่ไม่ได้แตกเป็นตาราง (ข้อมูลดิบ)", "",
          "- `*_answers.json` คำตอบของ LLM ต่อคำถาม, `*_top5.json` ลำดับ chunk ที่ส่งให้ LLM, `e2e_review.md` การตรวจคำตอบด้วยมือ",
          "- `results/emb_cache/` embedding / คะแนน reranker (gitignore, สร้างใหม่ได้)"]
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "find":
        kw = dict(a.split("=", 1) for a in sys.argv[2:])
        rs = find(**kw)
        for r in rs[:200]:
            print(f"  R{r['R']:>5s} {r['file']:28s} {r['path'][:70]:70s} {r['stat']:6s} {r['value']:.4g}")
        print(f"  ({len(rs)} แถว{', แสดง 200' if len(rs) > 200 else ''})")
    else:
        build()


if __name__ == "__main__":
    main()
