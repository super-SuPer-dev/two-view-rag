"""helper: สร้าง RESULTS.md / REPORT.md จากต้นฉบับใน docs_src/ + ผลใน results/*.json + โค้ดตาราง (doc_tables.py)

ทำไม: ตัวเลขในรายงานพิมพ์ด้วยมือ → รันใหม่แล้วเลขไม่ตามผล, แก้ไฟล์ยาว 1,800 บรรทัดแล้วชนกัน
ต้นฉบับ (แก้ที่นี่เท่านั้น):
  docs_src/RESULTS/_order.txt       ลำดับไฟล์หัวข้อ (หนึ่งบรรทัดต่อไฟล์)
  docs_src/RESULTS/R052.md ฯลฯ      หนึ่งไฟล์ต่อหัวข้อ "## N." (ไฟล์ที่ไม่มีเลข: H*.md = ส่วนหัว / หัวข้อสรุป / ภาคต่อท้าย)
  docs_src/REPORT.md                ต้นฉบับของ REPORT.md
  doc_tables.py                     ฟังก์ชันสร้างตาราง markdown จาก results/*.json
ไฟล์หัวข้อขึ้นต้นด้วย meta ได้ (ไม่แสดงในผล):
  <!--meta
  scripts: e2e_more.py
  results: e2e_more_scores.json, e2e_more_scores_n2.json
  status: done            (done | running | planned | stale)
  note: ข้อความสั้น
  -->
คำสั่งในต้นฉบับ (แทนด้วยค่าจริงตอน build):
  {{v FILE :: key :: key | FMT}}   ค่าเดียวจาก results/FILE; FMT = format spec ของ Python (.1f, +.3f, d)
                                   ขึ้นต้น % = คูณ 100 ก่อน (%.1f); ไม่ใส่ FMT = แสดงตามเดิม
  {{table NAME k=v ...}}           ตารางจาก doc_tables.TABLES[NAME](**k)  (ค่า k=v เป็น string)
ไฟล์ผลที่ได้มีบรรทัดแรกบอกว่าสร้างอัตโนมัติ; ถ้ามีคนแก้ไฟล์ผลตรงๆ build จะหยุด (กัน build ทับงานที่แก้มือ) — ย้ายการแก้ไปที่ต้นฉบับแล้วใช้ --force

ใช้ (std venv หรือ python ตัวไหนก็ได้ที่มี numpy):
  python tools/docs.py build [--force]        สร้าง RESULTS.md, REPORT.md ใหม่
  python tools/docs.py refresh                build + collect_results.py (CSV / MEASUREMENTS.md) + todo.py md — รันหลังมีผลใหม่ทุกครั้ง
  python tools/docs.py check                  ต้นฉบับ → ผลตรงกับไฟล์บนดิสก์ไหม, คำสั่ง {{...}} อ่านค่าได้ครบไหม (exit 1 ถ้าไม่)
  python tools/docs.py new 53 "ชื่อหัวข้อ" --scripts a.py,b.py   สร้าง docs_src/RESULTS/R053.md (สถานะ running) ต่อท้ายหัวข้อที่มีเลข
  python tools/docs.py set 53 status=done results=a.json,b.json  แก้ meta ของหัวข้อ
  python tools/docs.py ls                     รายการหัวข้อ: R, สถานะ, สคริปต์, ไฟล์ผล
  python tools/docs.py where 52               path ของต้นฉบับหัวข้อ 52
  python tools/docs.py status                 ตอนนี้ถึงไหน: หัวข้อล่าสุด, หัวข้อที่ยังไม่ done, todo ที่เปิดอยู่, log ที่เพิ่งเขียน, git
  python tools/docs.py link [N ...|all|report] [--apply]  ผูกตัวเลขที่พิมพ์มือกับค่าใน JSON (doc_link.py) — ผลต้องตรงเดิมทุกตัวอักษร
  python tools/docs.py lint                   นับตัวเลขที่ยังพิมพ์มือต่อหัวข้อ
  python tools/docs.py split                  (ครั้งเดียว) แตก RESULTS.md / REPORT.md เดิมเป็นต้นฉบับ
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[1]  # std_rag_bench/ (tools/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[1]
SRC, RES = HERE / "docs_src", HERE / "results"
RSRC, ORDER, BUILT = SRC / "RESULTS", SRC / "RESULTS" / "_order.txt", SRC / ".built.json"
BANNER = "<!-- สร้างอัตโนมัติด้วย docs.py build จาก docs_src/ + results/*.json — อย่าแก้ไฟล์นี้ตรงๆ (แก้ที่ docs_src/) -->\n"
META_RE = re.compile(r"\A<!--meta\n(.*?)\n-->\n", re.S)
DIR_RE = re.compile(r"\{\{(v|calc|table)\s+(.*?)\}\}", re.S)


# ---------- ต้นฉบับ ----------
def order():
    return [x.strip() for x in ORDER.read_text(encoding="utf-8").splitlines() if x.strip()]


def parse_meta(text):
    m = META_RE.match(text)
    meta = {}
    if m:
        for line in m.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
    return meta, (text[m.end():] if m else text)


def write_meta(path, meta, body):
    head = "<!--meta\n" + "".join(f"{k}: {v}\n" for k, v in meta.items() if v != "") + "-->\n" if meta else ""
    path.write_text(head + body, encoding="utf-8")


def sections():
    """[(file, R or None, title, meta)]"""
    out = []
    for fn in order():
        meta, body = parse_meta((RSRC / fn).read_text(encoding="utf-8"))
        m = re.match(r"## (\d+)\.\s*(.*)", body.lstrip("\n"))
        first = body.lstrip("\n").split("\n", 1)[0]
        out.append((fn, int(m.group(1)) if m else None, (m.group(2) if m else first).strip(), meta))
    return out


# ---------- คำสั่ง {{...}} ----------
_json_cache: dict = {}


def load_json(name):
    p = RES / name if not Path(name).is_absolute() else Path(name)
    if not p.exists():
        p = HERE / name
    if p not in _json_cache:
        _json_cache[p] = json.loads(p.read_text(encoding="utf-8"))
    return _json_cache[p]


def fmt_value(v, spec):
    """FMT: [%][!]spec — % = คูณ 100, ! = ใช้ขีด ASCII '-' แทนเครื่องหมายลบ '−'"""
    if not spec:
        return str(v)
    mul, ascii_minus = "%" in spec[:2], "!" in spec[:2]
    spec = spec.lstrip("%!")
    if not isinstance(v, (int, float)):
        return str(v)
    if mul:
        v = 100 * v
    s = format(v, spec)
    return s if ascii_minus else s.replace("-", "−")


AGG = {"mean": lambda xs: sum(xs) / len(xs), "min": min, "max": max, "sum": sum, "count": len}
REF_RE = re.compile(r"\[([^\[\]]+?\.json(?:\s*::[^\[\]]*)*)\]")


def walk(v, keys):
    """เดิน path ใน JSON → ค่า หรือ list ถ้ามี wildcard (ข้ามตัวที่ไม่มี path ต่อ)
    '*' = ทุก key / ทุกตัวในรายการ, '*-a,b' = ทุกตัวยกเว้น a, b, '*~ข้อความ' = key ที่มีข้อความนั้น (เช่น *~Nom15)"""
    if not keys:
        return v
    k, rest = keys[0], keys[1:]
    if k.startswith("*"):
        skip = set(k[2:].split(",")) if k.startswith("*-") else set()
        sub = k[2:] if k.startswith("*~") else ""
        pre = tuple(k[2:].split(",")) if k.startswith("*^") else ("",)  # '*^B|,C|' = key ที่ขึ้นต้นด้วย B| หรือ C|
        items = [(kk, x) for kk, x in (v.items() if isinstance(v, dict) else enumerate(v))
                 if str(kk) not in skip and sub in str(kk) and str(kk).startswith(pre)]
        out = []
        for _, x in items:
            try:
                r = walk(x, rest)
            except (KeyError, IndexError, TypeError, ValueError):
                continue
            out.extend(r if isinstance(r, list) and any(q.startswith("*") for q in rest) else [r])
        return out
    if isinstance(v, list) and "=" in k:  # รายการของ dict: เลือกตัวที่ฟิลด์ตรง เช่น key=A|football หรือ chunker=x&mode=late
        conds = [c.split("=", 1) for c in k.split("&")]
        return walk(next(x for x in v if isinstance(x, dict) and all(str(x.get(f)) == val for f, val in conds)), rest)
    return walk(v[int(k)] if isinstance(v, list) else v[k], rest)


def ref_value(ref):
    parts = [x.strip() for x in ref.split("::")]
    return walk(load_json(parts[0]), parts[1:])


def fmt_any(v, spec):
    """spec = '[agg] fmt' — agg (mean/min/max/sum/count) ใช้กับ list ที่ได้จาก '*'"""
    spec = spec.strip()
    if spec.split(" ")[0] in AGG:
        agg, _, spec = spec.partition(" ")
        v = AGG[agg](v)
    return fmt_value(v, spec.strip())


def directive(kind, arg, where):
    try:
        if kind in ("v", "calc"):
            spec = ""
            if " | " in arg:
                arg, spec = arg.rsplit(" | ", 1)
            if kind == "v":
                return fmt_any(ref_value(arg), spec)
            # {{calc นิพจน์ | FMT}}: [ไฟล์ :: path] = ค่า (หรือ list ถ้ามี *), ใช้ + − * / และ mean / min / max / sum / count / abs ได้
            env = {"__builtins__": {}, "abs": abs, "round": round, "len": len, "zip": zip, **AGG}
            refs = {}

            def rsub(m):
                name = f"_r{len(refs)}"
                refs[name] = ref_value(m.group(1))
                return name
            expr = REF_RE.sub(rsub, arg).replace("−", "-")
            return fmt_any(eval(expr, env, refs), spec)  # noqa: S307  นิพจน์จากต้นฉบับของเราเอง
        import doc_tables
        name, *kv = arg.split()
        return doc_tables.TABLES[name](**dict(x.split("=", 1) for x in kv)).rstrip("\n")
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"{where}: {{{{{kind} {arg}}}}} → {type(e).__name__}: {e}") from None


def expand(text, where):
    errs = []

    def sub(m):
        try:
            out = directive(m.group(1), m.group(2).strip(), where)
            # คำสั่งที่ย่อหน้าอยู่ต้นบรรทัด (เช่นตารางในข้อของรายการ): ย่อหน้าทุกบรรทัดของผลเท่ากัน
            pre = text[text.rfind("\n", 0, m.start()) + 1:m.start()]
            return out.replace("\n", "\n" + pre) if pre and not pre.strip() else out
        except ValueError as e:
            errs.append(str(e))
            return m.group(0)
    return DIR_RE.sub(sub, text), errs


def render():
    """{ชื่อไฟล์ผล: ข้อความ}, [error]"""
    errs, parts = [], []
    for fn in order():
        _, body = parse_meta((RSRC / fn).read_text(encoding="utf-8"))
        t, e = expand(body, f"RESULTS/{fn}")
        parts.append(t)
        errs += e
    rep, e = expand((SRC / "REPORT.md").read_text(encoding="utf-8"), "REPORT.md")
    return {"RESULTS.md": BANNER + "".join(parts), "REPORT.md": BANNER + rep, "exp/README.md": BANNER + exp_index()}, errs + e


GROUP_TITLE = {"01_baseline": "baseline มาตรฐาน + late chunking เบื้องต้น (Qasper, NitiBench)", "02_late_window": "หน้าต่าง / ขอบเขตของ late chunking",
               "03_conteb_fusion": "ConTEB + รวมคะแนน naive / late (z-max)", "04_e2e": "คำตอบ LLM ครบวงจร",
               "05_rule_extend": "ขยายกฎ: held-out, กลุ่ม D, CRAwLeR, โมเดลอื่น", "06_analysis": "วิเคราะห์: บริบทเฉพาะที่, ต้นทุน, attention, เลือกคลัง, ยืนยันกฎ",
               "07_std_pipeline": "pipeline RAG มาตรฐาน (BM25 + dense → RRF → reranker)",
               "08_chunking": "ความทนของข้อสรุปต่อวิธีตัด chunk"}


def exp_index():
    """exp/README.md: กลุ่ม → สคริปต์ → หัวข้อ R ที่ใช้ (จาก meta scripts ของ docs_src)"""
    used: dict = {}
    for _, r, _, meta in sections():
        for sc in [x.strip() for x in meta.get("scripts", "").split(",") if x.strip()]:
            used.setdefault(sc, []).append(r)
    out = ["# exp/: สคริปต์การทดลอง แยกตามช่วงงาน", "",
           "รันจาก `std_rag_bench/`: `.venv/Scripts/python.exe exp/<กลุ่ม>/<สคริปต์>.py` (venv ที่ใช้ดู docstring ของสคริปต์)",
           "สคริปต์ import กันข้ามกลุ่มได้ (ส่วนหัวของทุกสคริปต์เพิ่ม `exp/*` และ `tools/` ใน sys.path); ผลเขียนที่ `results/`, log ที่ `logs/`", ""]
    for g in sorted(d.name for d in (HERE / "exp").iterdir() if d.is_dir()):
        rows = []
        for p in sorted((HERE / "exp" / g).glob("*.py")):
            rs = used.get(p.name, [])
            rows.append(f"| `{p.name}` | {', '.join(f'R{r}' for r in rs) or 'ใช้ร่วม (import)'} |")
        out += [f"## {g}: {GROUP_TITLE.get(g, '')}", "", "| สคริปต์ | หัวข้อใน RESULTS.md |", "|---|---|", *rows, ""]
    return chr(10).join(out)


def h(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# ---------- คำสั่ง ----------
def cmd_build(force=False):
    out, errs = render()
    for e in errs:
        print("  ✗", e)
    if errs:
        sys.exit(1)
    built = json.loads(BUILT.read_text(encoding="utf-8")) if BUILT.exists() else {}
    for name, text in out.items():
        p = HERE / name
        cur = p.read_text(encoding="utf-8") if p.exists() else ""
        if cur and built.get(name) and h(cur) != built[name] and not force:
            print(f"  ✗ {name} ถูกแก้ตรงๆ หลัง build ล่าสุด — ย้ายการแก้ไปที่ docs_src/ ก่อน แล้ว build --force")
            sys.exit(1)
        if cur != text:
            p.write_text(text, encoding="utf-8")
            print(f"  เขียน {name} ({text.count(chr(10))} บรรทัด)")
        else:
            print(f"  {name} ไม่เปลี่ยน")
        built[name] = h(text)
    BUILT.write_text(json.dumps(built, indent=1), encoding="utf-8")


def cmd_check():
    out, errs = render()
    bad = len(errs)
    for e in errs:
        print("  ✗", e)
    for name, text in out.items():
        cur = (HERE / name).read_text(encoding="utf-8") if (HERE / name).exists() else ""
        if cur != text:
            bad += 1
            print(f"  ✗ {name} ไม่ตรงกับต้นฉบับ (แก้ตรงๆ หรือยังไม่ build / ผลใน results/ เปลี่ยน) → docs.py build")
    print("  ✓ ตรงทั้งหมด" if not bad else f"  ไม่ผ่าน {bad} ข้อ")
    sys.exit(1 if bad else 0)


def cmd_new(R, title, scripts=""):
    fn = f"R{R:03d}.md"
    if (RSRC / fn).exists():
        sys.exit(f"  มี {fn} แล้ว")
    head = f"## {R}. {title}" + (f" ({', '.join(f'`{s}`' for s in scripts.split(',') if s)})" if scripts else "")
    body = (f"{head}\n\nทำไม: \n\nตั้งค่า: \n\n| | |\n|---|---|\n\n- ผล: \n- ข้อจำกัด: \n\n")
    write_meta(RSRC / fn, {"scripts": scripts.replace(",", ", "), "results": "", "status": "running"}, body)
    od = order()
    last = max(i for i, (_, r, _, _) in enumerate(sections()) if r is not None)
    od.insert(last + 1, fn)
    ORDER.write_text("\n".join(od) + "\n", encoding="utf-8")
    print(f"  สร้าง {RSRC / fn} (ต่อจาก {od[last]})")


def find_file(R):
    for fn, r, _, _ in sections():
        if r == R:
            return RSRC / fn
    sys.exit(f"  ไม่มีหัวข้อ {R}")


def cmd_set(R, kvs):
    p = find_file(R)
    meta, body = parse_meta(p.read_text(encoding="utf-8"))
    for kv in kvs:
        k, v = kv.split("=", 1)
        meta[k] = v.replace(",", ", ") if k in ("scripts", "results") else v
    write_meta(p, meta, body)
    print(f"  {p.name}: " + ", ".join(f"{k}={v}" for k, v in meta.items()))


def cmd_ls():
    for fn, r, title, meta in sections():
        if r is None:
            continue
        print(f"  R{r:<3d} {meta.get('status', '?'):8s} {title[:60]:60s} | {meta.get('results', '')[:60]}")


def cmd_status():
    secs = [s for s in sections() if s[1] is not None]
    fn, r, title, meta = secs[-1]
    print(f"== หัวข้อล่าสุด: R{r} [{meta.get('status', '?')}] {title}")
    pend = [s for s in secs if s[3].get("status", "done") != "done"]
    print("== หัวข้อที่ยังไม่ done: " + (", ".join(f"R{s[1]} ({s[3].get('status')}: {s[3].get('note', '')})" for s in pend) or "ไม่มี"))
    tdb = HERE / "TODO.json"
    if tdb.exists():
        items = json.loads(tdb.read_text(encoding="utf-8"))["items"]
        op = [i for i in items if i["status"] not in ("done",)]
        print(f"== todo ที่เปิดอยู่ {len(op)} ข้อ (todo.py ดูรายละเอียด):")
        for i in sorted(op, key=lambda x: (x["status"] != "doing", x.get("pri", 9))):
            print(f"  #{i['id']:<3d} {i['status']:7s} P{i.get('pri', '?')} {i['title'][:70]}")
    now = time.time()
    logs = sorted([p for p in (HERE / "logs").glob("*.txt") if now - p.stat().st_mtime < 3 * 3600], key=lambda p: -p.stat().st_mtime)
    print("== log ที่เขียนใน 3 ชั่วโมงล่าสุด (งานที่อาจยังรันอยู่):" + ("" if logs else " ไม่มี"))
    for p in logs[:6]:
        last = (p.read_text(encoding="utf-8", errors="replace").strip().splitlines() or [""])[-1]
        print(f"  {p.name} ({(now - p.stat().st_mtime) / 60:.0f} นาทีที่แล้ว): {last[:110]}")
    try:
        g = subprocess.run(["git", "status", "--short"], cwd=HERE, capture_output=True, text=True, encoding="utf-8").stdout.splitlines()
        lg = subprocess.run(["git", "log", "--oneline", "-3"], cwd=HERE, capture_output=True, text=True, encoding="utf-8").stdout.strip()
        print(f"== git: ยังไม่ commit {len(g)} ไฟล์" + (f" (เช่น {', '.join(x[3:] for x in g[:5])})" if g else "") + f"\n{lg}")
    except Exception:  # noqa: BLE001
        pass
    out, errs = render()
    drift = [n for n, t in out.items() if not (HERE / n).exists() or (HERE / n).read_text(encoding="utf-8") != t]
    print("== เอกสาร: " + ("ตรงกับต้นฉบับ" if not drift and not errs else f"ต้อง build ({', '.join(drift)}; error {len(errs)})"))


def cmd_split():
    if ORDER.exists():
        sys.exit("  docs_src/ มีอยู่แล้ว — split ทำครั้งเดียว")
    sys.path.insert(0, str(HERE))
    import collect_results as cr
    fmap, _ = cr.file_to_R(cr.result_files())
    by_R: dict = {}
    for f, rs in fmap.items():
        for r in rs:
            if isinstance(r, int):
                by_R.setdefault(r, []).append(f)
    RSRC.mkdir(parents=True, exist_ok=True)
    text = (HERE / "RESULTS.md").read_text(encoding="utf-8")
    chunks = re.split(r"(?m)^(?=## )", text)
    names, nh = [], 0
    for c in chunks:
        m = re.match(r"## (\d+)\.", c)
        if m:
            R = int(m.group(1))
            fn = f"R{R:03d}.md"
            head = c.split("\n", 1)[0]
            scripts = re.findall(r"`([\w\-]+\.py)`", head)
            write_meta(RSRC / fn, {"scripts": ", ".join(scripts), "results": ", ".join(sorted(by_R.get(R, []))), "status": "done"}, c)
        else:
            fn = f"H{nh:02d}.md"
            nh += 1
            (RSRC / fn).write_text(c, encoding="utf-8")
        names.append(fn)
    ORDER.write_text("\n".join(names) + "\n", encoding="utf-8")
    (SRC / "REPORT.md").write_text((HERE / "REPORT.md").read_text(encoding="utf-8"), encoding="utf-8")
    print(f"  แตก RESULTS.md เป็น {len(names)} ไฟล์, คัด REPORT.md → docs_src/")


def cmd_refresh():
    cmd_build()
    py = sys.executable
    for args in ([str(HERE / "tools" / "collect_results.py")], [str(HERE / "tools" / "todo.py"), "md"], [str(HERE / "tools" / "site.py"), "build"]):
        r = subprocess.run([py, *args], cwd=HERE, capture_output=True, text=True, encoding="utf-8")
        print(f"  {Path(args[0]).name}: " + ((r.stdout.strip().splitlines() or ["ok"])[-1] if r.returncode == 0 else "ล้มเหลว " + r.stderr[-800:]))


def report_blocks(text):
    """เลขบรรทัด → ไฟล์ผลของหัวข้อ [R…] ที่อ้างในหัวข้อย่อย (## / ###) เดียวกันของ REPORT"""
    meta_files = {r: [x.strip() for x in m.get("results", "").split(",") if x.strip()] for _, r, _, m in sections() if r}
    lines, blocks, cur = text.split(chr(10)), [], 0
    for i, ln in enumerate(lines):
        if ln.startswith("## ") or ln.startswith("### "):
            cur = i
        blocks.append(cur)
    refs: dict = {}
    for i, ln in enumerate(lines):
        for tag in re.findall(r"\[R([^\]]*)\]", ln):
            for a, b in re.findall(r"(\d+)(?:\s*[–-]\s*R?(\d+))?", tag):
                for r in range(int(a), int(b or a) + 1):
                    refs.setdefault(blocks[i], set()).add(r)
    return blocks, {b: sorted({f for r in rs for f in meta_files.get(r, [])}) for b, rs in refs.items()}


def cmd_link(args):
    """ผูกตัวเลขที่พิมพ์มือกับค่าใน JSON (doc_link.py); ไม่ใส่ --apply = แค่นับ"""
    import doc_link as dl
    from collections import Counter
    apply = "--apply" in args
    want = [a for a in args if not a.startswith("--")] or ["all"]
    before, errs = render()
    if errs:
        sys.exit("  แก้ error ของคำสั่ง {{...}} ก่อน: " + errs[0])
    new_src, tot = {}, Counter()
    for fn, R, _, meta in sections():
        if R is None or not ("all" in want or str(R) in want):
            continue
        idx = dl.Index(RES, [x.strip() for x in meta.get("results", "").split(",") if x.strip()])
        p = RSRC / fn
        m, body = parse_meta(p.read_text(encoding="utf-8"))
        st = Counter()
        nb = dl.link_text(body, lambda i: idx, st)
        tot += st
        print(f"  R{R:<3d} ตัวเลข {st['total']:4d} | ผูกได้ {st['ok']:4d} | กำกวม {st['ambiguous']:4d} | ไม่มีใน JSON {st['none']:4d}")
        if nb != body:
            new_src[p] = (m, nb)
    if "all" in want or "report" in want:
        p = SRC / "REPORT.md"
        text = p.read_text(encoding="utf-8")
        blocks, files = report_blocks(text)
        cache: dict = {}

        def idx_for(i):
            fs = tuple(files.get(blocks[i], []))
            if not fs:
                return None
            if fs not in cache:
                cache[fs] = dl.Index(RES, fs)
            return cache[fs]
        st = Counter()
        nt = dl.link_text(text, idx_for, st)
        tot += st
        print(f"  REPORT ตัวเลข {st['total']:4d} | ผูกได้ {st['ok']:4d} | กำกวม {st['ambiguous']:4d} | ไม่มีใน JSON {st['none']:4d}")
        if nt != text:
            new_src[p] = (None, nt)
    print(f"  รวม ตัวเลข {tot['total']} | ผูกได้ {tot['ok']} ({100 * tot['ok'] / max(1, tot['total']):.0f}%) | กำกวม {tot['ambiguous']} | ไม่มีใน JSON {tot['none']}")
    if not apply:
        return print("  (ยังไม่เขียน — ใส่ --apply)")
    old = {p: p.read_text(encoding="utf-8") for p in new_src}
    for p, (m, t) in new_src.items():
        write_meta(p, m, t) if m is not None else p.write_text(t, encoding="utf-8")
    _json_cache.clear()
    after, errs = render()
    diff = [k for k in before if before[k] != after.get(k)]
    if errs or diff:
        for p, t in old.items():
            p.write_text(t, encoding="utf-8")
        sys.exit(f"  ✗ ผลหลังผูกไม่ตรงกับเดิม ({diff or errs[:2]}) — คืนต้นฉบับแล้ว")
    print(f"  ✓ เขียน {len(new_src)} ไฟล์ต้นฉบับ; ผลที่ render ตรงกับเดิมทุกตัวอักษร")


def cmd_lint():
    """ตัวเลขที่ยังพิมพ์มือต่อหัวข้อ"""
    import doc_link as dl
    tot = 0
    for fn, R, _, _ in sections():
        _, body = parse_meta((RSRC / fn).read_text(encoding="utf-8"))
        n, d = dl.count_plain(body), body.count("{{")
        tot += n
        print(f"  {('R' + str(R)) if R else fn:6s} พิมพ์มือ {n:4d} | ดึงจาก JSON {d:4d}")
    rep = (SRC / "REPORT.md").read_text(encoding="utf-8")
    print(f"  REPORT พิมพ์มือ {dl.count_plain(rep):4d} | ดึงจาก JSON {rep.count('{{'):4d}")
    print(f"  รวม RESULTS พิมพ์มือ {tot}")


def main(a):
    if not a:
        return print(__doc__)
    c = a[0]
    if c == "build":
        return cmd_build("--force" in a)
    if c == "check":
        return cmd_check()
    if c == "new":
        sc = a[a.index("--scripts") + 1] if "--scripts" in a else ""
        return cmd_new(int(a[1]), a[2], sc)
    if c == "set":
        return cmd_set(int(a[1]), a[2:])
    if c == "where":
        return print(find_file(int(a[1])))
    if c == "link":
        return cmd_link(a[1:])
    return {"ls": cmd_ls, "status": cmd_status, "split": cmd_split, "refresh": cmd_refresh, "lint": cmd_lint}[c]()


if __name__ == "__main__":
    main(sys.argv[1:])
