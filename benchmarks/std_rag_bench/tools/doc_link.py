"""ผูกตัวเลขที่พิมพ์มือในต้นฉบับ (docs_src/) เข้ากับค่าใน results/*.json → {{v FILE :: key ... | FMT}}  (เรียกผ่าน docs.py link / lint)

หลัก: **ไม่ผูกผิด สำคัญกว่าผูกได้เยอะ** — ตัวเลขที่ผูกไม่ได้ยังเป็นข้อความเดิม (docs.py lint นับให้)
ผูกเมื่อผ่านทุกข้อ:
  1. มีค่าใน JSON ที่ format แล้วได้ข้อความเดิมตรงทุกตัวอักษร (จำนวนเต็มต้องเป็นจำนวนเต็มใน JSON; 1–2 หลักผูกได้แค่ key ที่เป็นจำนวน)
  2. คำบริบทที่เป็นชื่อ key ใน JSON (ชุด / โมเดล / วิธี) ต้องอยู่ใน path — หัวแถว "N2" ห้ามผูกกับ path ที่เป็น "naive"
  3. ทุกส่วนของ path ที่ไม่ใช่คำทั่วไป (summary, mean, score, ชื่อตัววัด ฯลฯ) ต้องมีคำตรงกับบริบท
     — กันการผูกค่าเฉลี่ยในตารางเข้ากับชุดเดียวที่บังเอิญได้ค่าเท่ากัน
  4. เหลือหลายตัว: คะแนนบริบทตัวแรกต้องมากกว่าตัวที่สอง
บริบท: ตาราง = ช่องที่ไม่มีตัวเลขในแถวนั้น + หัวคอลัมน์ + คำก่อนตัวเลขในช่องเดียวกัน; ข้อความ = คำก่อนตัวเลขในวลีเดียวกัน
ไฟล์ที่ค้น: meta `results:` ของหัวข้อนั้น; ใน REPORT = ไฟล์ของหัวข้อ [R…] ที่อ้างในหัวข้อย่อยเดียวกัน
docs.py link --apply ตรวจว่าผลที่ render ตรงกับเดิมทุกตัวอักษรก่อนเขียน (ไม่ตรง = คืนต้นฉบับ)
"""
from __future__ import annotations

import json
import re
from pathlib import Path

NUM = re.compile(r"(?<![\w.@/±×])([+−-]?\d[\d,]*(?:\.\d+)?)(?![\w.]|\.\d)")
SKIP = re.compile(r"`[^`]*`|\{\{.*?\}\}|\[R[^\]]*\]|https?://\S+|\(R\d+[^)]*\)")
STOP = {"the", "and", "of", "vs", "เทียบ", "แบบ", "ชุด", "ค่า", "เฉลี่ย"}
COUNT_KEYS = {"n", "n_q", "n_queries", "nq", "count", "n_docs", "n_chunks", "n_sets", "n_questions", "sig_up", "sig_down"}
GENERIC = {"summary", "mean", "value", "score", "all", "stats", "rows", "avg", "overall", "res", "results", "per", "by", "total",
           "rr", "main", "out", "data", "row", "ci", "diff", "delta", "std", "lo", "hi"}
METRIC = re.compile(r"^(ndcg|mrr|recall|hit|map|evrecall|f1|acc|hr|precision|p)\d*$")
CELL = re.compile(r"(?<!\\)\|")


SELECT_FIELDS = [("key",), ("method",), ("chunker", "mode"), ("condition", "strategy")]


def list_selector(lst, i):
    """ส่วนของ path ที่ชี้ตัวที่ i ในรายการ: ใช้ฟิลด์ที่ไม่ซ้ำ (เช่น method=BGE-M3) ถ้ามี — ไม่พังเมื่อสคริปต์เปลี่ยนลำดับแถว
    ไม่มีฟิลด์ที่ไม่ซ้ำ = ใช้เลขลำดับ (เปราะ: ตรวจเองถ้าลำดับเปลี่ยน)"""
    item = lst[i]
    if isinstance(item, dict):
        for fs in SELECT_FIELDS:
            vals = [item.get(f) for f in fs]
            if all(isinstance(v, str) and not any(b in v for b in ("&", " :: ", " | ", "]")) for v in vals):
                if sum(all(isinstance(x, dict) and x.get(f) == v for f, v in zip(fs, vals)) for x in lst) == 1:
                    return "&".join(f"{f}={v}" for f, v in zip(fs, vals))
    return str(i)


def leaves(x, path=(), labels=()):
    """(path สำหรับเข้าถึงค่า, คำของแต่ละส่วน) — รายการที่เป็น dict ใช้ฟิลด์ข้อความ (เช่นชื่อแถว) แทนเลขลำดับ"""
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, path + (str(k),), labels + (str(k),))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            lab = " ".join(str(w) for w in v.values() if isinstance(w, str)) if isinstance(v, dict) else ""
            yield from leaves(v, path + (list_selector(x, i),), labels + (lab or f"#{i}",))
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield path, labels, x


def spec_for(v, tok):
    """FMT ที่ทำให้ v แสดงเป็น tok ตรงทุกตัวอักษร (หรือ None)"""
    plain = tok.replace("−", "-").replace(",", "")
    try:
        float(plain)
    except ValueError:
        return None
    dec = len(plain.split(".")[1]) if "." in plain else 0
    flags = ("+" if plain.startswith("+") else "") + ("," if "," in tok else "")
    minus = "!" if "-" in tok else ""
    for mul in ("", "%"):
        val = v * 100 if mul else v
        spec = f"{flags}.{dec}f"
        s = format(val, spec)
        if not minus:
            s = s.replace("-", "−")
        if s == tok and not (abs(float(plain)) == 0 and v != 0):
            return mul + minus + spec
    return None


def words(s):
    return {w for w in re.findall(r"[a-z0-9]+|[ก-๙]+", str(s).lower().replace("-", "").replace("_", " ")) if w not in STOP}


def specific(ws):
    return {w for w in ws if w not in GENERIC and not METRIC.match(w) and not w.startswith("#") and not w.isdigit()}


class Index:
    def __init__(self, res_dir: Path, files):
        self.L = []
        for f in files:
            p = res_dir / f
            if p.suffix != ".json" or not p.exists():
                continue
            try:
                obj = json.loads(p.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            for path, labels, v in leaves(obj):
                if all(" :: " not in k and "}}" not in k and " | " not in k for k in path):
                    comps = [words(lab) for lab in labels]
                    self.L.append((f, path, v, set().union(*comps) if comps else set(), comps))
        self.vocab = set().union(*(e[3] for e in self.L)) if self.L else set()

    def match(self, tok, ctx, table):
        plain = tok.lstrip("+−-").replace(",", "")
        is_int = "." not in plain
        cand = []
        for f, path, v, w, comps in self.L:
            sp = spec_for(v, tok)
            if not sp:
                continue
            if is_int and (not float(v).is_integer() or sp.startswith("%")):
                continue
            if is_int and len(plain) <= 2 and path[-1].lower() not in COUNT_KEYS:
                continue
            cand.append((f, path, sp, w, comps))
        if not cand:
            return None, "none"
        need = ctx & self.vocab
        keep = []
        for f, path, sp, w, comps in cand:
            if not need <= w:
                continue
            if any(specific(c) and not (specific(c) & ctx) for c in comps):
                continue
            keep.append((len(ctx & w), f, path, sp))
        if not keep:
            return None, "ambiguous"
        keep.sort(key=lambda x: -x[0])
        ok = keep[0][0] >= 1 and (len(keep) == 1 or keep[0][0] > keep[1][0])
        return (keep[0] if ok else None), ("ok" if ok else "ambiguous")


def directive(f, path, sp):
    return "{{v " + " :: ".join((f,) + tuple(path)) + " | " + sp + "}}"


def link_text(text, index_for_line, stats):
    """แทนตัวเลขในข้อความ; index_for_line(i) → Index ของบรรทัด i (หรือ None)"""
    out, header, in_code = [], None, False
    for i, ln in enumerate(text.split("\n")):
        if ln.startswith("```"):
            in_code = not in_code
        idx = index_for_line(i)
        table = ln.startswith("|")
        if not table:
            header = None
        if in_code or idx is None or ln.startswith("#") or ln.startswith("<!--"):
            out.append(ln)
            continue
        if table:
            cells = CELL.split(ln.strip().strip("|"))
            if header is None:
                header = [c.strip() for c in cells]
                out.append(ln)
                continue
            if set(ln.strip()) <= set("|-: "):
                out.append(ln)
                continue
            row_ctx = set().union(*(words(c) for c in cells if not NUM.search(SKIP.sub("", c))))
        masked = SKIP.sub(lambda m: "\0" * len(m.group(0)), ln)
        pieces, last = [], 0
        for m in NUM.finditer(masked):
            tok = m.group(1)
            plain = tok.lstrip("+−-").replace(",", "")
            if "\0" in tok:
                continue
            if "." not in plain and (len(plain) <= 2 or (len(plain) == 4 and plain.startswith(("19", "20")))) and not table:
                continue
            if table:
                col = len(CELL.findall(ln[:m.start()])) - 1
                cell_pre = CELL.split(ln[:m.start()])[-1]
                hd = header[col] if 0 <= col < len(header) else ""
                # ช่องแบบ "a / b" ใต้หัว "X / Y": ตัวเลขลำดับที่ k ใช้หัวส่วนที่ k (+ คำที่ทุกส่วนมีร่วมกัน)
                parts = [p for p in hd.split(" / ")]
                k = len(NUM.findall(SKIP.sub("", cell_pre)))
                n_in = len(NUM.findall(SKIP.sub("", CELL.split(ln)[col + 1] if col + 1 < len(CELL.split(ln)) else "")))
                if len(parts) > 1 and n_in == len(parts) and k < len(parts):
                    others = set().union(*(words(p) for j, p in enumerate(parts) if j != k))
                    hw = words(parts[k]) | (words(hd) - others - set().union(*(words(p) for p in parts)))
                else:
                    hw = words(hd)
                ctx = row_ctx | hw | words(re.split(r"\d", cell_pre)[-1])
            else:
                ctx = words(re.split(r"[,;:(—]|\d", ln[:m.start()])[-1][-40:])
            stats["total"] += 1
            best, why = idx.match(tok, ctx, table)
            stats[why] += 1
            if best:
                _, f, path, sp = best
                pieces += [ln[last:m.start()], directive(f, path, sp)]
                last = m.end()
        out.append("".join(pieces) + ln[last:])
    return "\n".join(out)


def count_plain(text):
    """จำนวนตัวเลขที่ยังพิมพ์มือ (ไม่นับใน {{...}}, code, [R…], หัวข้อ, จำนวนเต็ม ≤ 2 หลัก)"""
    n = 0
    for ln in text.split("\n"):
        if ln.startswith("#") or set(ln.strip()) <= set("|-: "):
            continue
        masked = SKIP.sub(lambda m: "\0" * len(m.group(0)), ln)
        for m in NUM.finditer(masked):
            plain = m.group(1).lstrip("+−-").replace(",", "")
            if "\0" not in m.group(1) and not ("." not in plain and len(plain) <= 2):
                n += 1
    return n
