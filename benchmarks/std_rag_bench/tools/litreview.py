"""ทบทวนวรรณกรรมเป็นระบบตาม litreview/PROTOCOL.md (ล็อกก่อนค้น)

  litreview.py search                 ค้นทุกคำค้นใน queries.json (arXiv + OpenAlex + snowball) → litreview/raw/*.json  (ช้า: arXiv เว้น 3 วินาที/คำขอ)
  litreview.py merge                  รวม + ตัดซ้ำ → litreview/records.json, records.csv
  litreview.py next title|abstract N  พิมพ์ระเบียนที่ยังไม่คัดกรองในขั้นนั้น N รายการ (ไว้ให้ผู้คัดกรองอ่าน)
  litreview.py decide FILE            บันทึกการตัดสินจากไฟล์ (บรรทัดละ: rid ;; stage ;; include|exclude|maybe ;; รหัสเกณฑ์ ;; เหตุผล [;; lineage])
  litreview.py recheck N              สุ่ม N ระเบียนที่คัดออกในขั้น abstract (seed คงที่) ไว้ตัดสินซ้ำแบบไม่ดูผลเดิม
  litreview.py prisma                 นับทุกขั้น → litreview/PRISMA.md
  litreview.py status                 สรุปความคืบหน้า
  litreview.py watch                  ติดตามงานใหม่: ค้นคำค้นเดิมสด ๆ แล้วรายงานเฉพาะที่ยังไม่เคยเห็น → litreview/watch/<วันที่>.md
                                      (ไม่แตะ raw/, records, screening, PRISMA — ใช้ตัวนี้แทน search --force เมื่อแค่อยากรู้ว่ามีอะไรใหม่)

ไฟล์ screening.csv เก็บทุกการตัดสิน (ตัดสินซ้ำได้ — แถวล่าสุดของ rid + stage ชนะ)
"""
from __future__ import annotations

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[1]  # std_rag_bench/ (tools/)
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import csv  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import urllib.parse  # noqa: E402
import urllib.request  # noqa: E402
import xml.etree.ElementTree as ET  # noqa: E402
from datetime import date  # noqa: E402
from pathlib import Path  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[1]
LR = HERE / "litreview"
RAW = LR / "raw"
Q = json.loads((LR / "queries.json").read_text(encoding="utf-8"))
UA = {"User-Agent": "litreview-script/1.0 (academic literature review)"}
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom", "os": "http://a9.com/-/spec/opensearch/1.1/"}
SCREEN = LR / "screening.csv"
WATCH = LR / "watch"
SCREEN_COLS = ["rid", "stage", "decision", "code", "reason", "lineage", "date"]


def get(url, tries=6):
    for k in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90).read()
        except Exception as e:  # noqa: BLE001
            if k == tries - 1:
                raise
            wait = 30 * 2 ** k if ("429" in str(e) or "401" in str(e)) else 5 * (k + 1)  # 429 / 401 ชั่วคราว = ถูกจำกัดอัตรา → รอนานขึ้นเรื่อยๆ
            print(f"    ลองใหม่ใน {wait} วินาที ({e})", flush=True)
            time.sleep(wait)


# ---------- ค้น ----------
def arxiv_search(q):
    out, start, total = [], 0, None
    while total is None or start < total:
        url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
            {"search_query": q, "start": start, "max_results": 200, "sortBy": "relevance"})
        root = ET.fromstring(get(url))
        total = int(root.find("os:totalResults", NS).text)
        es = root.findall("a:entry", NS)
        for e in es:
            aid = e.find("a:id", NS).text.rsplit("/abs/", 1)[-1]
            out.append({"arxiv": re.sub(r"v\d+$", "", aid), "title": " ".join(e.find("a:title", NS).text.split()),
                        "abstract": " ".join(e.find("a:summary", NS).text.split()), "published": e.find("a:published", NS).text[:10],
                        "authors": [x.find("a:name", NS).text for x in e.findall("a:author", NS)],
                        "doi": (e.find("arxiv:doi", NS).text if e.find("arxiv:doi", NS) is not None else ""),
                        "journal_ref": (e.find("arxiv:journal_ref", NS).text if e.find("arxiv:journal_ref", NS) is not None else ""),
                        "comment": (e.find("arxiv:comment", NS).text if e.find("arxiv:comment", NS) is not None else "")})
        start += 200
        time.sleep(3)
        if not es:
            break
    return out, total


def oa_abstract(inv):
    if not inv:
        return ""
    pos = [(i, w) for w, ii in inv.items() for i in ii]
    return " ".join(w for _, w in sorted(pos))


def oa_record(w):
    ids = w.get("ids") or {}
    ax = ""
    for loc in w.get("locations") or []:
        m = re.search(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})", (loc.get("landing_page_url") or "") + " " + (loc.get("pdf_url") or ""))
        if m:
            ax = m.group(1)
    doi = (w.get("doi") or "").replace("https://doi.org/", "").lower()
    m = re.match(r"10\.48550/arxiv\.(\d{4}\.\d{4,5})", doi)
    if m:
        ax = ax or m.group(1)
    src = ((w.get("primary_location") or {}).get("source") or {}).get("display_name") or ""
    return {"openalex": ids.get("openalex", w.get("id", "")).rsplit("/", 1)[-1], "arxiv": ax, "doi": doi, "title": " ".join((w.get("title") or "").split()),
            "abstract": oa_abstract(w.get("abstract_inverted_index")), "published": w.get("publication_date") or "",
            "authors": [a["author"]["display_name"] for a in (w.get("authorships") or [])], "venue": src, "type": w.get("type", ""),
            "language": w.get("language") or ""}


def openalex_search(flt):
    # ใช้ page= (cursor= เกินหน้าแรกต้องมี API key ตั้งแต่ 2026; ไม่สร้าง key เพราะต้องใช้อีเมลผู้ใช้)
    out, page, total = [], 1, None
    sel = "id,ids,doi,title,publication_date,authorships,primary_location,locations,abstract_inverted_index,type,language"
    while total is None or len(out) < total:
        url = "https://api.openalex.org/works?" + urllib.parse.urlencode({"filter": flt, "per-page": 200, "page": page, "select": sel})
        d = json.loads(get(url))
        total = d["meta"]["count"]
        out += [oa_record(w) for w in d["results"]]
        if not d["results"]:
            break
        page += 1
        time.sleep(0.5)
    return out, total


def openalex_id_for_arxiv(aid):
    d = json.loads(get("https://api.openalex.org/works?" + urllib.parse.urlencode({"filter": f"doi:10.48550/arxiv.{aid}", "select": "id,title"})))
    if d["results"]:
        return d["results"][0]["id"].rsplit("/", 1)[-1], d["results"][0]["title"]
    d = json.loads(get("https://api.openalex.org/works?" + urllib.parse.urlencode({"search": aid, "select": "id,title"})))
    return (d["results"][0]["id"].rsplit("/", 1)[-1], d["results"][0]["title"]) if d["results"] else (None, None)


def cmd_search(force=False):
    """ทำต่อได้: คำค้นที่มีไฟล์ใน raw/ และ log แล้วจะข้าม (ใส่ --force เพื่อค้นใหม่ทั้งหมด)"""
    RAW.mkdir(parents=True, exist_ok=True)
    lp = LR / "search_log.json"
    log = json.loads(lp.read_text(encoding="utf-8")) if lp.exists() and not force else {"date": str(date.today()), "runs": []}
    done = {(x["id"], x["source"]) for x in log["runs"]}
    frm = Q["date_from"]

    def save(qid, source, query, recs, tot, note=""):
        (RAW / f"{'arxiv' if source == 'arxiv' else 'openalex'}_{qid}.json").write_text(json.dumps(recs, ensure_ascii=False, indent=0), encoding="utf-8")
        log["runs"].append({"id": qid, "source": source, "query": query, "total_reported": tot, "kept_from_date": len(recs), **({"note": note} if note else {})})
        lp.write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")  # บันทึกทุกคำค้น เผื่อหยุดกลางทาง

    for q in Q["queries"]:
        if q.get("arxiv") and (q["id"], "arxiv") not in done:
            recs, tot = arxiv_search(q["arxiv"])
            recs = [r for r in recs if r["published"] >= frm]
            save(q["id"], "arxiv", q["arxiv"], recs, tot)
            print(f"  {q['id']} arXiv: {tot} → {len(recs)} (ตั้งแต่ {frm})", flush=True)
        if q.get("openalex") and (q["id"], "openalex") not in done:
            recs, tot = openalex_search(f"title_and_abstract.search:{q['openalex']},from_publication_date:{frm}")
            save(q["id"], "openalex", q["openalex"], recs, tot)
            print(f"  {q['id']} OpenAlex: {tot} → {len(recs)}", flush=True)
    for s in Q["snowball"]:
        if (s["id"], "openalex-cites") in done:
            continue
        wid, title = openalex_id_for_arxiv(s["cites_arxiv"])
        if not wid:
            print(f"  {s['id']}: ไม่พบ {s['label']} ใน OpenAlex")
            save(s["id"], "openalex-cites", s["label"], [], 0, "ไม่พบงานต้นทาง")
            continue
        recs, tot = openalex_search(f"cites:{wid}")
        save(s["id"], "openalex-cites", f"cites:{wid} ({title})", recs, tot)
        print(f"  {s['id']} งานที่อ้าง {s['label']} ({wid}): {tot}", flush=True)


# ---------- ติดตามงานใหม่ (หลังการทบทวน) ----------
def watch_fetch():
    """ค้นทุกคำค้นเดิมสด ๆ → (ระเบียน, รายการคำค้นที่ล้มหรือได้ไม่ครบ) ไม่เขียนไฟล์ใด ๆ"""
    frm, stage_of = Q["date_from"], stage_by_query()
    jobs = []  # (qid, source, ฟังก์ชันคืน (ระเบียน, จำนวนที่แหล่งรายงาน, จำนวนที่ดึงได้))

    def ax(query):
        recs, tot = arxiv_search(query)
        return [r for r in recs if r["published"] >= frm], tot, len(recs)

    def oa(flt):
        recs, tot = openalex_search(flt)
        return recs, tot, len(recs)

    def cites(aid):
        wid, _ = openalex_id_for_arxiv(aid)
        if not wid:
            raise LookupError(f"ไม่พบ arXiv {aid} ใน OpenAlex")
        return oa(f"cites:{wid}")

    for q in Q["queries"]:
        if q.get("arxiv"):
            jobs.append((q["id"], "arxiv", lambda s=q["arxiv"]: ax(s)))
        if q.get("openalex"):
            jobs.append((q["id"], "openalex", lambda s=q["openalex"]: oa(f"title_and_abstract.search:{s},from_publication_date:{frm}")))
    jobs += [(s["id"], "openalex-cites", lambda a=s["cites_arxiv"]: cites(a)) for s in Q["snowball"]]
    out, problems = [], []
    for i, (qid, source, run) in enumerate(jobs, 1):
        try:
            recs, tot, got = run()
        except Exception as e:  # noqa: BLE001  คำค้นเดียวล้มไม่ให้เสียทั้งรอบ — รอบหน้าจะเจอเองเพราะเทียบกับรายการที่เคยเห็น
            problems.append(f"{qid} {source}: ล้ม ({e})")
            print(f"  [{i}/{len(jobs)}] {problems[-1]}", flush=True)
            continue
        if got < tot:
            problems.append(f"{qid} {source}: ได้ไม่ครบ {got} / {tot}")
        for r in recs:
            r["hits"], r["stage1"] = [f"{qid}/{source}"], stage_of[qid]
        out += recs
        print(f"  [{i}/{len(jobs)}] {qid} {source}: {len(recs)}", flush=True)
    return out, problems


def watch_report(new, problems, today, since):
    close = [r for r in new if r["stage1"] == "abstract"]
    broad = [r for r in new if r["stage1"] == "title"]

    def head(r):
        return f"[{r['title']}]({url_of(r)}) — {r.get('published') or 'ไม่ทราบวันที่'}"

    L = [f"# งานใหม่ที่พบ {today} (สร้างอัตโนมัติด้วย `tools/litreview.py watch`)", "",
         f"เทียบกับการทบทวนเมื่อ {since} และรอบ watch ก่อนหน้า: ใหม่ {len(new)} รายการ (ใกล้เรื่อง {len(close)}, คำค้นกว้าง {len(broad)})",
         "รายการ \"ใหม่\" คือยังไม่เคยเห็น ไม่ได้แปลว่าเพิ่งเผยแพร่ (ฐานข้อมูลเก็บงานเข้าช้าได้) และยังไม่ได้คัดกรอง", "",
         "ดูแต่ละงาน: (1) มีใครทำ N2 / P-pool แล้วไหม (2) มีการรวมคะแนน index แบบมีกับไม่มีบริบทไหม (3) มีผลขัดกับคำอธิบายกลไกของเราไหม"]
    if problems:
        L += ["", "## คำค้นที่มีปัญหา (รอบนี้อาจตกหล่น)", ""] + [f"- {p}" for p in problems]
    L += ["", f"## ใกล้เรื่อง: คำค้นแคบและงานที่อ้าง paper หลัก ({len(close)})"]
    for r in close:
        L += ["", f"### {head(r)}", "", f"พบจาก: {', '.join(r['hits'])}", "", r.get("abstract") or "(ไม่มี abstract)"]
    L += ["", f"## จากคำค้นกว้าง: ดูชื่อเรื่องพอ ({len(broad)})", ""] + [f"- {head(r)} ({', '.join(r['hits'])})" for r in broad]
    return "\n".join(L) + "\n"


def cmd_watch():
    """ค้นใหม่แล้วรายงานเฉพาะงานที่ไม่อยู่ใน records.json และไม่เคยรายงาน — เขียนใน litreview/watch/ เท่านั้น"""
    WATCH.mkdir(parents=True, exist_ok=True)
    sp = WATCH / "seen.json"
    state = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {"runs": [], "records": []}
    seen = {k for r in load_records().values() for k in keys_of(r)} | {tuple(k) for r in state["records"] for k in r["keys"]}
    recs, problems = watch_fetch()
    if not recs:
        sys.exit("  ไม่ได้ระเบียนเลย (เครือข่ายหรือ API มีปัญหา) — ไม่บันทึกรอบนี้")
    new = [r for r in dedupe(recs) if not any(k in seen for k in keys_of(r))]
    new.sort(key=lambda r: (r.get("published") or "", r.get("title") or ""), reverse=True)
    today = str(date.today())
    report = ""
    if new or problems:
        path, n = WATCH / f"{today}.md", 2
        while path.exists():  # รันซ้ำวันเดียวกันไม่เขียนทับรายงานเดิม
            path, n = WATCH / f"{today}_{n}.md", n + 1
        since = json.loads((LR / "search_log.json").read_text(encoding="utf-8"))["date"]
        path.write_text(watch_report(new, problems, today, since), encoding="utf-8")
        report = path.name
    # บันทึก seen หลังเขียนรายงาน: ถ้าหยุดกลางทาง รอบหน้าจะรายงานซ้ำ ดีกว่าหาย
    state["records"] += [{"rid": rid_of(r), "title": r["title"], "first_seen": today, "keys": keys_of(r)} for r in new]
    state["runs"].append({"date": today, "n_fetched": len(recs), "n_new": len(new),
                          "n_new_close": sum(r["stage1"] == "abstract" for r in new), "problems": problems, "report": report})
    sp.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  ใหม่ {len(new)} (ใกล้เรื่อง {state['runs'][-1]['n_new_close']}), คำค้นมีปัญหา {len(problems)}" +
          (f" → litreview/watch/{report}" if report else " → ไม่มีรายงาน"))


# ---------- รวม + ตัดซ้ำ ----------
def norm_title(t):
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()


def keys_of(r):
    """กุญแจตัดซ้ำของระเบียน: arXiv id, DOI, ชื่อเรื่องที่ normalize"""
    return [k for k in (("ax", r.get("arxiv")), ("doi", r.get("doi")), ("t", norm_title(r.get("title")))) if k[1]]


def rid_of(r):
    return f"ax:{r['arxiv']}" if r.get("arxiv") else (f"doi:{r['doi']}" if r.get("doi") else f"oa:{r.get('openalex', '')}")


def url_of(r):
    return f"https://arxiv.org/abs/{r['arxiv']}" if r.get("arxiv") else (f"https://doi.org/{r['doi']}" if r.get("doi") else
                                                                          f"https://openalex.org/{r.get('openalex', '')}")


def stage_by_query():
    return {q["id"]: q["stage1"] for q in Q["queries"]} | {s["id"]: "abstract" for s in Q["snowball"]}


def dedupe(recs):
    """รวมระเบียนที่มีกุญแจซ้ำกัน (แต่ละระเบียนต้องมี hits และ stage1 แล้ว)"""
    merged, key_of = [], {}
    for r in recs:
        keys = keys_of(r)
        hit = next((key_of[k] for k in keys if k in key_of), None)
        if hit is None:
            merged.append(dict(r))
            hit = len(merged) - 1
        else:
            m = merged[hit]
            m["hits"] = sorted(set(m["hits"] + r["hits"]))
            if r["stage1"] == "abstract":
                m["stage1"] = "abstract"
            for k in ("arxiv", "doi", "openalex", "venue", "journal_ref", "comment"):
                if r.get(k) and not m.get(k):
                    m[k] = r[k]
            if len(r.get("abstract") or "") > len(m.get("abstract") or ""):
                m["abstract"] = r["abstract"]
        for k in keys:
            key_of.setdefault(k, hit)
    return merged


def cmd_merge():
    stage_of = stage_by_query()
    recs, n_raw = [], 0
    for f in sorted(RAW.glob("*.json")):
        src, qid = f.stem.split("_", 1)
        for r in json.loads(f.read_text(encoding="utf-8")):
            n_raw += 1
            r["hits"] = [f"{qid}/{src}"]
            r["stage1"] = stage_of[qid]
            recs.append(r)
    merged = dedupe(recs)
    known = set()  # paper ที่มีไฟล์ใน docs_src/papers แล้ว (เทียบทั้ง arXiv id และ DOI)
    for f in (HERE / "docs_src" / "papers").glob("*.md"):
        t = f.read_text(encoding="utf-8")
        known |= {("ax", m) for m in re.findall(r"^arxiv: (\S+)", t, re.M)} | {("doi", m.lower()) for m in re.findall(r"^doi: (\S+)", t, re.M)}
    for r in merged:
        r["rid"] = rid_of(r)
        r["year"] = (r.get("published") or "")[:4]
        r["known"] = ("ax", r.get("arxiv")) in known or ("doi", (r.get("doi") or "").lower()) in known
    (LR / "records.json").write_text(json.dumps(merged, ensure_ascii=False, indent=0), encoding="utf-8")
    with (LR / "records.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["rid", "year", "title", "authors", "venue", "arxiv", "doi", "stage1", "hits", "known"])
        for r in merged:
            w.writerow([r["rid"], r["year"], r["title"], "; ".join(r.get("authors", [])[:6]), r.get("venue") or r.get("journal_ref") or "",
                        r.get("arxiv", ""), r.get("doi", ""), r["stage1"], " ".join(r["hits"]), int(r["known"])])
    meta = {"n_raw": n_raw, "n_unique": len(merged), "n_duplicates": n_raw - len(merged),
            "n_stage1_title": sum(r["stage1"] == "title" for r in merged), "n_stage1_abstract": sum(r["stage1"] == "abstract" for r in merged),
            "n_known": sum(r["known"] for r in merged)}
    (LR / "merge_stats.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("  " + ", ".join(f"{k}={v}" for k, v in meta.items()))


# ---------- คัดกรอง ----------
def load_records():
    return {r["rid"]: r for r in json.loads((LR / "records.json").read_text(encoding="utf-8"))}


def load_screen():
    """{(rid, stage): แถวล่าสุด}"""
    out = {}
    if SCREEN.exists():
        with SCREEN.open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                out[(row["rid"], row["stage"])] = row
    return out


def pending(stage):
    R, S = load_records(), load_screen()
    if stage == "title":
        return [r for r in R.values() if r["stage1"] == "title" and (r["rid"], "title") not in S]
    # ขั้น abstract: ทุกระเบียนที่ไม่ได้ถูกคัดออกในขั้นชื่อเรื่อง
    return [r for r in R.values() if (r["rid"], "abstract") not in S
            and (r["stage1"] == "abstract" or S.get((r["rid"], "title"), {}).get("decision") in ("include", "maybe"))]


def cmd_next(stage, n):
    ps = pending(stage)
    print(f"  ค้างขั้น {stage}: {len(ps)}")
    for r in ps[:n]:
        if stage == "title":
            print(f"{r['rid']} | {r['year']} | {r['title']}")
        else:
            ab = r.get("abstract") or "(ไม่มี abstract)"
            print(f"### {r['rid']} | {r['year']} | {r['title']} | {r.get('venue') or r.get('journal_ref') or 'arXiv'}{' | [มีในรายการเดิม]' if r.get('known') else ''}\n{ab}\n")


def cmd_decide(path):
    R = load_records()
    rows, bad = [], []
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        if not ln.strip() or ln.startswith("#"):
            continue
        p = [x.strip() for x in ln.split(";;")]
        if len(p) < 5 or p[0] not in R or p[1] not in ("title", "abstract", "recheck") or p[2] not in ("include", "exclude", "maybe"):
            bad.append(ln)
            continue
        rows.append(dict(zip(SCREEN_COLS, p[:5] + [p[5] if len(p) > 5 else "", str(date.today())])))
    new = not SCREEN.exists()
    with SCREEN.open("a", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, SCREEN_COLS)
        if new:
            w.writeheader()
        w.writerows(rows)
    print(f"  บันทึก {len(rows)} การตัดสิน" + (f"; ข้าม {len(bad)} บรรทัดที่รูปแบบผิด:" if bad else ""))
    for b in bad[:10]:
        print("   ✗", b[:150])


def cmd_recheck(n):
    S = load_screen()
    ex = sorted(r for (r, st), row in S.items() if st == "abstract" and row["decision"] == "exclude")
    R = load_records()
    random.seed(20261128)
    for rid in random.sample(ex, min(n, len(ex))):
        r = R[rid]
        print(f"### {rid} | {r['year']} | {r['title']}\n{r.get('abstract') or '(ไม่มี abstract)'}\n")


# ---------- PRISMA ----------
def cmd_prisma():
    log = json.loads((LR / "search_log.json").read_text(encoding="utf-8"))
    ms = json.loads((LR / "merge_stats.json").read_text(encoding="utf-8"))
    R, S = load_records(), load_screen()
    t_ex = [k for k, v in S.items() if k[1] == "title" and v["decision"] == "exclude"]
    ab = {k[0]: v for k, v in S.items() if k[1] == "abstract"}
    inc = [r for r, v in ab.items() if v["decision"] == "include"]
    exc = [r for r, v in ab.items() if v["decision"] == "exclude"]
    by_code = {}
    for r, v in ab.items():
        if v["decision"] == "exclude":
            by_code[v["code"]] = by_code.get(v["code"], 0) + 1
    t_code = {}
    for k in t_ex:
        c = S[k]["code"]
        t_code[c] = t_code.get(c, 0) + 1
    inc_code, lin = {}, {}
    for r in inc:
        for c in re.findall(r"I\d|E7", ab[r]["code"]):
            inc_code[c] = inc_code.get(c, 0) + 1
        for ln in [x.strip() for x in ab[r]["lineage"].split(",") if x.strip()]:
            lin[ln] = lin.get(ln, 0) + 1
    rc = [v for (r, st), v in S.items() if st == "recheck"]
    agree = sum(ab[v["rid"]]["decision"] == v["decision"] for v in rc if v["rid"] in ab)
    L = [f"# PRISMA — การทบทวนวรรณกรรมเป็นระบบ (สร้างอัตโนมัติด้วย `tools/litreview.py prisma`; ค้นเมื่อ {log['date']})", "",
         "## การค้น", "", "| คำค้น | แหล่ง | คำค้นจริง | จำนวนที่แหล่งรายงาน | เก็บ (ตั้งแต่ " + Q["date_from"] + ") |", "|---|---|---|---|---|"]
    L += [f"| {x['id']} | {x['source']} | `{x['query']}` | {x['total_reported']:,} | {x['kept_from_date']:,} |" for x in log["runs"]]
    L += ["", "## จำนวนแต่ละขั้น", "", "| ขั้น | จำนวน |", "|---|---|",
          f"| ระเบียนจากทุกแหล่ง (ก่อนตัดซ้ำ) | {ms['n_raw']:,} |", f"| ตัดซ้ำ | {ms['n_duplicates']:,} |", f"| ระเบียนไม่ซ้ำ | {ms['n_unique']:,} |",
          f"| — คัดกรองขั้นแรกด้วยชื่อเรื่อง (มาจากคำค้นกว้างเท่านั้น) | {ms['n_stage1_title']:,} |",
          f"| — คัดออกที่ขั้นชื่อเรื่อง | {len(t_ex):,} |",
          f"| คัดกรองด้วย abstract | {len(ab):,} (ค้าง {len(pending('abstract')):,}) |",
          f"| — คัดออกที่ขั้น abstract | {len(exc):,} |", f"| — ไม่แน่ใจ (maybe) | {sum(v['decision'] == 'maybe' for v in ab.values()):,} |",
          f"| **ผ่านเกณฑ์** | **{len(inc):,}** (ในนั้นมีในรายการเดิมของเว็บ {sum(R[r]['known'] for r in inc if r in R):,}) |", ""]
    L += ["## เหตุผลที่คัดออก", "", "| เกณฑ์ | ขั้นชื่อเรื่อง | ขั้น abstract |", "|---|---|---|"]
    L += [f"| {c} | {t_code.get(c, 0)} | {by_code.get(c, 0)} |" for c in sorted(set(t_code) | set(by_code))]
    L += ["", "## งานที่ผ่านตามเกณฑ์และสายวิธี", "", "| เกณฑ์ | จำนวน |", "|---|---|"] + [f"| {c} | {n} |" for c, n in sorted(inc_code.items())]
    L += ["", "| สายวิธี | จำนวน |", "|---|---|"] + [f"| {c} | {n} |" for c, n in sorted(lin.items(), key=lambda x: -x[1])]
    if rc:
        L += ["", f"## ตรวจความสม่ำเสมอ: ตัดสินซ้ำ {len(rc)} ระเบียนที่คัดออกในขั้น abstract (ไม่ดูผลเดิม) → ตรงกัน {agree} / {len(rc)}"]
    (LR / "PRISMA.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    # summary.json: ตัวเลขทุกขั้น + รายการงานที่ผ่าน — ให้ REPORT ({{v ../litreview/summary.json :: …}}) และเว็บ (#18) อ่านจากที่เดียว
    included = []
    for rid in sorted(inc, key=lambda x: (-int(R[x]["year"] or 0), R[x]["title"])):
        r, v = R[rid], ab[rid]
        included.append({"rid": rid, "title": r["title"], "year": int(r["year"] or 0), "venue": r.get("venue") or r.get("journal_ref") or "arXiv",
                         "authors": r.get("authors", [])[:6], "url": url_of(r), "codes": re.findall(r"I\d|E7", v["code"]),
                         "lineage": [x.strip() for x in v["lineage"].split(",") if x.strip()], "reason": v["reason"], "known": bool(r.get("known")),
                         "hits": r["hits"]})
    S_ = {"date": log["date"], "date_from": Q["date_from"], "n_raw": ms["n_raw"], "n_duplicates": ms["n_duplicates"], "n_unique": ms["n_unique"],
          "n_title_stage": ms["n_stage1_title"], "n_title_excluded": len(t_ex), "n_abstract_screened": len(ab), "n_abstract_excluded": len(exc),
          "n_maybe": sum(v["decision"] == "maybe" for v in ab.values()), "n_included": len(inc), "n_included_known": sum(x["known"] for x in included),
          "n_included_new": sum(not x["known"] for x in included), "by_criterion": inc_code, "by_lineage": lin,
          "excluded_title_by_code": t_code, "excluded_abstract_by_code": by_code, "recheck": {"n": len(rc), "agree": agree},
          "searches": log["runs"], "included": included}
    (LR / "summary.json").write_text(json.dumps(S_, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  เขียน litreview/PRISMA.md: ไม่ซ้ำ {ms['n_unique']}, ผ่าน {len(inc)}")


def cmd_status():
    R, S = load_records(), load_screen()
    print(f"  ระเบียน {len(R)} | ค้างขั้นชื่อเรื่อง {len(pending('title'))} | ค้างขั้น abstract {len(pending('abstract'))} | ตัดสินแล้ว {len(S)}")


def main(a):
    cmd = a[0] if a else "status"
    if cmd == "search":
        cmd_search("--force" in a)
    elif cmd == "merge":
        cmd_merge()
    elif cmd == "next":
        cmd_next(a[1], int(a[2]) if len(a) > 2 else 50)
    elif cmd == "decide":
        cmd_decide(a[1])
    elif cmd == "recheck":
        cmd_recheck(int(a[1]))
    elif cmd == "prisma":
        cmd_prisma()
    elif cmd == "status":
        cmd_status()
    elif cmd == "watch":
        cmd_watch()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
