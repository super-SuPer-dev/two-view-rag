"""สร้างไฟล์ใน data/ ที่เดิมสร้างด้วยคำสั่งระหว่างทำงาน (TODO #17) — สูตรเดียวกับคำสั่งเดิมทุกไฟล์ (กู้จาก transcript 2026-11-26)

ไฟล์ที่สร้าง (ต้นทาง → ไฟล์):
  ConTEB parquet API (illuin-conteb/<ชุด>, split train)  → data/conteb/<ชุด>_{documents,queries}.parquet
  ConTEB esg-reports / us_constitution (split test; parquet API ใช้ไม่ได้ — REPORT หัวข้อ 8 ข้อ 5) → data/conteb/<ชุด>_*.parquet
  conteb.json          7 ชุดหลัก {ชุด: {docs: [{chunk_id, chunk}], queries: [{chunk_id, query}]}}
  conteb_heldout.json  8 ชุด held-out (กลุ่ม B / C) แบบเดียวกัน
  conteb_extra.json    us_constitution, esg-reports (queries มี gold หลายตัว)
  conteb_groupD.json   us_constitution test_8k / hard_test_8k, narrative_qa_non_0, football-max (hard_queries) — กลุ่ม D
  crawler.json         macja/CRAwLeR-PL, macja/CRAwLeR-DK (chunks + contextual_queries)
  wangchanx_heldout.json  คำถาม WangchanX-Legal train ที่จับคู่มาตราใน NitiBench ได้ และไม่ซ้ำคำถาม test สุ่ม 2,000 (seed 0)
  e2e_refs.json        คำตอบอ้างอิง covid-qa (ConTEB) และ NitiBench-CCL (reference_answer)
ไฟล์ที่ run_bench.py / prep_chunk_data.py สร้างอยู่แล้ว (qasper_*, nitibench_*, wangchanx_train, *_chunk.json) ไม่ทำที่นี่

ไม่ใช้ไลบรารี datasets: อ่านไฟล์ดิบของ repo บน Hugging Face (huggingface_hub, ใช้ cache ในเครื่องก่อน) ด้วย pandas / json
→ ไฟล์ .json ออกมาตรงกับไฟล์เดิมทุกไบต์ (ตรวจด้วย `check`); parquet ของ esg-reports / us_constitution เดิมเขียนด้วย datasets.to_parquet
  จึงตรงกันที่เนื้อหา ไม่ใช่ทุกไบต์

ใช้ (std venv):
  .venv/Scripts/python.exe tools/build_data.py            สร้างไฟล์ที่ยังไม่มี (ดาวน์โหลดเฉพาะที่ไม่มีใน cache)
  .venv/Scripts/python.exe tools/build_data.py check      สร้างทุกไฟล์ใหม่ในโฟลเดอร์ชั่วคราว แล้วเทียบ sha256 กับ data_manifest.txt (ไม่แตะ data/)
  .venv/Scripts/python.exe tools/build_data.py force <ไฟล์ ...>   สร้างไฟล์ที่ระบุใหม่ทับของเดิม
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[1]  # std_rag_bench/ (tools/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import hashlib
import json
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[1]
DATA = HERE / "data"

# esg-reports / us_constitution เดิมอยู่ในรายการด้วยแต่โหลดไม่ได้ (parquet API) จึงถูกข้าม → ย้ายไปอยู่ conteb_extra.json
MAIN = ["football", "geography", "covid-qa", "insurance", "squad-conteb-eval", "narrative-qa", "mldr-conteb-eval"]
HELDOUT = ["us-presidents", "scientists", "companies", "tech-qa", "maritime-qa", "physicists", "authors", "dates"]
TEST_SPLIT = ["esg-reports", "us_constitution"]  # parquet API (split train) ให้ข้อความ error → ใช้ไฟล์ดิบ split test


# ---------- ต้นทาง ----------
def hub_file(repo, path):
    """ไฟล์ดิบของ dataset repo บน Hugging Face — ใช้ cache ในเครื่องก่อน ถ้าไม่มีจึงดาวน์โหลด"""
    from huggingface_hub import hf_hub_download
    try:
        return hf_hub_download(repo, path, repo_type="dataset", local_files_only=True)
    except Exception:  # noqa: BLE001
        print(f"  ดาวน์โหลด {repo}/{path}")
        return hf_hub_download(repo, path, repo_type="dataset")


def conteb_parquet(out_dir, name, cfg):
    """data/conteb/<ชุด>_<cfg>.parquet (มีแล้วใช้เลย)"""
    p = out_dir / "conteb" / f"{name}_{cfg}.parquet"
    if p.exists():
        return p
    src = DATA / "conteb" / p.name
    p.parent.mkdir(parents=True, exist_ok=True)
    if src.exists() and out_dir != DATA:
        shutil.copy(src, p)
    elif name in TEST_SPLIT:
        pd.read_parquet(hub_file(f"illuin-conteb/{name}", f"{cfg}/test-00000-of-00001.parquet")).to_parquet(p)
    else:
        url = f"https://huggingface.co/api/datasets/illuin-conteb/{name}/parquet/{cfg}/train/0.parquet"
        print(f"  ดาวน์โหลด {url}")
        urllib.request.urlretrieve(url, p)
    return p


def dump(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)


# ---------- ไฟล์ ----------
def b_conteb(out_dir, names, fname):
    out = {}
    for d in names:
        D = pd.read_parquet(conteb_parquet(out_dir, d, "documents"))
        Q = pd.read_parquet(conteb_parquet(out_dir, d, "queries"))
        out[d] = {"docs": D[["chunk_id", "chunk"]].to_dict("records"), "queries": Q[["chunk_id", "query"]].to_dict("records")}
    dump(out, out_dir / fname)


def b_extra(out_dir):
    out = {}
    for n in ["us_constitution", "esg-reports"]:
        d = pd.read_parquet(conteb_parquet(out_dir, n, "documents"))
        q = pd.read_parquet(conteb_parquet(out_dir, n, "queries"))
        gold = q["chunk_ids"].map(list) if "chunk_ids" in q else q["chunk_id"].map(lambda x: [x])
        out[n] = {"docs": d[["chunk_id", "chunk"]].to_dict("records"),
                  "queries": [{"chunk_id": g[0], "gold": g, "query": t} for g, t in zip(gold, q["query"])]}
    dump(out, out_dir / "conteb_extra.json")


def _records(path):
    return pd.read_parquet(path).to_dict("records")


def b_groupD(out_dir):
    out = {}
    for n, splits in [("us_constitution", ["test_8k", "hard_test_8k"]), ("narrative_qa_non_0", ["train"]), ("football-max", ["train"])]:
        for s in splits:
            qcfg = "hard_queries" if n == "football-max" else "queries"
            d = _records(hub_file(f"illuin-conteb/{n}", f"documents/{s}-00000-of-00001.parquet"))
            q = _records(hub_file(f"illuin-conteb/{n}", f"{qcfg}/{s}-00000-of-00001.parquet"))
            gk = "chunk_ids" if "chunk_ids" in q[0] else "chunk_id"
            out[f"{n}:{s}"] = {"docs": [{"chunk_id": r["chunk_id"], "chunk": r["chunk"]} for r in d],
                               "queries": [{"chunk_id": (r[gk][0] if gk == "chunk_ids" else r[gk]),
                                            "gold": (list(r[gk]) if gk == "chunk_ids" else [r[gk]]), "query": r["query"]} for r in q]}
    dump(out, out_dir / "conteb_groupD.json")


def _jsonl(path):
    return [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]


def b_crawler(out_dir):
    out = {}
    for rid in ["macja/CRAwLeR-PL", "macja/CRAwLeR-DK"]:
        ch, q = _jsonl(hub_file(rid, "chunks.jsonl")), _jsonl(hub_file(rid, "contextual_queries.jsonl"))
        out[rid] = {"chunks": [dict(chunk_id=r["chunk_id"], chunk=r["chunk"], chunk_idx=r["chunk_idx"], impl=r["implicit_context_chunks"],
                                    expl=r["explicit_context_chunks"]) for r in ch],
                    "queries": [dict(chunk_id=r["chunk_id"], query=r["query"], used=r["utilized_context_chunk_ids"]) for r in q]}
    dump(out, out_dir / "crawler.json")


def b_wangchanx(out_dir):
    d = pd.read_parquet(DATA / "wangchanx_train.parquet")
    st = pd.read_parquet(DATA / "nitibench_statute.parquet")
    norm = lambda s: " ".join(str(s).split())  # noqa: E731
    idx = {norm(t): i for i, t in enumerate(st.section_content)}
    key = {(r.law_name.strip(), str(r.section_num).strip()): i for i, r in enumerate(st.itertuples())}
    testq = set(pd.read_parquet(DATA / "nitibench_ccl.parquet").question)
    qs = []
    for r in d.itertuples():
        g = []
        for c in r.positive_contexts:
            k = (str(c.get("law_name", "")).strip(), str(c.get("section_num", "")).strip()) if "law_name" in c else None
            i = key.get(k) if k else idx.get(norm(c["context"]))
            if i is not None:
                g.append(int(i))
        if g and r.question not in testq:
            qs.append({"q": r.question, "gold": sorted(set(g))})
    sel = np.random.default_rng(0).choice(len(qs), 2000, replace=False)
    dump([qs[i] for i in sorted(sel)], out_dir / "wangchanx_heldout.json")


def b_refs(out_dir):
    c = pd.read_parquet(conteb_parquet(out_dir, "covid-qa", "queries"))
    n = pd.read_parquet(DATA / "nitibench_ccl.parquet")
    dump({"covid-qa": dict(zip(c["query"], c["answer"])), "niti": dict(zip(n["question"], n["reference_answer"]))}, out_dir / "e2e_refs.json")


BUILD = {"conteb.json": lambda o: b_conteb(o, MAIN, "conteb.json"),
         "conteb_heldout.json": lambda o: b_conteb(o, HELDOUT, "conteb_heldout.json"),
         "conteb_extra.json": b_extra, "conteb_groupD.json": b_groupD, "crawler.json": b_crawler,
         "wangchanx_heldout.json": b_wangchanx, "e2e_refs.json": b_refs}


# ---------- ตรวจ ----------
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def manifest():
    want = {}
    for line in (HERE / "data_manifest.txt").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            h, _, name = line.split(None, 2)
            want[name] = h
    return want


def check():
    want, bad = manifest(), 0
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for name, fn in BUILD.items():
            fn(tmp)
            ok = sha(tmp / name) == want.get(name)
            bad += not ok
            print(f"  {'ตรงทุกไบต์' if ok else 'ไม่ตรง':10s} {name}")
        for n in TEST_SPLIT:  # parquet ที่เดิมเขียนด้วย datasets: เทียบเนื้อหา
            for cfg in ["documents", "queries"]:
                new = pd.read_parquet(hub_file(f"illuin-conteb/{n}", f"{cfg}/test-00000-of-00001.parquet"))
                old = pd.read_parquet(DATA / "conteb" / f"{n}_{cfg}.parquet")
                ok = new.astype(str).equals(old.astype(str))
                bad += not ok
                print(f"  {'เนื้อหาตรง' if ok else 'ไม่ตรง':10s} conteb/{n}_{cfg}.parquet")
    print("ผ่านทั้งหมด" if not bad else f"ไม่ตรง {bad} ไฟล์")
    sys.exit(1 if bad else 0)


def main():
    args = sys.argv[1:]
    if args[:1] == ["check"]:
        return check()
    names = args[1:] if args[:1] == ["force"] else [n for n in BUILD if not (DATA / n).exists()]
    for n in names:
        print(f"  สร้าง {n}")
        BUILD[n](DATA)
    print(f"  เสร็จ {len(names)} ไฟล์" if names else "  ไฟล์ครบแล้ว (ตรวจด้วย check)")


if __name__ == "__main__":
    main()
