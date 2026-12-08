"""เว็บ HTML ในเครื่อง (todo #18): docs_src/papers + docs_src/pipelines + results/*.json → site/index.html

  site.py build                 สร้าง site/index.html (ไฟล์เดียว เปิดด้วย file:// ได้, ไม่ใช้เน็ต)
  site.py check                 ตรวจข้อมูล: ฟิลด์ที่ต้องมี, ลิงก์ไป paper / หัวข้อ R ที่มีจริง, PDF ที่ระบุมีไฟล์
  site.py new-paper <id>        สร้าง docs_src/papers/<id>.md จากแม่แบบ
  site.py new-pipeline <id>     สร้าง docs_src/pipelines/<id>.md จากแม่แบบ
  site.py missing-pdf           paper ที่ยังไม่มี PDF ในเครื่อง (ไว้ขออนุญาตผู้ใช้ก่อนดาวน์โหลด)

แบบและกติกา: site/DESIGN.md. ตัวเลขในต้นฉบับใช้ {{v}} / {{calc}} / {{table}} ของ docs.py (โค้ดเดียวกัน)
หน้าตา (HTML / CSS / JS) อยู่ที่ site/template.html — ไม่มีข้อมูลในนั้น ข้อมูลทั้งหมดฝังเป็น JSON ตอน build
"""
from __future__ import annotations

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[1]  # std_rag_bench/ (tools/)
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import hashlib  # noqa: E402
import html  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import docs  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[1]
PAPERS, PIPES, NOTES = HERE / "docs_src/papers", HERE / "docs_src/pipelines", HERE / "docs_src/notes"
SITE = HERE / "site"
OUT, TEMPLATE, BUILT = SITE / "index.html", SITE / "template.html", SITE / ".built.json"

PAPER_REQ = ["title", "authors", "year", "role", "status", "reproduced"]
PIPE_REQ = ["name", "stages", "needs", "order"]
ROLES = {"core", "related", "survey", "baseline", "dataset", "technique", "ours"}
LINEAGES = PAPERS / "_lineages.md"
REPRO = {"yes", "partial", "no", "not-attempted"}


# ---------- markdown → HTML (เฉพาะที่ต้นฉบับใช้: หัวข้อ, ตาราง, รายการ, quote, ตัวหนา, code, ลิงก์) ----------
def inline(s):
    s = html.escape(s, quote=False)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<![\w*])\*([^*\s][^*]*?)\*(?![\w*])", r"<em>\1</em>", s)
    s = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+|\.\./[^)\s]+)\)", r'<a href="\2" target="_blank" rel="noopener">\1</a>', s)
    s = re.sub(r"\[(R\d+(?:[–\-,\s]+R?\d+)*)\]", r'<span class="rref">[\1]</span>', s)
    return s.replace("\\|", "|")


def md(text):
    out, para, lst = [], [], None

    def flush():
        nonlocal para, lst
        if para:
            out.append("<p>" + " ".join(inline(x) for x in para) + "</p>")
            para = []
        if lst:
            out.append(f"<{lst[0]}>" + "".join(f"<li>{inline(x)}</li>" for x in lst[1]) + f"</{lst[0]}>")
            lst = None

    lines = text.strip("\n").split("\n")
    i = 0
    while i < len(lines):
        ln = lines[i].rstrip()
        s = ln.strip()
        if not s:
            flush()
        elif s.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in re.split(r"(?<!\\)\|", lines[i].strip().strip("|"))])
                i += 1
            i -= 1
            body = [r for r in rows[1:] if not set("".join(r)) <= set("-: ")]
            out.append('<div class="tw"><table><thead><tr>' + "".join(f"<th>{inline(c)}</th>" for c in rows[0]) + "</tr></thead><tbody>"
                       + "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in body) + "</tbody></table></div>")
        elif re.match(r"#{3,6} ", s):
            flush()
            out.append(f"<h4>{inline(s.lstrip('#').strip())}</h4>")
        elif s.startswith(">"):
            flush()
            out.append(f"<blockquote>{inline(s.lstrip('> '))}</blockquote>")
        elif re.match(r"(- |\d+\. )", s):
            kind = "ol" if s[0].isdigit() else "ul"
            item = re.sub(r"^(- |\d+\. )", "", s)
            if para:
                flush()
            if lst and lst[0] == kind:
                lst[1].append(item)
            else:
                flush()
                lst = (kind, [item])
        elif lst and ln.startswith("  "):
            lst[1][-1] += " " + s  # บรรทัดต่อของรายการ
        else:
            if lst:
                flush()
            para.append(s)
        i += 1
    flush()
    return "\n".join(out)


# ---------- อ่านต้นฉบับ ----------
def split_sections(body):
    """'## หัว' → {หัว: เนื้อ}"""
    out, cur = {}, None
    for ln in body.split("\n"):
        m = re.match(r"## (.+)", ln)
        if m:
            cur = m.group(1).strip()
            out[cur] = []
        elif cur:
            out[cur].append(ln)
    return {k: "\n".join(v).strip() for k, v in out.items()}


def listf(v):
    return [x.strip() for x in (v or "").split(",") if x.strip()]


def parse_links(v):
    """'extends=a,b; compares=c' → [(ชนิด, id)]"""
    out = []
    for part in (v or "").split(";"):
        if "=" in part:
            kind, ids = part.split("=", 1)
            out += [(kind.strip(), x) for x in listf(ids)]
    return out


def load(folder):
    items = []
    for f in sorted(folder.glob("*.md")):
        if f.name.startswith("_"):
            continue
        meta, body = docs.parse_meta(f.read_text(encoding="utf-8"))
        items.append({"id": f.stem, "file": f, "meta": meta, "sec": split_sections(body)})
    return items


def load_lineages():
    """_lineages.md: '## id' แล้ว key: value; from = 'สาย — เหตุผล; สาย — เหตุผล'"""
    out, cur = [], None
    if not LINEAGES.exists():
        return out
    for ln in LINEAGES.read_text(encoding="utf-8").split("\n"):
        m = re.match(r"## (\S+)", ln)
        if m:
            cur = {"id": m.group(1), "name": m.group(1), "order": 99, "tried": "", "from": [], "trend": ""}
            out.append(cur)
        elif cur and ":" in ln and not ln.startswith("#"):
            k, v = (x.strip() for x in ln.split(":", 1))
            if k == "from":
                cur["from"] = [{"lane": p.split("—", 1)[0].strip(), "why": p.split("—", 1)[1].strip() if "—" in p else ""}
                               for p in v.split(";") if p.strip()]
            elif k == "order":
                cur["order"] = float(v)
            else:
                cur[k] = v
    return sorted(out, key=lambda x: x["order"])


TOKEN = re.compile("\x00(\\d+)\x00")
CALC_FILE = re.compile(r"\[([^\[\]:]+?\.json) ::")


def directive_files(kind, arg):
    """ไฟล์ JSON ที่คำสั่ง {{v}} / {{calc}} อ่าน"""
    if kind == "v":
        return [arg.split("::", 1)[0].strip()]
    return sorted(set(m.strip() for m in CALC_FILE.findall(arg)))


def render_md(text, where, errs, files=None):
    """markdown + {{…}} → HTML; ตัวเลขจาก {{v}} / {{calc}} ห่อด้วย <span class="num" title="ที่มา"> (ชี้เมาส์เห็นไฟล์ :: path)"""
    vals = []

    def tok(m):
        kind, arg = m.group(1), m.group(2).strip()
        if kind == "table":
            return m.group(0)  # ตารางให้ docs.expand จัด (คงการย่อหน้า)
        try:
            val = docs.directive(kind, arg, where)
        except ValueError as e:
            errs.append(str(e))
            return m.group(0)
        if files is not None:
            files.update(directive_files(kind, arg))
        vals.append((val, arg.rsplit(" | ", 1)[0] if " | " in arg else arg))
        return f"\x00{len(vals) - 1}\x00"

    text = docs.DIR_RE.sub(tok, text)
    text, e = docs.expand(text, where)
    errs += e
    out = md(text)
    return TOKEN.sub(lambda m: f'<span class="num" title="{html.escape(vals[int(m.group(1))][1])}">{html.escape(vals[int(m.group(1))][0])}</span>', out)


def render_sections(item, errs):
    where = f"{item['file'].parent.name}/{item['file'].name}"
    return {k: render_md(v, where, errs) for k, v in item["sec"].items()}


def claims(errs):
    """ข้อในบทคัดย่อของ REPORT → ข้อความ (ตัวเลขชี้เมาส์ได้) + หลักฐาน: หัวข้อ R ที่อ้าง และหัวข้อ R เจ้าของไฟล์ JSON ที่ตัวเลขดึงมา"""
    text = (HERE / "docs_src" / "REPORT.md").read_text(encoding="utf-8")
    m = re.search(r"^## บทคัดย่อ\n(.*?)^## ", text, re.S | re.M)
    if not m:
        errs.append("REPORT.md: ไม่พบหัวข้อ '## บทคัดย่อ'")
        return {"intro": "", "items": []}
    body = m.group(1).split("\n---")[0]
    owner = {}
    for _, R, _, meta in docs.sections():
        for f in listf(meta.get("results")) if R else []:
            owner.setdefault(f, []).append(R)
    parts = re.split(r"^(?=\d+\. )", body, flags=re.M)
    intro, items = parts[0], []
    for p in parts[1:]:
        files = set()
        num, rest = p.split(". ", 1)
        html_ = render_md(rest, "REPORT.md บทคัดย่อ", errs, files)
        cited = sorted({int(r) for grp in re.findall(r"\[(R[^\]]+)\]", rest) for r in re.findall(r"\d+", grp)})
        via = sorted({R for f in files for R in owner.get(f, [])})
        items.append({"n": int(num), "html": html_, "cited": cited, "via": via, "files": sorted(files)})
    return {"intro": render_md(intro, "REPORT.md บทคัดย่อ", errs), "items": items}


def r_index():
    rs = []
    for fn, R, title, meta in docs.sections():
        if R:
            rs.append({"R": R, "title": title, "status": meta.get("status", ""), "results": listf(meta.get("results")),
                       "scripts": listf(meta.get("scripts")), "file": fn})
    return rs


def links_for(m):
    out = []
    if m.get("arxiv"):
        out.append({"label": f"arXiv:{m['arxiv']}", "href": f"https://arxiv.org/abs/{m['arxiv']}"})
    if m.get("doi"):
        out.append({"label": "DOI", "href": f"https://doi.org/{m['doi']}"})
    if m.get("url"):
        out.append({"label": "เว็บ", "href": m["url"]})
    if m.get("pdf"):
        out.append({"label": "PDF ในเครื่อง", "href": "../" + m["pdf"]})
    return out


def _load_lit_records():
    p = HERE / "litreview" / "records.json"
    if not p.exists():
        return {}
    return {r["rid"]: r for r in json.loads(p.read_text(encoding="utf-8"))}


def _infer_review_flags(item, rec):
    hits = [str(h) for h in (item.get("hits") or (rec or {}).get("hits") or [])]
    title = item.get("title") or ""
    reason = item.get("reason") or ""
    abstract = (rec or {}).get("abstract") or ""
    txt = f"{title} {reason} {abstract}".lower()
    tr = f"{title} {reason}".lower()
    lin = item.get("lineage") or []

    cites_lc = any(h.startswith(("S01/", "Q01/")) for h in hits) or ("late chunk" in txt)
    cites_conteb = any(h.startswith("S02/") for h in hits)
    cites_dapr = any(h.startswith("S03/") for h in hits)
    is_thai = ("thai" in txt) or ("ไทย" in reason)
    has_arxiv = "arxiv.org" in (item.get("url") or "")

    no_train_kw = ("training-free", "without training", "no training", "without additional training",
                   "without fine-tuning", "no fine-tuning", "plug-and-play", "ไม่ train", "ไม่ต้อง train", "ไม่ฝึก")
    train_kw = ("fine-tun", "finetun", "contrastive learning", "contrastive train", "pre-train", "pretrain",
                "post-train", "reinforcement learning", "grpo", "sft", "distill", "bi-encoder", "trained with")
    if any(k in txt for k in no_train_kw):
        train = "no"
    elif "train-context" in lin or "train" in reason.lower() or "rl" in reason.lower() or any(k in txt for k in train_kw):
        train = "yes"
    else:
        train = "unknown"

    llm_kw = ("llm", "gpt-4", "gpt-3", "summary-augmented", "contextual retrieval", "agentic", "proposition", "สรุปด้วย")
    llm = "yes" if any(k in tr for k in llm_kw) else "no"
    return {
        "cites_lc": cites_lc, "cites_conteb": cites_conteb, "cites_dapr": cites_dapr,
        "train": train, "llm": llm, "is_thai": is_thai, "has_arxiv": has_arxiv,
    }


def _classify_paper(p, m, lin, tags, lnks, mx_by_id, lc_arxiv, lc_doi):
    pid = p["id"]
    role = m.get("role", "")
    needs = m.get("needs", "")
    needs_l = needs.lower()
    tags_l = {t.lower() for t in tags}

    # train: no | yes | fit | na
    if role == "dataset":
        train = "na"
    elif pid in mx_by_id:
        mt = mx_by_id[pid].get("training", "none")
        train = {"none": "no", "fit": "fit", "fine-tune": "yes", "pretrain": "yes"}.get(mt, "no")
    elif ("ไม่ train" in needs_l) or ({"ไม่ train", "training-free", "unsupervised"} & tags_l):
        train = "no"
    elif ("train" in needs_l) or ("rl" in needs_l) or ({"train", "rl"} & tags_l) or ("train-context" in lin) or role == "baseline":
        train = "yes"
    elif role in ("core", "related", "technique", "ours"):
        train = "no"
    else:
        train = "na"

    # llm (ตอน indexing / query ไม่นับใช้เฉพาะ eval): yes | no | na
    if role == "dataset":
        llm = "na"
    elif pid in mx_by_id:
        ml = mx_by_id[pid].get("llm") or []
        llm = "yes" if any(x in ("indexing", "query") for x in ml) else "no"
    elif ("llm" in needs_l) or ({"llm", "summary", "enrichment"} & tags_l):
        llm = "yes"
    else:
        llm = "no"

    # ความเกี่ยวข้องกับ Late Chunking
    ax = (m.get("arxiv") or "").strip().lower()
    doi = (m.get("doi") or "").strip().lower()
    if pid == "gunther2024":
        lc_rel = "core"
    elif ("late-chunking" in lin) or ("late-chunking" in tags_l) or any(l["to"] == "gunther2024" for l in lnks):
        lc_rel = "direct"
    elif ("train-context" in lin) or any(l["to"] == "conti2025" for l in lnks):
        lc_rel = "train-ext"
    elif (ax and ax in lc_arxiv) or (doi and doi in lc_doi):
        lc_rel = "cites"
    else:
        lc_rel = "none"

    if m.get("pdf"):
        pdf_dl_url = "../" + m["pdf"]
    elif m.get("arxiv"):
        pdf_dl_url = f"https://arxiv.org/pdf/{m['arxiv'].strip()}.pdf"
    elif m.get("url"):
        pdf_dl_url = m["url"]
    elif m.get("doi"):
        pdf_dl_url = f"https://doi.org/{m['doi'].strip()}"
    else:
        pdf_dl_url = ""

    return {"needs": needs, "train": train, "llm": llm, "lc_rel": lc_rel, "has_pdf": bool(m.get("pdf")),
            "pdf_dl_url": pdf_dl_url, "user_read": m.get("user_read", "no") == "yes"}


DEFAULT_CATALOG = {
    "datasets": [
        {"name": "ConTEB", "url": "https://huggingface.co/illuin-conteb"},
        {"name": "NitiBench-CCL", "url": "https://huggingface.co/datasets/airesearch/WangchanX-Legal-ThaiCCL-RAG"},
        {"name": "WangchanX-Legal-ThaiCCL", "url": "https://huggingface.co/datasets/airesearch/WangchanX-Legal-ThaiCCL-RAG"},
        {"name": "Qasper", "url": "https://arxiv.org/abs/2105.03011"},
        {"name": "BEIR", "url": "https://github.com/beir-cellar/beir"},
        {"name": "NanoBEIR", "url": "https://huggingface.co/collections/zeta-alpha-ai/nanobeir"},
        {"name": "LongEmbed", "url": "https://huggingface.co/datasets/dwzhu/LongEmbed"},
        {"name": "CRAwLeR-DK", "url": "https://huggingface.co/datasets/macja/CRAwLeR-DK"},
        {"name": "CRaQAn", "url": "https://huggingface.co/datasets/Edge-Pyxos/CRaQAn_v1"},
        {"name": "Thai Royal Gazette", "url": "https://huggingface.co/datasets/VISAI-AI/thai-gazette-evidence-retrieval"},
        {"name": "NarrativeQA", "url": "https://huggingface.co/datasets/deepmind/narrativeqa"},
        {"name": "SQuAD", "url": "https://huggingface.co/datasets/rajpurkar/squad"},
        {"name": "COVID-QA", "url": "https://github.com/deepset-ai/COVID-QA"},
        {"name": "Natural Questions (NQ)", "url": "https://ai.google.com/research/NaturalQuestions"},
        {"name": "MS-MARCO", "url": "https://microsoft.github.io/msmarco/"},
        {"name": "TriviaQA", "url": "https://nlp.cs.washington.edu/triviaqa/"},
        {"name": "HotpotQA", "url": "https://hotpotqa.github.io/"},
        {"name": "2WikiMultiHopQA", "url": "https://github.com/Alab-NII/2wikimultihop"},
        {"name": "MuSiQue", "url": "https://github.com/StonyBrookNLP/musique"},
        {"name": "MultiHop-RAG", "url": "https://github.com/yixuantt/MultiHop-RAG"},
        {"name": "GutenQA", "url": "https://huggingface.co/datasets/LumberChunker/GutenQA"},
        {"name": "LegalBench-RAG", "url": "https://github.com/zeroentropy-ai/legalbenchrag"},
        {"name": "CUAD", "url": "https://www.atticusprojectai.org/cuad"},
        {"name": "FinanceBench", "url": "https://huggingface.co/datasets/PatronusAI/financebench"},
        {"name": "RAGBench", "url": "https://huggingface.co/datasets/rungalileo/ragbench"},
        {"name": "LoCoV1", "url": "https://huggingface.co/datasets/hazyresearch/LoCoV1-Documents"},
        {"name": "FreshStack", "url": "https://arxiv.org/abs/2504.13128"},
        {"name": "MTEB", "url": "https://huggingface.co/mteb"},
        {"name": "MLDR", "url": "https://huggingface.co/datasets/Shitao/MLDR"},
    ],
    "models": [
        {"name": "jina-embeddings-v2-small-en", "url": "https://huggingface.co/jinaai/jina-embeddings-v2-small-en"},
        {"name": "jina-embeddings-v2-base-en", "url": "https://huggingface.co/jinaai/jina-embeddings-v2-base-en"},
        {"name": "jina-embeddings-v3", "url": "https://huggingface.co/jinaai/jina-embeddings-v3"},
        {"name": "multilingual-e5-base", "url": "https://huggingface.co/intfloat/multilingual-e5-base"},
        {"name": "multilingual-e5-large", "url": "https://huggingface.co/intfloat/multilingual-e5-large"},
        {"name": "nomic-embed-text-v1", "url": "https://huggingface.co/nomic-ai/nomic-embed-text-v1"},
        {"name": "nomic-embed-text-v1.5", "url": "https://huggingface.co/nomic-ai/nomic-embed-text-v1.5"},
        {"name": "BGE-M3", "url": "https://huggingface.co/BAAI/bge-m3"},
        {"name": "all-MiniLM-L6-v2", "url": "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2"},
        {"name": "Qwen3-Embedding-0.6B", "url": "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B"},
        {"name": "Qwen3-Embedding-4B", "url": "https://huggingface.co/Qwen/Qwen3-Embedding-4B"},
        {"name": "Qwen3-Embedding-8B", "url": "https://huggingface.co/Qwen/Qwen3-Embedding-8B"},
        {"name": "bge-reranker-v2-m3", "url": "https://huggingface.co/BAAI/bge-reranker-v2-m3"},
        {"name": "gte-multilingual-reranker-base", "url": "https://huggingface.co/Alibaba-NLP/gte-multilingual-reranker-base"},
        {"name": "ColBERTv2", "url": "https://huggingface.co/colbert-ir/colbertv2.0"},
        {"name": "BM25", "url": ""},
        {"name": "InSeNT (ModernBERT-large)", "url": "https://huggingface.co/illuin-conteb/modernbert-large-insent"},
        {"name": "SitEmb-v1.5-Qwen3", "url": "https://huggingface.co/SituatedEmbedding/SitEmb-v1.5-Qwen3"},
        {"name": "pplx-embed-context-v1", "url": "https://huggingface.co/collections/perplexity-ai/pplx-embed"},
        {"name": "voyage-context-3", "url": "https://blog.voyageai.com/2025/07/23/voyage-context-3/"},
        {"name": "text-embedding-3-large (OpenAI)", "url": "https://platform.openai.com/docs/guides/embeddings"},
    ],
    "chunking_methods": [
        "Fixed-size / Token-based",
        "Sentence-based",
        "Recursive Character Splitting",
        "Sliding Window (with Overlap)",
        "Late Chunking (Mean Pooling)",
        "Late Chunking (Weighted / Attention / Layer-fusion)",
        "Late Chunking + Boundary / Graph Refinement",
        "Semantic Chunking (Embedding Similarity)",
        "Perplexity / Surprisal-based (Meta-Chunking)",
        "Neural / LLM Boundary Classifier (LumberChunker, Chonky)",
        "Hierarchical / Parent-Child / Multi-Granularity",
        "Contextual Retrieval (LLM Prefix / Enrichment)",
        "Proposition-based (Dense X)",
        "Structure / Section / Markdown-aware",
        "Morphologically / Discourse-aware (เช่น PIC-Thai)",
        "Dynamic / Adaptive Chunking",
        "Token-level / Late Interaction (ColBERT / Multi-Vector)",
        "Document-level / No Chunking (Long-Context)",
    ],
    "retrieval_mechanisms": [
        "Dense Bi-Encoder (Cosine / Dot)",
        "Sparse / Lexical (BM25 / SPLADE)",
        "Hybrid (Dense + BM25 / RRF)",
        "Multi-Vector / Late Interaction (MaxSim)",
        "Cross-Encoder Reranker",
        "Graph-based Embedding Refinement",
        "Full-Doc Contextualized Embedding (Trained)",
        "Prefix / Summary / Metadata Enrichment",
        "Post-hoc Pooling / Weighting / Whitening",
        "Dual-Granularity / Hierarchical Indexing",
        "Query Expansion / Rewriting / HyDE",
    ],
    "baselines": [
        "Naive / Traditional Chunking",
        "Fixed-size + Overlap",
        "Late Chunking (Original / Jina)",
        "Semantic Chunking",
        "BM25",
        "Hybrid (BM25 + Dense)",
        "Contextual Retrieval (Anthropic)",
        "Parent-Child / Small-to-Big",
        "ColBERTv2",
        "BGE-M3",
        "Cross-Encoder Reranker",
        "Long-Context LLM (No RAG)",
        "SitEmb",
        "pplx-embed-context",
        "voyage-context-3",
        "Meta-Chunking",
        "LumberChunker",
        "Dense X (Propositions)",
    ],
    "domains": [
        "English (EN)", "Thai (TH)", "Chinese (ZH)", "Multilingual",
        "Wikipedia / General QA", "Legal / Law / Contracts", "Scientific / Academic Papers",
        "Finance / Reports", "Medical / Clinical", "Code / Repositories",
        "Long Narrative / Books", "News / Web",
    ],
    "metrics": [
        "nDCG@10", "nDCG@5", "nDCG@1", "MRR@10", "MRR", "MAP",
        "Recall@1", "Recall@3", "Recall@5", "Recall@10", "Recall@20", "Recall@50",
        "Hit@1", "Hit@5", "Precision@5", "Complete@10", "EvRecall@B", "SpanRec / SpanPrec",
        "Cosine Similarity", "F1", "Exact Match (EM)", "Accuracy", "ROUGE-L", "BERTScore",
        "LLM-as-a-Judge / Faithfulness", "Context Precision / Recall",
        "Latency (ms)", "Index Size / Storage", "Throughput (docs/s)",
    ],
}


def build_data():
    errs = []
    mx = HERE / "litreview" / "matrix.json"  # evidence matrix จากการอ่านฉบับเต็ม
    matrix = json.loads(mx.read_text(encoding="utf-8")) if mx.exists() else None
    mx_by_id = {r["id"]: r for r in (matrix["rows"] + [matrix["ours"]])} if matrix else {}

    lit_recs = _load_lit_records()
    lc_arxiv, lc_doi = set(), set()
    for r in lit_recs.values():
        hits = [str(h) for h in (r.get("hits") or [])]
        if any(h.startswith(("S01/", "Q01/")) for h in hits):
            if r.get("arxiv"):
                lc_arxiv.add(str(r["arxiv"]).strip().lower())
            if r.get("doi"):
                lc_doi.add(str(r["doi"]).strip().lower())

    papers = []
    for p in load(PAPERS):
        m = p["meta"]
        lin = listf(m.get("lineage"))
        tags = listf(m.get("tags"))
        lnks = [{"kind": k, "to": t} for k, t in parse_links(m.get("links"))]
        extra = _classify_paper(p, m, lin, tags, lnks, mx_by_id, lc_arxiv, lc_doi)
        papers.append({"id": p["id"], "title": m.get("title", p["id"]), "authors": m.get("authors", ""), "year": m.get("year", ""),
                       "venue": m.get("venue", ""), "role": m.get("role", ""), "status": m.get("status", ""),
                       "reproduced": m.get("reproduced", "not-attempted"), "our_R": [int(x) for x in listf(m.get("our_R"))],
                       "tags": tags, "links": lnks,
                       "summary_by": m.get("summary_by", ""), "summary_checked": m.get("summary_checked", "no"),
                       "lineage": lin, "contribution": m.get("contribution", ""),
                       "meta_checked": m.get("meta_checked", "yes"), "short": m.get("short", p["id"]),
                       "urls": links_for(m), "sec": render_sections(p, errs), **extra})
    pipes = []
    for p in load(PIPES):
        m = p["meta"]
        pipes.append({"id": p["id"], "name": m.get("name", p["id"]), "stages": m.get("stages", ""), "needs": listf(m.get("needs")),
                      "our_R": [int(x) for x in listf(m.get("our_R"))], "paper": listf(m.get("paper")),
                      "order": float(m.get("order", 99)), "group": m.get("group", ""), "sec": render_sections(p, errs)})
    pipes.sort(key=lambda x: x["order"])
    rv = HERE / "litreview" / "summary.json"  # ผลการทบทวนวรรณกรรม (tools/litreview.py prisma)
    review = json.loads(rv.read_text(encoding="utf-8")) if rv.exists() else None
    if review:
        # ผูก paper_id กับรายการใน docs_src/papers เพื่อ sync สถานะ "อ่านแล้ว" ข้ามแท็บ Papers ↔ Literature review
        norm_t = lambda s: re.sub(r"[^a-z0-9ก-๙]+", "", (s or "").lower())
        norm_ax = lambda s: re.sub(r"v\d+$", "", (s or "").strip().lower())
        p_by_ax, p_by_doi, p_by_t = {}, {}, {}
        for p in load(PAPERS):
            if p["meta"].get("role") == "ours":
                continue
            m = p["meta"]
            if m.get("arxiv"):
                p_by_ax[norm_ax(m["arxiv"])] = p["id"]
            if m.get("doi"):
                p_by_doi[m["doi"].strip().lower()] = p["id"]
            if m.get("title"):
                p_by_t[norm_t(m["title"])] = p["id"]
        p_map = {p["id"]: p for p in papers}
        for item in review.get("included", []):
            rec = lit_recs.get(item.get("rid")) or {}
            item.update(_infer_review_flags(item, rec))
            rid = str(item.get("rid") or "")
            ax_raw = (rec.get("arxiv") or (rid[3:] if rid.startswith("ax:") else "")).strip()
            ax = norm_ax(ax_raw)
            doi = (rec.get("doi") or (rid[4:] if rid.startswith("doi:") else "")).strip().lower()
            pid = (ax and p_by_ax.get(ax)) or (doi and p_by_doi.get(doi)) or p_by_t.get(norm_t(item.get("title")))
            if pid:
                item["paper_id"] = pid
                item["known"] = True
            pm = p_map.get(pid) if pid else None
            if pm and pm.get("has_pdf"):
                item["has_pdf"] = True
                item["pdf_dl_url"] = pm["pdf_dl_url"]
            elif ax_raw:
                item["has_pdf"] = False
                item["pdf_dl_url"] = f"https://arxiv.org/pdf/{ax_raw}.pdf"
            else:
                item["has_pdf"] = False
                item["pdf_dl_url"] = item.get("url") or ""
    default_notes = {}
    if NOTES.exists():
        known_p = {p["id"] for p in papers}
        for nf in sorted(NOTES.glob("*.json")):
            if nf.stem not in known_p:
                errs.append(f"docs_src/notes/{nf.name}: ไม่มี paper id {nf.stem} ใน docs_src/papers")
                continue
            default_notes[nf.stem] = json.loads(nf.read_text(encoding="utf-8"))
    if matrix:
        known = {p["id"] for p in papers}
        for r in matrix["rows"] + matrix["pending"] + [matrix["ours"]]:
            if r["id"] not in known:
                errs.append(f"matrix.json: ไม่มี paper id {r['id']} ใน docs_src/papers")
    return {"papers": papers, "pipelines": pipes, "results": r_index(), "lineages": load_lineages(), "claims": claims(errs),
            "review": review, "matrix": matrix, "catalog": DEFAULT_CATALOG, "default_notes": default_notes}, errs


def cmd_build():
    data, errs = build_data()
    for e in errs:
        print("  ✗", e)
    if errs:
        sys.exit(1)
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    page = TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", blob)
    built = json.loads(BUILT.read_text(encoding="utf-8")) if BUILT.exists() else {}
    if OUT.exists() and built.get("index.html") and hashlib.sha256(OUT.read_bytes()).hexdigest() != built["index.html"]:
        print("  ✗ site/index.html ถูกแก้ตรงๆ หลัง build ล่าสุด — แก้ที่ docs_src/papers, docs_src/pipelines หรือ site/template.html")
        sys.exit(1)
    changed = not OUT.exists() or OUT.read_text(encoding="utf-8") != page
    OUT.write_text(page, encoding="utf-8")
    BUILT.write_text(json.dumps({"index.html": hashlib.sha256(OUT.read_bytes()).hexdigest()}, indent=1), encoding="utf-8")
    print(f"  {'เขียน' if changed else 'ไม่เปลี่ยน'} site/index.html: paper {len(data['papers'])}, pipeline {len(data['pipelines'])}, หัวข้อ R {len(data['results'])}")


def cmd_check():
    probs = []
    Rs = {r["R"] for r in r_index()}
    papers, pipes = load(PAPERS), load(PIPES)
    ids = {p["id"] for p in papers}
    year = {p["id"]: int(p["meta"].get("year") or 0) for p in papers}
    lanes = {x["id"] for x in load_lineages()}
    for x in load_lineages():
        probs += [f"_lineages.md: {x['id']} from '{f['lane']}' ไม่มีสายนี้" for f in x["from"] if f["lane"] not in lanes]
        if not x["tried"]:
            probs.append(f"_lineages.md: {x['id']} ไม่มี tried")
    for p in papers:
        probs += [f"papers/{p['id']}.md: lineage '{ln}' ไม่มีใน _lineages.md" for ln in listf(p["meta"].get("lineage")) if ln not in lanes]
        probs += [f"papers/{p['id']}.md: extends {t} ({year.get(t)}) ใหม่กว่าตัวเอง ({year[p['id']]})"
                  for k, t in parse_links(p["meta"].get("links")) if k == "extends" and t in year and year[t] > year[p["id"]]]
    for p in papers:
        m, w = p["meta"], f"papers/{p['id']}.md"
        probs += [f"{w}: ไม่มี {k}" for k in PAPER_REQ if not m.get(k)]
        if not (m.get("arxiv") or m.get("doi") or m.get("url") or m.get("pdf")):
            probs.append(f"{w}: ไม่มีลิงก์ (arxiv / doi / url / pdf)")
        if m.get("role") and m["role"] not in ROLES:
            probs.append(f"{w}: role '{m['role']}' ไม่อยู่ใน {sorted(ROLES)}")
        if m.get("reproduced") and m["reproduced"] not in REPRO:
            probs.append(f"{w}: reproduced '{m['reproduced']}' ไม่อยู่ใน {sorted(REPRO)}")
        if m.get("pdf") and not (HERE / m["pdf"]).exists():
            probs.append(f"{w}: ไม่พบไฟล์ pdf {m['pdf']}")
        probs += [f"{w}: links ชี้ '{t}' ที่ไม่มี" for _, t in parse_links(m.get("links")) if t not in ids and t != "ours"]
        probs += [f"{w}: our_R {r} ไม่มีหัวข้อนี้" for r in listf(m.get("our_R")) if int(r) not in Rs]
        if "สรุป abstract" not in p["sec"]:
            probs.append(f"{w}: ไม่มีส่วน '## สรุป abstract'")
        if m.get("reproduced") in ("yes", "partial", "no") and "การทำซ้ำ" not in p["sec"]:
            probs.append(f"{w}: ทำซ้ำแล้วแต่ไม่มีส่วน '## การทำซ้ำ'")
    for p in pipes:
        m, w = p["meta"], f"pipelines/{p['id']}.md"
        probs += [f"{w}: ไม่มี {k}" for k in PIPE_REQ if not m.get(k)]
        probs += [f"{w}: paper '{t}' ไม่มี" for t in listf(m.get("paper")) if t not in ids]
        probs += [f"{w}: our_R {r} ไม่มีหัวข้อนี้" for r in listf(m.get("our_R")) if int(r) not in Rs]
        probs += [f"{w}: ไม่มีส่วน '## {k}'" for k in ("ข้อดี", "ข้อเสีย") if k not in p["sec"]]
    _, errs = build_data()
    probs += errs
    for x in probs:
        print("  ✗", x)
    print(f"  ✓ ข้อมูลเว็บถูกต้อง (paper {len(papers)}, pipeline {len(pipes)})" if not probs else f"  พบ {len(probs)} ปัญหา")
    return not probs


PAPER_TMPL = """<!--meta
short:
title:
authors:
year:
venue:
arxiv:
doi:
url:
pdf:
role: related
status: cited-only
reproduced: not-attempted
our_R:
links:
tags:
lineage:
contribution:
summary_by: claude
summary_checked: no
-->
## สรุป abstract
(สรุปจาก abstract เท่านั้น ภาษาไทยอ่านง่าย 3–5 ประโยค: ปัญหา → วิธี → ผลหลัก; อ่าน abstract จริงก่อน ห้ามสรุปจากความจำ)

## เกี่ยวกับงานเรา
(1–2 ประโยค; ตัวเลขผ่าน {{v ...}})
"""
PIPE_TMPL = """<!--meta
name:
group:
stages: chunk → encode → top-k
needs: ไม่ train, ไม่ใช้ LLM
our_R:
paper:
order: 99
-->
## ทำอะไร

## ข้อดี
-

## ข้อเสีย
-

## ใช้เมื่อ

## ผลของเรา
"""


def cmd_new(kind, pid):
    folder, tmpl = (PAPERS, PAPER_TMPL) if kind == "paper" else (PIPES, PIPE_TMPL)
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / f"{pid}.md"
    if f.exists():
        sys.exit(f"  ✗ มี {f.relative_to(HERE)} แล้ว")
    f.write_text(tmpl, encoding="utf-8")
    print(f"  สร้าง {f.relative_to(HERE)}")


def cmd_missing_pdf():
    for p in load(PAPERS):
        m = p["meta"]
        if not m.get("pdf"):
            src = f"https://arxiv.org/pdf/{m['arxiv']}" if m.get("arxiv") else (m.get("url") or "(ไม่มีแหล่ง)")
            print(f"  {p['id']:22s} {src}")


def main(a):
    cmd = a[0] if a else "build"
    if cmd == "build":
        cmd_build()
    elif cmd == "check":
        sys.exit(0 if cmd_check() else 1)
    elif cmd in ("new-paper", "new-pipeline"):
        cmd_new(cmd.split("-")[1], a[1])
    elif cmd == "missing-pdf":
        cmd_missing_pdf()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
