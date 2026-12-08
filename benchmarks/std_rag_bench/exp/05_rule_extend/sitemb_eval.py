"""เทียบกับโมเดลที่ train ให้ใช้บริบท: SitEmb-v1.5-Qwen3 (Wu et al., arXiv:2508.01959)
ฐาน Qwen/Qwen3-Embedding-8B + LoRA adapter SituatedEmbedding/SitEmb-v1.5-Qwen3 (4-bit NF4)
บนชุดข้อมูลเดียวกับ R28 (ConTEB 5 ชุด: insurance, geography, narrative-qa, covid-qa, football + NitiBench)

จุดประสงค์และคำคาดการณ์ที่ล็อกก่อนรัน (การทดลองเปรียบเทียบเชิงสำรวจแบบ R28):
  - ตรวจว่าโมเดล contextual แบบ train ที่ปล่อยมาใช้งานได้จริงต่างจาก InSeNT (R28) หรือไม่
  - คาดว่าบนชุดที่ chunk ขาดบริบทข้างๆ/ต้นเอกสาร (insurance, geography, football) SitEmb-ctx / SitEmb-res0.5
    จะดีกว่า SitEmb-chunk อย่างมีนัยสำคัญ (CI95 ไม่คร่อม 0) และอาจชนะวิธีไม่ train (jina-v3 / mE5) เพราะเป็น 8B ที่ train มาเฉพาะ
  - บนชุดที่ chunk ครบในตัว (covid-qa, narrative-qa, niti) ตรวจว่า situated context ทำร้ายเหมือน late chunking หรือไม่
    และ residual 0.5 หรือ z-max ปกป้องได้ดีกว่ากัน
  - บันทึกเวลาจริง (sec/chunk) และ peak VRAM เพื่อเทียบต้นทุนกับวิธีไม่ train ของเรา (REPORT 4.3)

วิธีใช้โมเดลตาม README ของผู้เขียน (SituatedEmbedding/SitEmb-v1.5-Qwen3):
  - Query: "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:{q}"
    → last-token pooling (padding_side='left'), L2 normalize
  - Passage: "{chunk}<|endoftext|>The context in which the chunk is situated is given below. Please encode the chunk by being aware of the context. Context:\n{context}"
    → ได้ 2 เวกเตอร์ใน forward เดียว:
      (1) SitEmb-chunk (first_eos_position = ตำแหน่ง <|endoftext|> หลัง chunk, ยังไม่เห็น context)
      (2) SitEmb-ctx   (last token = เห็นทั้ง chunk และ context)
  - คะแนนมาตรฐานของ SitEmb: SitEmb-res0.5 = 0.5 * (q @ ctx) + 0.5 * (q @ chunk)
  - วัดเพิ่ม: SitEmb-zmax = z-max แบบสุ่ม 1,000 ของ (SitEmb-chunk, SitEmb-ctx) เหมือน REPORT 4.3
  - บริบท (context): หน้าต่างสมมาตรรอบ chunk ภายในเอกสารเดียวกัน สูงสุด ctx_budget token (ค่าเริ่มต้น 1536;
    เอกสารที่สั้นกว่างบได้ทั้งฉบับ; อยู่ในช่วงที่ paper Table 3 แสดงว่าให้ผลนิ่ง)

หมายเหตุข้อจำกัด:
  - รุ่น SitEmb-v1 (BGE-M3, 1B) ไม่ได้ปล่อย weights บน HuggingFace จึงใช้ SitEmb-v1.5-Qwen3 (8B)
  - โหลดแบบ 4-bit NF4 (bnb_4bit_compute_dtype=bfloat16) เพื่อให้รันได้ใน RTX 5070 Ti 16 GB (VRAM ~7–8 GB)
  - paper ไม่ได้ประเมินบน ConTEB / NitiBench และไม่ได้ปล่อยชุด NDP-v1 จึงเทียบตัวเลขตารางใน paper ตรงๆ ไม่ได้
  - ไม่ใช่การ train ของเรา: ใช้โมเดลที่ผู้เขียนปล่อยมาเป็นตัวเทียบเท่านั้น

ใช้ (จาก std_rag_bench/):
  .venv/Scripts/python.exe -u exp/05_rule_extend/sitemb_eval.py [sets=insurance,geography,...] [ctx=1536] [resume=1]
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/05_rule_extend/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

HERE = Path(__file__).resolve().parents[2]
DATA, RES = HERE / "data", HERE / "results"
DEV = "cuda"

BASE_ID = "Qwen/Qwen3-Embedding-8B"
ADAPTER_ID = "SituatedEmbedding/SitEmb-v1.5-Qwen3"
TASK_DESC = "Given a web search query, retrieve relevant passages that answer the query"
PASSAGE_AFFIX = (
    "The context in which the chunk is situated is given below. "
    "Please encode the chunk by being aware of the context. Context:\n"
)

MAXQ = 3000
ARGS = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
SETS = ARGS.get("sets", "insurance,geography,narrative-qa,covid-qa,football,niti").split(",")
CTX_BUDGET = int(ARGS.get("ctx", "1536"))
MAX_CHUNK_TOK = 1024
MAX_BATCH_TOKENS = int(ARGS.get("max_btok", "6500"))
MAX_BS = int(ARGS.get("max_bs", "16"))
RESUME = ARGS.get("resume", "1") == "1"
OUT_FILE = RES / f"sitemb_eval_c{CTX_BUDGET}.json"
CONTEB5 = ["football", "geography", "insurance", "covid-qa", "narrative-qa"]
ALL6 = CONTEB5 + ["niti"]


def load_dataset(name: str):
    """คืน docs (list ของ list chunk), labels (ต่อ chunk), queries, gold (list ของ set ต่อ query)"""
    if name == "niti":
        N = json.loads((DATA / "niti_chunk.json").read_text(encoding="utf-8"))
        docs = [[s["text"] for s in law["sections"]] for law in N["laws"]]
        labels = [s["idx"] for law in N["laws"] for s in law["sections"]]
        return docs, labels, [q["q"] for q in N["questions"]], [set(q["gold"]) for q in N["questions"]]
    D = json.loads((DATA / "conteb.json").read_text(encoding="utf-8"))[name]
    by: dict[str, list] = {}
    for r in D["docs"]:
        d, c = r["chunk_id"].rsplit("_", 1)
        by.setdefault(d, []).append((int(c), r["chunk_id"], r["chunk"]))
    docs, labels = [], []
    for items in by.values():
        items.sort()
        docs.append([ch for _, _, ch in items])
        labels += [cid for _, cid, _ in items]
    qs = D["queries"]
    if len(qs) > MAXQ:  # เหมือน conteb_eval.py และ insent_eval.py
        idx = np.random.default_rng(0).choice(len(qs), MAXQ, replace=False)
        qs = [qs[i] for i in sorted(idx)]
    return docs, labels, [q["query"] for q in qs], [{q["chunk_id"]} for q in qs]


def make_ctx_window(doc_chunks: list[str], idx: int, tok_lens: list[int], budget: int) -> str:
    """หน้าต่างสมมาตรรอบ chunk idx ภายในเอกสารเดียวกัน ไม่เกิน budget token"""
    lo = hi = idx
    tot = tok_lens[idx]
    while True:
        added = False
        if lo > 0 and tot + tok_lens[lo - 1] <= budget:
            lo -= 1
            tot += tok_lens[lo]
            added = True
        if hi + 1 < len(doc_chunks) and tot + tok_lens[hi + 1] <= budget:
            hi += 1
            tot += tok_lens[hi]
            added = True
        if not added:
            break
    return "\n".join(doc_chunks[lo : hi + 1])


def zmax_sampled(Sn: torch.Tensor, S2: torch.Tensor, K: int = 1000, pool_n: int = 100, seed: int = 0) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randperm(Sn.shape[1], generator=g)[: min(K, Sn.shape[1])].to(Sn.device)
    norm = lambda S: (S - S[:, idx].mean(1, keepdim=True)) / (S[:, idx].std(1, keepdim=True) + 1e-9)
    n = min(pool_n, Sn.shape[1])
    pool = torch.zeros_like(Sn, dtype=torch.bool)
    pool.scatter_(1, Sn.topk(n, dim=1).indices, True)
    pool.scatter_(1, S2.topk(n, dim=1).indices, True)
    return torch.where(pool, torch.maximum(norm(Sn), norm(S2)), torch.full_like(Sn, -1e9))


def per_query_scores(S: torch.Tensor, labels: np.ndarray, gold: list[set], is_mrr: bool) -> np.ndarray:
    top = S.topk(10, dim=1).indices.cpu().numpy()
    vals = [
        next(
            (((1.0 / (i + 1)) if is_mrr else (1.0 / math.log2(i + 2))) for i, x in enumerate(labels[r]) if x in g),
            0.0,
        )
        for r, g in zip(top, gold)
    ]
    return 100.0 * np.array(vals, dtype=np.float64)


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    """95% paired bootstrap CI ของ (a - b)"""
    diff = a - b
    mean_d = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boots = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"diff": round(mean_d, 2), "lo": round(float(lo), 2), "hi": round(float(hi), 2)}


@torch.inference_mode()
def encode_queries(tok, model, queries: list[str], bs: int = 32) -> torch.Tensor:
    texts = [f"Instruct: {TASK_DESC}\nQuery:{q.replace('<|endoftext|>', '')}" for q in queries]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out_embs = [None] * len(texts)
    for pos in range(0, len(order), bs):
        idxs = order[pos : pos + bs]
        b = tok([texts[i] for i in idxs], padding=True, truncation=True, max_length=512, return_tensors="pt").to(DEV)
        h = F.normalize(model(**b).last_hidden_state[:, -1].float(), dim=-1).cpu()
        for k, idx in enumerate(idxs):
            out_embs[idx] = h[k]
    return torch.stack(out_embs)


@torch.inference_mode()
def encode_passages_situated(tok, model, docs: list[list[str]], ctx_budget: int, name: str):
    """สร้างข้อความ situated สำหรับทุก chunk แล้ว encode ด้วย dynamic length-sorted batching"""
    max_len = ctx_budget + MAX_CHUNK_TOK + 64
    items: list[str] = []
    est_lens: list[int] = []
    for d in docs:
        tl = [len(tok.encode(c, add_special_tokens=False)) + 1 for c in d]
        for i, c in enumerate(d):
            c_clean = c.replace("<|endoftext|>", "")
            if tl[i] > MAX_CHUNK_TOK:
                c_ids = tok.encode(c_clean, add_special_tokens=False)[:MAX_CHUNK_TOK]
                c_clean = tok.decode(c_ids, skip_special_tokens=True)
            ctx = make_ctx_window(d, i, tl, ctx_budget).replace("<|endoftext|>", "")
            s = f"{c_clean}<|endoftext|>{PASSAGE_AFFIX}{ctx}"
            items.append(s)
            est_lens.append(min(max_len, min(tl[i], MAX_CHUNK_TOK) + min(sum(tl), ctx_budget) + 40))

    order = sorted(range(len(items)), key=lambda i: est_lens[i])
    batches: list[list[int]] = []
    cur: list[int] = []
    for idx in order:
        nxt_max = est_lens[idx]
        if cur and (len(cur) >= MAX_BS or (len(cur) + 1) * nxt_max > MAX_BATCH_TOKENS):
            batches.append(cur)
            cur = [idx]
        else:
            cur.append(idx)
    if cur:
        batches.append(cur)

    n_total = len(items)
    e_ctx = [None] * n_total
    e_res = [None] * n_total
    pad_id = tok.pad_token_id
    t0 = time.time()
    done = 0
    next_log = max(1, len(batches) // 10)
    for bi, idxs in enumerate(batches, 1):
        b = tok([items[i] for i in idxs], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(DEV)
        ids_cpu = b["input_ids"].cpu().tolist()
        att_cpu = b["attention_mask"].cpu().tolist()
        eos_pos = []
        for ii, am in zip(ids_cpu, att_cpu):
            st = len(ii) - sum(am)
            eos_pos.append(ii.index(pad_id, st))
        eos_pos_t = torch.tensor(eos_pos, device=DEV)
        out = model(**b).last_hidden_state
        hc = F.normalize(out[:, -1].float(), dim=-1).cpu()
        hr = F.normalize(out[torch.arange(out.shape[0], device=DEV), eos_pos_t].float(), dim=-1).cpu()
        for k, idx in enumerate(idxs):
            e_ctx[idx] = hc[k]
            e_res[idx] = hr[k]
        done += len(idxs)
        if bi % next_log == 0 or bi == len(batches):
            dt = time.time() - t0
            eta = dt / done * (n_total - done)
            print(f"    [{name}] {done}/{n_total} chunks ({100*done/n_total:4.1f}%) | {dt:.0f}s elapsed | ETA {eta:.0f}s", flush=True)
    return torch.stack(e_ctx), torch.stack(e_res)


def update_summary(data_out: dict):
    keys = ["SitEmb-chunk", "SitEmb-ctx", "SitEmb-res0.5", "SitEmb-zmax"]
    summary = {}
    if all(s in data_out for s in CONTEB5):
        summary["conteb5_mean"] = {k: round(float(np.mean([data_out[s][k] for s in CONTEB5])), 2) for k in keys}
        summary["conteb5_res05_minus_chunk"] = round(summary["conteb5_mean"]["SitEmb-res0.5"] - summary["conteb5_mean"]["SitEmb-chunk"], 2)
        summary["conteb5_zmax_minus_res05"] = round(summary["conteb5_mean"]["SitEmb-zmax"] - summary["conteb5_mean"]["SitEmb-res0.5"], 2)
    if all(s in data_out for s in ALL6):
        summary["all6_mean"] = {k: round(float(np.mean([data_out[s][k] for s in ALL6])), 2) for k in keys}
        summary["all6_res05_minus_chunk"] = round(summary["all6_mean"]["SitEmb-res0.5"] - summary["all6_mean"]["SitEmb-chunk"], 2)
        summary["all6_zmax_minus_res05"] = round(summary["all6_mean"]["SitEmb-zmax"] - summary["all6_mean"]["SitEmb-res0.5"], 2)
        summary["total_chunks"] = int(sum(data_out[s]["n_chunks"] for s in ALL6))
        summary["total_seconds"] = round(float(sum(data_out[s]["seconds"] for s in ALL6)), 1)
    if summary:
        data_out["summary"] = summary


def main():
    t_all = time.time()
    torch.cuda.set_per_process_memory_fraction(0.88)
    print(f"SitEmb-v1.5-Qwen3 (4-bit NF4) | ctx_budget={CTX_BUDGET} | max_btok={MAX_BATCH_TOKENS} | sets={SETS}", flush=True)
    print("(×100: ConTEB nDCG@10, NitiBench MRR@10)", flush=True)

    data_out = {}
    if RESUME and OUT_FILE.exists():
        data_out = json.loads(OUT_FILE.read_text(encoding="utf-8"))
        print(f"Resuming from {OUT_FILE.name}: already have {[k for k in data_out if k not in ('_meta', 'summary')]}", flush=True)

    data_out["_meta"] = {
        "base_model": BASE_ID,
        "adapter": ADAPTER_ID,
        "quantization": "4bit-nf4-bf16",
        "ctx_budget": CTX_BUDGET,
        "max_batch_tokens": MAX_BATCH_TOKENS,
        "task_desc": TASK_DESC,
    }

    tok = AutoTokenizer.from_pretrained(BASE_ID, use_fast=True, padding_side="left", local_files_only=True)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    base = AutoModel.from_pretrained(
        BASE_ID, quantization_config=bnb, device_map={"": 0}, attn_implementation="sdpa", local_files_only=True
    ).eval()
    model = PeftModel.from_pretrained(base, ADAPTER_ID, local_files_only=True).eval()
    print(f"Model ready in {time.time() - t_all:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    for name in SETS:
        if RESUME and name in data_out:
            print(f"  {name:13s} [skip: already done] {data_out[name]}", flush=True)
            continue
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        docs, labels_list, qtext, gold = load_dataset(name)
        labels = np.array(labels_list)
        Q = encode_queries(tok, model, qtext).to(DEV)
        Ec, Er = encode_passages_situated(tok, model, docs, CTX_BUDGET, name)
        Ec_d, Er_d = Ec.to(DEV), Er.to(DEV)
        Sc, Sr = Q @ Ec_d.T, Q @ Er_d.T
        S05 = 0.5 * Sc + 0.5 * Sr
        Sz = zmax_sampled(Sr, Sc)
        is_mrr = name == "niti"
        v_chunk = per_query_scores(Sr, labels, gold, is_mrr)
        v_ctx = per_query_scores(Sc, labels, gold, is_mrr)
        v_res05 = per_query_scores(S05, labels, gold, is_mrr)
        v_zmax = per_query_scores(Sz, labels, gold, is_mrr)
        dt = time.time() - t0
        row = {
            "SitEmb-chunk": round(float(v_chunk.mean()), 2),
            "SitEmb-ctx": round(float(v_ctx.mean()), 2),
            "SitEmb-res0.5": round(float(v_res05.mean()), 2),
            "SitEmb-zmax": round(float(v_zmax.mean()), 2),
            "ctx_minus_chunk": paired_bootstrap_ci(v_ctx, v_chunk),
            "res05_minus_chunk": paired_bootstrap_ci(v_res05, v_chunk),
            "zmax_minus_res05": paired_bootstrap_ci(v_zmax, v_res05),
            "n_chunks": int(len(labels)),
            "n_queries": int(len(qtext)),
            "seconds": round(dt, 1),
            "sec_per_chunk": round(dt / len(labels), 3),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        }
        data_out[name] = row
        update_summary(data_out)
        OUT_FILE.write_text(json.dumps(data_out, indent=1, ensure_ascii=False), encoding="utf-8")
        print(
            f"  {name:13s} chunk={row['SitEmb-chunk']:5.1f} | ctx={row['SitEmb-ctx']:5.1f} | "
            f"res0.5={row['SitEmb-res0.5']:5.1f} | zmax={row['SitEmb-zmax']:5.1f} "
            f"| res05-chunk={row['res05_minus_chunk']['diff']:+.1f} [{row['res05_minus_chunk']['lo']:+.1f},{row['res05_minus_chunk']['hi']:+.1f}] "
            f"[{row['seconds']:.0f}s, {row['peak_vram_gb']:.1f}GB]",
            flush=True,
        )
        del Q, Ec, Er, Ec_d, Er_d, Sc, Sr, S05, Sz
        torch.cuda.empty_cache()

    update_summary(data_out)
    OUT_FILE.write_text(json.dumps(data_out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Done all in {time.time() - t_all:.0f}s | saved {OUT_FILE}", flush=True)


if __name__ == "__main__":
    main()
