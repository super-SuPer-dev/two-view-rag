"""[นอกแผน] O15 ขั้น 1: เตรียมข้อมูลสำหรับ pipeline RAG มาตรฐาน (รันใน venv ของ paper_repro เพราะใช้ embedding cache ของ jina-v3)

ต่อชุด (ทุกชุดที่มี cache ของ J3): ข้อความ chunk, เอกสารของ chunk, หัวเอกสาร (128 token แรกของ J3 tokenizer, ตัดไม่ให้ทับ chunk)
คำถาม (สุ่ม ≤ 500 ข้อ seed 0; ชุดครบวงจร football / covid-qa / NitiBench รวม 120 ข้อของ [R37] ด้วย), เฉลย,
dense top-100 ของ naive และ z(naive, N2) (สุ่ม 1,000 + union top-100 แบบเดิม) → results/emb_cache/stdpipe_<tag>.pkl

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/07_std_pipeline/std_pipeline_prep.py
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/07_std_pipeline/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import bisect
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "paper_repro"))
import diag_late_qasper as dq  # noqa: E402
import e2e_rag as er  # noqa: E402
import fusion_route as fr  # noqa: E402
import local_ctx as lx  # noqa: E402
import threeway as tw  # noqa: E402

ce = fr.ce
CACHE = dq.RES / "emb_cache"
MAXQ, TOPN, HEAD, MARGIN = 500, 100, 128, 32
TOK = AutoTokenizer.from_pretrained("jinaai/jina-embeddings-v3", trust_remote_code=True)
E2E = {"football": "football", "covid-qa": "covid-qa", "NitiBench": "niti"}


def conteb_like(data, name):
    ce.DATA = data
    docs, qs = ce.build(name)
    return ([d["text"] for d in docs], [d["spans"] for d in docs], [c for d in docs for c in d["cids"]],
            [q.get("gold", [q["chunk_id"]]) for q in qs], [q["query"] for q in qs])


def tasks():
    conteb = json.loads((dq.DATA / "conteb.json").read_text(encoding="utf-8"))
    groupD = json.loads((dq.DATA / "conteb_groupD.json").read_text(encoding="utf-8"))
    wq = json.loads((dq.DATA / "wangchanx_heldout.json").read_text(encoding="utf-8"))
    nt_, ncsp = lx.niti_docs()
    gids = [s["idx"] for law in lx.NITI["laws"] for s in law["sections"]]
    for n in ["football", "insurance", "covid-qa"]:
        yield ("A", n, f"{n}_J3", "en", *conteb_like(conteb, n))
    yield ("A", "NitiBench", "niti_J3", "th", nt_, ncsp, gids, [q["gold"] for q in lx.NITI["questions"]], [q["q"] for q in lx.NITI["questions"]])
    for n in fr.nt.SETS:
        yield ("B", n, f"heldoutB_{n}_J3", "en", *conteb_like(fr.nt.DATA, n))
    yield ("C", "WangchanX", "heldoutC_wangchanx_J3", "th", nt_, ncsp, gids, [q["gold"] for q in wq], [q["q"] for q in wq])
    yield ("C", "mldr", "heldoutC_mldr_J3", "en", *conteb_like(conteb, "mldr-conteb-eval"))
    for n in ["us_constitution:test_8k", "us_constitution:hard_test_8k", "narrative_qa_non_0:train", "football-max:train"]:
        yield ("D", n, f"groupD_{n.replace(':', '_')}_J3", "en", *conteb_like(groupD, n))
    yield ("D", "squad", "groupD_squad-conteb-eval_J3_n2only", "en", *conteb_like(conteb, "squad-conteb-eval"))
    import crawler_eval as cw
    t, c, l = cw.build()
    yield ("X", "CRAwLeR-DK", "crawler_DK_J3", "da", t, c, l, [[q["chunk_id"]] for q in cw.C["queries"]], [q["query"] for q in cw.C["queries"]])
    ce.DATA = fr.nt.DATA


def e2e_ids(name, qtexts):
    """คำถาม 120 ข้อของ [R37] (เลือกแบบเดียวกับ e2e_big.py)"""
    old = json.loads((dq.RES / "e2e_answers.json").read_text(encoding="utf-8"))
    used = {r["q"] for r in old[name]}
    pool = [i for i in range(len(qtexts)) if qtexts[i] not in used]
    return sorted(np.random.default_rng(1).choice(pool, min(120, len(pool)), replace=False).tolist())


def nb_texts(texts, csp):
    """ข้อความสำหรับ reranker แบบมีช่วงรอบตัว (เพิ่มภายหลัง [R49]): ต่อ chunk ตามลำดับเดียวกับ chunks
    nb = 32 token (J3 tokenizer) ก่อน chunk + chunk + 32 token หลัง (ข้อความต่อเนื่องจากเอกสาร ไม่ข้ามเอกสาร)
    n2 = หัวเอกสาร 128 token + nb (คู่ข้อความของ N2); ถ้าหัวเอกสารชน / ทับช่วงซ้ายให้เป็นข้อความต่อเนื่องจากต้นเอกสาร"""
    nb, n2 = [], []
    for t, sp in zip(texts, csp):
        off = TOK(t, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        st = [o[0] for o in off]; en = [o[1] for o in off]
        hend = en[min(HEAD, len(off)) - 1] if off else 0
        for a, b in sp:
            if not off:
                nb.append(t[a:b]); n2.append(t[a:b]); continue
            i0 = bisect.bisect_left(st, a)        # token แรกของ chunk
            i1 = bisect.bisect_right(en, b) - 1   # token สุดท้ายที่จบภายใน chunk
            ls = min(st[max(0, min(i0, len(off)) - MARGIN)], a)
            re_ = max(en[min(len(off) - 1, max(i1, i0 - 1) + MARGIN)], b)
            nb.append(t[ls:re_])
            n2.append(t[:re_] if hend >= ls else (t[:hend].strip() + "\n…\n" + t[ls:re_]))
    return nb, n2


def main():
    T0 = time.time()
    for grp, name, tag, lang, texts, csp, labels, gold, qtexts in tasks():
        out_f = CACHE / f"stdpipe_{tag}.pkl"
        if out_f.exists():
            obj = pickle.loads(out_f.read_bytes())
            if "nb" not in obj:
                t0 = time.time()
                obj["nb"], obj["n2"] = nb_texts(texts, csp)
                assert len(obj["nb"]) == len(obj["chunks"]), tag
                out_f.write_bytes(pickle.dumps(obj))
                print(f"  [{grp}] {name:28s} เพิ่มข้อความ ±{MARGIN} [{time.time() - t0:.0f}s]", flush=True)
            continue
        t0 = time.time()
        d = torch.load(CACHE / f"{tag}.pt")
        nq = d["Q"].shape[0]
        assert nq == len(qtexts) == len(gold) and d["En"].shape[0] == len(labels), (tag, nq, len(qtexts), d["En"].shape, len(labels))
        sel = set(np.random.default_rng(0).choice(nq, min(MAXQ, nq), replace=False).tolist())
        e2e = []
        if name in E2E:
            if E2E[name] != "niti":
                _, qt2 = er.chunk_texts(E2E[name]); assert qt2 == qtexts, name
            e2e = e2e_ids(E2E[name], qtexts); sel |= set(e2e)
        sel = sorted(sel)
        chunks, prefix, doc_of = [], [], []
        for di, (t, sp) in enumerate(zip(texts, csp)):
            off = TOK(t, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
            hend = off[min(HEAD, len(off)) - 1][1] if off else 0
            for a, b in sp:
                chunks.append(t[a:b]); prefix.append(t[:min(hend, a)].strip()); doc_of.append(di)
        Q = d["Q"][sel].to(dq.DEVICE)
        En, E2 = d["En"].to(dq.DEVICE), d["E2"].to(dq.DEVICE)
        dense = {}
        for b in range(0, len(sel), 250):
            Sn, S2 = Q[b:b + 250] @ En.T, Q[b:b + 250] @ E2.T
            Sz = tw.zmax_k([Sn, S2])
            for k, S in (("naive", Sn), ("z", Sz)):
                v, i = S.topk(min(TOPN, S.shape[1]), dim=1)
                dense.setdefault(k, [[], []]); dense[k][0].append(i.cpu().numpy()); dense[k][1].append(v.float().cpu().numpy())
            del Sn, S2, Sz; torch.cuda.empty_cache()
        dense = {k: (np.concatenate(i), np.concatenate(v)) for k, (i, v) in dense.items()}
        obj = {"grp": grp, "name": name, "lang": lang, "chunks": chunks, "prefix": prefix, "doc_of": np.array(doc_of),
               "labels": list(labels), "qids": sel, "qtexts": [qtexts[i] for i in sel], "gold": [list(gold[i]) for i in sel],
               "e2e_qids": e2e, "dense": dense}
        out_f.write_bytes(pickle.dumps(obj))
        del En, E2, Q; torch.cuda.empty_cache()
        print(f"  [{grp}] {name:28s} {len(chunks):7d} chunk, {len(sel):4d} คำถาม (e2e {len(e2e)})  [{time.time() - t0:.0f}s]", flush=True)
    print(f"รวม {time.time() - T0:.0f}s")


if __name__ == "__main__":
    main()
