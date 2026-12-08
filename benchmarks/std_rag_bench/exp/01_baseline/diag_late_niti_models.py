"""late chunking บน NitiBench กับหลายโมเดล (เวอร์ชันเร็ว ใช้ late_pool จาก diag_late_qasper.py)

โมเดลภาษาไทยที่ทำ late chunking ได้ต้อง pool ด้วย mean (BGE-M3 / gte-multilingual ใช้ [CLS], Qwen3-Embedding ใช้ token สุดท้าย)
  J3  : jina-embeddings-v3       context 8,192  -> window 8,192 / overlap 256
  ME5 : multilingual-e5-base     context 512    -> window 512 / overlap 64 (late-law ต้องใช้ long late chunking ทุกฉบับ)
แบบที่เทียบ: naive / late-neighbors (มาตราก่อน+ตัวเอง+ถัดไป) / late-law (ทั้งฉบับ)
กลุ่ม: กฎหมายสั้น/ยาว แบ่งด้วยจำนวน token ของ jina-v3 (<= 8,192) เพื่อให้ทุกโมเดลใช้กลุ่มเดียวกัน ค้นเฉพาะภายในกลุ่ม

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/01_baseline/diag_late_niti_models.py [J3 ME5]
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/01_baseline/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import diag_late_qasper as dq  # noqa: E402  (ตั้งเพดาน VRAM ให้แล้วตอน import)
import latechunk  # noqa: E402

latechunk.MODELS["ME5"] = dict(name="intfloat/multilingual-e5-base", q_instr="query: ", d_instr="passage: ")
latechunk.TOKEN_BUDGET["ME5"] = 65536
WINDOW = {"J3": (8192, 256), "ME5": (512, 64)}

J = json.loads((dq.DATA / "niti_chunk.json").read_text(encoding="utf-8"))
qs = J["questions"]
laws = []
for law in J["laws"]:
    text, ranges, gids = "", [], []
    for i, s in enumerate(law["sections"]):
        if i:
            text += "\n\n"
        ranges.append((len(text), len(text) + len(s["text"]))); gids.append(s["idx"])
        text += s["text"]
    laws.append({"text": text, "pr": ranges, "gid": gids, "secs": [s["text"] for s in law["sections"]]})
from transformers import AutoTokenizer  # noqa: E402

_t3 = AutoTokenizer.from_pretrained("jinaai/jina-embeddings-v3")
for d in laws:
    d["short"] = len(_t3(d["text"])["input_ids"]) <= 8192 - 12


def evaluate(E, gids, Q):
    M = torch.from_numpy(E).to(dq.DEVICE)
    top = (torch.from_numpy(Q).to(dq.DEVICE) @ M.T).topk(10, dim=1).indices.cpu().numpy()
    return top


def main(models):
    out = json.loads((dq.RES / "diag_late_niti_models.json").read_text(encoding="utf-8")) \
        if (dq.RES / "diag_late_niti_models.json").exists() else {}
    for key in models:
        t_model = time.time()
        emb = latechunk.Embedder(key)
        win, ov = WINDOW[key]
        print(f"\n== {key} ({emb.name}) window {win}", flush=True)
        Qall = emb.encode([q["q"] for q in qs], task="query", max_length=win).numpy()
        res = {}
        for grp in ("short", "long"):
            G = [d for d in laws if d["short"] == (grp == "short")]
            gids = np.array([g for d in G for g in d["gid"]])
            gset = set(gids.tolist())
            qidx = [i for i, q in enumerate(qs) if all(g in gset for g in q["gold"])]
            E = {"naive": emb.encode([s for d in G for s in d["secs"]], task="passage", max_length=win).numpy()}
            torch.cuda.empty_cache()
            nb_t, nb_s = [], []
            for d in G:
                S = d["secs"]
                for i in range(len(S)):
                    pre = S[i - 1] + "\n\n" if i > 0 else ""
                    post = "\n\n" + S[i + 1] if i + 1 < len(S) else ""
                    nb_t.append(pre + S[i] + post); nb_s.append([(len(pre), len(pre) + len(S[i]))])
            E["late-neighbors"] = np.concatenate(dq.late_pool(emb, nb_t, nb_s, win, ov))
            torch.cuda.empty_cache()
            E["late-law"] = np.concatenate(dq.late_pool(emb, [d["text"] for d in G], [d["pr"] for d in G], win, ov))
            torch.cuda.empty_cache()
            res[grp] = {"n_laws": len(G), "n_sections": int(len(gids)), "n_q": len(qidx)}
            for name, X in E.items():
                top = evaluate(X, gids, Qall[qidx])
                h1, mrr = [], []
                for row, qi in zip(top, qidx):
                    ranked = gids[row].tolist(); gold = set(qs[qi]["gold"])
                    h1.append(ranked[0] in gold)
                    mrr.append(next((1 / (i + 1) for i, s in enumerate(ranked) if s in gold), 0.0))
                sims, k = [], 0
                for d in G:
                    n = len(d["gid"]); Y = X[k:k + n]; k += n
                    if n > 1:
                        sims.append(float((Y[:-1] * Y[1:]).sum(1).mean()))
                res[grp][name] = {"HR@1": round(float(np.mean(h1)), 4), "MRR@10": round(float(np.mean(mrr)), 4),
                                  "adj_cos": round(float(np.mean(sims)), 4)}
                r = res[grp][name]
                print(f"  {grp:5s} {name:15s} HR@1={r['HR@1']:.3f} MRR@10={r['MRR@10']:.3f} cos={r['adj_cos']:.3f}",
                      flush=True)
        out[key] = {"model": emb.name, "window": win, **res, "seconds": round(time.time() - t_model)}
        (dq.RES / "diag_late_niti_models.json").write_text(json.dumps(out, indent=1, ensure_ascii=False),
                                                         encoding="utf-8")
        print(f"  รวม {time.time() - t_model:.0f}s, VRAM peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB",
              flush=True)
        del emb; gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1:] or ["J3", "ME5"])
