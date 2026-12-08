"""Real offline demo with cached `jinaai/jina-embeddings-v3` on missing-context & self-contained documents.

Run from the repository root using the `paper_repro` environment (transformers==4.43.4):
    HF_HUB_OFFLINE=1 PYTHONPATH=src ../code/paper_repro/.venv/Scripts/python.exe examples/demo_jina_local.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

from two_view_rag import TwoViewEncoder, autogate_margin, z_normalize, zmax_full


def main() -> None:
    docs = [
        # Doc 0: Entity name appears ONLY at the document head; target chunk uses "She"
        (
            "Marie Curie (1867-1934) was a Polish-born physicist and chemist who conducted pioneering research "
            "on radioactivity. "
            + ("During her early years in Paris she studied physics and mathematics at the Sorbonne under severe hardship. " * 6)
            + "In 1903 she shared the Nobel Prize in Physics, and in 1911 she became the first person to win "
            "a second Nobel Prize, this time in Chemistry, for isolating radium and polonium."
        ),
        # Doc 1: Country name sits in the paragraph right before the table chunk (+-32 window!)
        (
            "Global Auto Insurance Terms 2026.\n"
            "Section 1: General Definitions. Coverage applies to registered private passenger vehicles.\n"
            + ("Standard exclusions apply for racing, commercial delivery, and unlicensed operation. " * 6)
            + "\nNotice for Switzerland: Deductible for windshield replacement is CHF 250 per calendar year."
        ),
        # Doc 2: Self-contained Thai statute
        (
            "พระราชบัญญัติตัวอย่าง พ.ศ. 2569\n"
            "มาตรา 42 ผู้ใดจงใจหรือประมาทเลินเล่อทำต่อบุคคลอื่นโดยผิดกฎหมายให้เขาเสียหายแก่ชีวิต ร่างกาย อนามัย "
            "เสรีภาพ ทรัพย์สินหรือสิทธิอย่างหนึ่งอย่างใด ท่านว่าผู้นั้นทำละเมิดจำต้องใช้ค่าสินไหมทดแทนเพื่อการนั้น"
        ),
    ]

    # Split each doc into 2 chunks: head filler + target chunk
    spans_per_doc = [
        [(0, 120), (docs[0].index("In 1903"), len(docs[0]))],
        [(0, 110), (docs[1].index("Deductible for windshield"), len(docs[1]))],
        [(0, docs[2].index("มาตรา 42")), (docs[2].index("มาตรา 42"), len(docs[2]))],
    ]
    chunk_labels = [
        "Doc0:head", "Doc0:target(no-name 'she')",
        "Doc1:head", "Doc1:target(no-country)",
        "Doc2:title", "Doc2:target(Sec42 Thai)",
    ]

    queries = [
        "Who won a second Nobel Prize in Chemistry in 1911 for isolating radium?",
        "What is the windshield deductible in Switzerland?",
        "มาตราใดกำหนดเรื่องการทำละเมิดและค่าสินไหมทดแทน?",
    ]
    gold_ids = [1, 3, 5]

    enc = TwoViewEncoder(
        model_name="jinaai/jina-embeddings-v3",
        local_files_only=True,
        query_instruction="Represent the query for retrieving evidence documents: ",
        passage_instruction="Represent the document for retrieval: ",
    )
    corpus = enc.encode_corpus_two_views(docs, spans_per_doc, head_tokens=48, margin_tokens=24, batch_size=8)
    q_embs = enc.encode_queries(queries)

    s_naive = q_embs @ corpus["naive_embs"].T
    s_n2 = q_embs @ corpus["n2_embs"].T
    s_zmax = zmax_full(s_naive, s_n2)

    zn = z_normalize(s_naive, axis=1)
    z2 = z_normalize(s_n2, axis=1)
    margins, route_n2 = autogate_margin(zn, z2, top_m=3)

    for qi, q_text in enumerate(queries):
        p_n = int(s_naive[qi].argmax())
        p_2 = int(s_n2[qi].argmax())
        p_z = int(s_zmax[qi].argmax())
        print(f"\nQ{qi+1}: {q_text}")
        print(f"  Gold    : {chunk_labels[gold_ids[qi]]} (id={gold_ids[qi]})")
        print(f"  Naive   : id={p_n} ({chunk_labels[p_n]})")
        print(f"  N2      : id={p_2} ({chunk_labels[p_2]})")
        print(f"  z(n,N2) : id={p_z} ({chunk_labels[p_z]}) | AutoGate margin={margins[qi]:+.3f} -> N2Tok={bool(route_n2[qi])}")


if __name__ == "__main__":
    main()
