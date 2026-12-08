"""Fast CPU/zero-download demo of Two-View RAG (`N2`, `z-max`, `z-sum`, and `Auto-Gate SQ4 mmap`).

Run from the repository root:
    PYTHONPATH=src python examples/demo_synthetic.py
"""
from __future__ import annotations

import sys
import tempfile

import numpy as np

from two_view_rag import (
    DiskSQ4TokenStore,
    autogate_margin,
    build_n2_rerank_text,
    build_n2_sequence,
    confidence_gate_skip,
    rerank_fuse,
    sparse_maxsim_score,
    z_normalize,
    zmax_full,
    zmax_sampled,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    print("=== 1. Bounded Context (N2) Sequence Builder ===")
    doc_ids = list(range(1000, 1300))  # 300-token synthetic document
    seq_sep, ps1, pe1 = build_n2_sequence(
        doc_ids, chunk_start=200, chunk_end=240, cls_id=1, sep_id=2, head_tokens=64, margin_tokens=16
    )
    print(f"Far chunk [200:240] -> seq len={len(seq_sep)}, pool span=({ps1}, {pe1}), slice[0..3]={seq_sep[ps1:ps1+3]}")

    seq_merge, ps2, pe2 = build_n2_sequence(
        doc_ids, chunk_start=70, chunk_end=100, cls_id=1, sep_id=2, head_tokens=64, margin_tokens=16
    )
    print(f"Near-head chunk [70:100] (overlaps head<=64) -> seq len={len(seq_merge)}, pool span=({ps2}, {pe2})")

    sample_doc = (
        "ACME Health Policy 2026 - Republic of Freedonia.\n"
        "All outpatient copayments are waived for chronic cardiac care.\n"
        + ("Filler section text describing general administrative filing rules. " * 12)
        + "\nTable 4: Maximum Annual Dental Coverage is $1,250."
    )
    idx = sample_doc.index("Table 4:")
    rerank_txt = build_n2_rerank_text(sample_doc, idx, len(sample_doc), head_chars=95, margin_chars=60)
    print(f"Rerank text preview:\n{rerank_txt[:150]!r}...\n")

    print("=== 2. Dual-View Retrieval Fusion: z(naive, N2) ===")
    # 6 corpus chunks:
    #   chunk 0 = biography chunk about "Alan" missing surname (N2 rescues!)
    #   chunk 1..2 = self-contained law statutes (Naive wins cleanly; N2 blurs!)
    #   chunk 3..5 = distractors
    raw_naive = np.array([
        [0.18, 0.35, 0.31, 0.36, 0.33, 0.25],  # Query 0: missing-context query (gold = 0)
        [0.24, 0.92, 0.50, 0.48, 0.44, 0.39],  # Query 1: self-contained query (gold = 1)
    ])
    raw_n2 = np.array([
        [0.88, 0.41, 0.39, 0.40, 0.37, 0.32],  # Query 0: N2 rescues gold = 0 cleanly!
        [0.55, 0.59, 0.58, 0.57, 0.56, 0.54],  # Query 1: N2 dilutes distinction inside document!
    ])
    fused_full = zmax_full(raw_naive, raw_n2)
    fused_smp = zmax_sampled(raw_naive, raw_n2, sample_k=6, pool_n=3, seed=0)
    print("Top-1 Naive :", raw_naive.argmax(axis=1).tolist(), "(fails Query 0!)")
    print("Top-1 N2    :", raw_n2.argmax(axis=1).tolist(), "(diluted margin on Query 1)")
    print("Top-1 z-max :", fused_full.argmax(axis=1).tolist(), "(wins BOTH queries!)")
    print("Top-1 z-max (sampled):", fused_smp.argmax(axis=1).tolist(), "\n")

    print("=== 3. Cross-Encoder z-sum Reranking (`STD+ours+zsumN2`) ===")
    logits_chunk = np.array([[1.4, 1.8, 0.5, 0.4]])  # gold chunk 0 lacks head info -> loses to distractor 1
    logits_n2 = np.array([[4.5, 1.2, 0.9, 0.7]])     # N2 cross-encoder sees head + +-32 -> spots gold 0!
    fused_ce = rerank_fuse([logits_chunk, logits_n2], mode="zsum")
    print("Chunk-only top-1:", int(logits_chunk[0].argmax()), "| zsum(c, n2) top-1:", int(fused_ce[0].argmax()), "\n")

    print("=== 4. Auto-Gate Routing + Disk SQ4 mmap Token Store ===")
    zn = z_normalize(raw_naive, axis=1)
    z2 = z_normalize(raw_n2, axis=1)
    margins, route_n2 = autogate_margin(zn, z2, top_m=3)
    skips = confidence_gate_skip(fused_full, tau=0.8)
    print(f"AutoGate margins={np.round(margins, 3).tolist()}, route_N2={route_n2.tolist()}, ConfGate skip={skips.tolist()}")

    rng = np.random.default_rng(42)
    chunk_tokens = [rng.normal(size=(12, 64)).astype(np.float32) for _ in range(6)]
    chunk_tokens = [c / np.linalg.norm(c, axis=1, keepdims=True) for c in chunk_tokens]
    q_tok = chunk_tokens[0][:4]  # matches chunk 0 tokens closely

    with tempfile.TemporaryDirectory() as tmpdir:
        store = DiskSQ4TokenStore(tmpdir, name="n2_tokens")
        store.write(chunk_tokens)
        bin_kb = store.bin_path.stat().st_size / 1024.0
        with store:
            cands = [0, 2, 4]
            h_cand, local_ids = store.read_candidates(cands)
            cand_list = [h_cand[local_ids == li] for li in range(len(cands))]
            sp_scores = sparse_maxsim_score(q_tok, cand_list, k=16)
            print(
                f"Disk SQ4 file={bin_kb:.2f} KiB | MaxSim scores over cands {cands}: "
                f"{np.round(sp_scores, 3).tolist()} -> winner chunk={cands[int(sp_scores.argmax())]}"
            )


if __name__ == "__main__":
    main()
