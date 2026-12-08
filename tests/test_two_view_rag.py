"""Unit tests for the `two_view_rag` package (`HL-Pool`, `TVR`, `TVR-Rerank`, `TVR-Gate`)."""
from __future__ import annotations

import sys
import tempfile
import unittest

import numpy as np

from two_view_rag import (
    DiskSQ4TokenStore,
    TwoViewRetriever,
    autogate_margin,
    build_hl_pool_sequence,
    build_hl_rerank_text,
    build_n2_rerank_text,
    build_n2_sequence,
    chunk_by_paragraphs,
    chunk_document,
    confidence_gate_skip,
    pack_uint4,
    rerank_fuse,
    rrf_fuse,
    sparse_maxsim_score,
    sq4_dequantize_per_dim,
    sq4_quantize_per_dim,
    tvr_gate_margin,
    tvr_rerank_fuse,
    tvr_score,
    tvr_score_sampled,
    unpack_uint4,
    zmax_full,
    zmax_sampled,
)


class TestHLPoolContext(unittest.TestCase):
    def test_hl_pool_sequence_with_head_and_margin_sep(self) -> None:
        doc = list(range(100, 400))
        seq, ps, pe = build_hl_pool_sequence(
            doc, chunk_start=200, chunk_end=220, cls_id=1, sep_id=2, instr_ids=[9, 9],
            head_tokens=32, margin_tokens=8, max_length=512,
        )
        self.assertEqual(seq[:3], [1, 9, 9])
        self.assertEqual(seq[3:35], doc[:32])
        self.assertEqual(seq[35], 2)
        self.assertEqual(seq[ps:pe], doc[200:220])
        self.assertEqual(seq[-1], 2)

    def test_hl_pool_merges_when_near_head(self) -> None:
        doc = list(range(500, 650))
        seq, ps, pe = build_hl_pool_sequence(
            doc, chunk_start=35, chunk_end=50, cls_id=10, sep_id=20, head_tokens=32, margin_tokens=8
        )
        self.assertEqual(seq[1:-1], doc[:58])
        self.assertEqual(seq[ps:pe], doc[35:50])

    def test_hl_pool_truncates_cleanly(self) -> None:
        doc = list(range(1000))
        seq, ps, pe = build_hl_pool_sequence(
            doc, chunk_start=800, chunk_end=950, cls_id=1, sep_id=2, head_tokens=128, margin_tokens=32, max_length=200
        )
        self.assertEqual(len(seq), 200)
        self.assertEqual(seq[-1], 2)
        self.assertLess(ps, pe)
        self.assertLessEqual(pe, 199)

    def test_hl_rerank_text_overlap_and_gap(self) -> None:
        txt = "0123456789" * 10
        merged = build_hl_rerank_text(txt, 25, 35, head_chars=20, margin_chars=10)
        self.assertNotIn("...", merged)
        self.assertEqual(merged, txt[:45])

        split = build_hl_rerank_text(txt, 70, 80, head_chars=15, margin_chars=5, separator="|")
        self.assertEqual(split, txt[:15] + "|" + txt[65:85])


class TestTVRFusion(unittest.TestCase):
    def test_tvr_rescues_both_views(self) -> None:
        sn = np.array([
            [0.20, 0.40, 0.38, 0.35],
            [0.30, 0.90, 0.50, 0.45],
        ])
        s2 = np.array([
            [0.92, 0.45, 0.44, 0.43],
            [0.60, 0.62, 0.61, 0.59],
        ])
        fused = tvr_score(sn, s2)
        self.assertEqual(fused.argmax(axis=1).tolist(), [0, 1])

    def test_tvr_sampled_masks_outside_union(self) -> None:
        rng = np.random.default_rng(7)
        sn = rng.normal(size=(5, 200))
        s2 = rng.normal(size=(5, 200))
        fused = tvr_score_sampled(sn, s2, sample_k=50, pool_n=10, seed=0)
        self.assertEqual(fused.shape, (5, 200))
        kept = (fused > -1e8).sum(axis=1)
        self.assertTrue(np.all(kept >= 10) and np.all(kept <= 20))

    def test_tvr_rerank_and_rrf_fuse(self) -> None:
        v1 = np.array([1.8, 2.0, 0.5, 0.2])
        v2 = np.array([5.0, 1.5, 0.8, 0.1])
        self.assertEqual(int(tvr_rerank_fuse([v1, v2], mode="zsum").argmax()), 0)
        self.assertEqual(int(tvr_rerank_fuse([v1, v2], mode="zmax").argmax()), 0)
        self.assertEqual(int(tvr_rerank_fuse([v1, v2], mode="first").argmax()), 1)
        rrf = rrf_fuse([v1, v2], k=60)
        self.assertAlmostEqual(float(rrf[1]), 1.0 / 61.0 + 1.0 / 62.0)

    def test_legacy_aliases_match_primary(self) -> None:
        self.assertIs(build_n2_sequence, build_hl_pool_sequence)
        self.assertIs(build_n2_rerank_text, build_hl_rerank_text)
        self.assertIs(zmax_full, tvr_score)
        self.assertIs(zmax_sampled, tvr_score_sampled)
        self.assertIs(rerank_fuse, tvr_rerank_fuse)
        self.assertIs(autogate_margin, tvr_gate_margin)


class TestTVRGateAndSQ4(unittest.TestCase):
    def test_tvr_gate_and_confidence_gate(self) -> None:
        zn = np.array([
            [0.1, 0.9, 0.8, 0.7],
            [2.5, 0.2, 0.1, 0.0],
        ])
        z2 = np.array([
            [1.8, 1.4, 1.3, 0.2],
            [0.4, 0.3, 0.2, 0.1],
        ])
        margins, route_hl = tvr_gate_margin(zn, z2, top_m=3)
        self.assertTrue(bool(route_hl[0]))
        self.assertFalse(bool(route_hl[1]))
        self.assertGreater(margins[0], 0.0)
        self.assertLess(margins[1], 0.0)

        skips = confidence_gate_skip(np.maximum(zn, z2), tau=1.0)
        self.assertEqual(skips.tolist(), [False, True])

    def test_sq4_pack_mmap_and_sparse_maxsim(self) -> None:
        rng = np.random.default_rng(123)
        chunks = [rng.normal(size=(10, 32)).astype(np.float32) for _ in range(5)]
        chunks = [c / np.linalg.norm(c, axis=1, keepdims=True) for c in chunks]

        q4, vmin, scale = sq4_quantize_per_dim(chunks[0])
        packed = pack_uint4(q4)
        self.assertEqual(packed.shape, (10, 16))
        unpacked = unpack_uint4(packed, 32)
        np.testing.assert_array_equal(q4, unpacked)
        recon = sq4_dequantize_per_dim(unpacked, vmin, scale)
        self.assertLess(np.abs(recon - chunks[0]).max(), 0.25)

        with tempfile.TemporaryDirectory() as tmpdir:
            store = DiskSQ4TokenStore(tmpdir, name="test_tok")
            store.write(chunks)
            with store:
                h_cand, local_ids = store.read_candidates([2, 0, 4])
                cand_list = [h_cand[local_ids == i] for i in range(3)]
                scores = sparse_maxsim_score(chunks[2][:4], cand_list, k=16)
                self.assertEqual(int(scores.argmax()), 0)


class _MockDualEncoder:
    """Deterministic lightweight mock encoder to test `TwoViewRetriever` without loading HF weights."""

    def encode_corpus_two_views(self, docs, chunk_char_spans_per_doc, **_kw):
        naive, hl = [], []
        for doc_idx, (doc, spans) in enumerate(zip(docs, chunk_char_spans_per_doc)):
            for cs, ce in spans:
                txt = doc[cs:ce].lower()
                # Query target is about "switzerland": only visible at doc head or full doc, not chunk 1 alone
                v_n = np.array([1.0 if "switzerland" in txt else 0.0, 0.2 if doc_idx == 0 else 1.0], dtype=np.float32)
                v_h = np.array([1.0 if "switzerland" in doc.lower() else 0.0, 0.1], dtype=np.float32)
                naive.append(v_n / np.linalg.norm(v_n))
                hl.append(v_h / np.linalg.norm(v_h))
        arr_n, arr_h = np.stack(naive), np.stack(hl)
        return {"naive_embs": arr_n, "hl_pool_embs": arr_h, "n2_embs": arr_h}

    def encode_queries(self, queries):
        out = []
        for q in queries:
            v = np.array([1.0 if "switzerland" in q.lower() else 0.0, 0.1], dtype=np.float32)
            out.append(v / np.linalg.norm(v))
        return np.stack(out)


class TestHighLevelRetrieverAndChunking(unittest.TestCase):
    def test_lazy_torch_import(self) -> None:
        # Pure package import must not require eager torch import (unless already imported by caller)
        import two_view_rag  # noqa: F401
        self.assertIn("two_view_rag.retriever", sys.modules)

    def test_chunk_document_and_paragraphs(self) -> None:
        doc = ("First paragraph about Switzerland policy.\n\n"
               "Second paragraph with filler rules. " * 6 + "\n\n"
               "Third paragraph with deductible CHF 250.")
        spans_doc = chunk_document(doc, max_chars=120, overlap_chars=0)
        self.assertGreaterEqual(len(spans_doc), 3)
        for s, e in spans_doc:
            self.assertTrue(0 <= s < e <= len(doc))
            self.assertTrue(doc[s:e].strip())

        spans_para = chunk_by_paragraphs("Short.\n\nA much longer second paragraph that stands on its own.", min_chars=20)
        self.assertEqual(len(spans_para), 1)  # short fragment merged cleanly
        self.assertEqual(chunk_document("   "), [])

    def test_two_view_retriever_index_and_search(self) -> None:
        docs = [
            "Policy for Switzerland.\n\n" + ("General rules apply here. " * 4) + "\n\nDeductible is CHF 250.",
            "Policy for Japan. Medical emergency limit is JPY 5,000,000.",
        ]
        retriever = TwoViewRetriever(encoder=_MockDualEncoder()).index(docs, chunk_chars=80)
        hits_tvr = retriever.search("What is deductible in Switzerland?", top_k=2, mode="tvr")
        self.assertEqual(hits_tvr[0].doc_id, 0)
        self.assertIn("Switzerland", hits_tvr[0].hl_text)

        hits_naive = retriever.search("What is deductible in Switzerland?", top_k=2, mode="naive")
        self.assertEqual(len(hits_naive), 2)

        hits_sampled = retriever.search("What is deductible in Switzerland?", top_k=2, mode="tvr", sample_k=2, pool_n=2)
        self.assertEqual(hits_sampled[0].doc_id, 0)


if __name__ == "__main__":
    unittest.main()
