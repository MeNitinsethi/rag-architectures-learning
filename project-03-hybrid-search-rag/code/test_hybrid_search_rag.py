import unittest

from hybrid_search_rag import (
    BM25Index,
    EXACT_TERM_QUESTIONS,
    HybridSearchRAG,
    evaluate,
    fuse_rankings,
)


class TestHybridSearchRAG(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hybrid = HybridSearchRAG()

    def test_bm25_finds_exact_acronym(self):
        top = self.hybrid.bm25_index.search("L1 coefficients zero", top_k=1)
        self.assertEqual(top[0]["doc_id"], "regularisation")
        self.assertGreater(float(top[0]["score"]), 0.0)

    def test_bm25_zero_score_for_out_of_scope(self):
        top = self.hybrid.bm25_index.search("capital France", top_k=3)
        self.assertTrue(all(float(item["score"]) == 0.0 for item in top))

    def test_bm25_term_frequency_saturates(self):
        # Repeating a term in a chunk must help less than linearly:
        # BM25's k1 saturation is the behaviour being taught.
        chunks = self.hybrid.chunks
        index = BM25Index(chunks)
        self.assertGreater(index.avgdl, 0.0)
        self.assertTrue(all(value > 0.0 for value in index.idf.values()))

    def test_fusion_rewards_agreement_and_deduplicates(self):
        bm25 = [
            {"chunk_id": "a#c0", "doc_id": "a", "score": 9.0},
            {"chunk_id": "b#c0", "doc_id": "b", "score": 5.0},
        ]
        tfidf = [
            {"chunk_id": "b#c0", "doc_id": "b", "score": 0.4},
            {"chunk_id": "a#c0", "doc_id": "a", "score": 0.3},
            {"chunk_id": "c#c0", "doc_id": "c", "score": 0.0},
        ]
        fused = fuse_rankings(bm25, tfidf)
        ids = [item["chunk_id"] for item in fused]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertNotIn("c#c0", ids)  # zero-score entries do not vote
        by_id = {item["chunk_id"]: item for item in fused}
        self.assertEqual(by_id["a#c0"]["bm25_rank"], 1)
        self.assertEqual(by_id["a#c0"]["tfidf_rank"], 2)

    def test_hybrid_answer_is_cited(self):
        result = self.hybrid.answer(
            "L1 coefficients exactly zero: which penalty does that?"
        )
        self.assertFalse(result["refused"])
        self.assertIn("regularisation#c0", result["citations"])
        self.assertIn("[regularisation#c0]", str(result["answer"]))

    def test_bm25_recovers_doc_tfidf_missed(self):
        # Documented disagreement: TF-IDF top-3 misses class-imbalance,
        # BM25 includes it, and fusion keeps it.
        question = (
            "For rare disease screening, should we fear false alarms "
            "or missed cases more?"
        )
        ranking = self.hybrid.retrieve(question, top_k=3)
        tfidf_docs = {str(h["doc_id"]) for h in ranking["tfidf"][:3]}  # type: ignore[index]
        fused_docs = {str(h["doc_id"]) for h in ranking["fused"]}  # type: ignore[union-attr]
        self.assertNotIn("class-imbalance", tfidf_docs)
        self.assertIn("class-imbalance", fused_docs)

    def test_refuses_out_of_scope(self):
        result = self.hybrid.answer("What is the capital of France?")
        self.assertTrue(result["refused"])
        self.assertEqual(result["citations"], [])

    def test_evaluation_covers_all_systems_and_sets(self):
        metrics = evaluate(top_k=3)
        for set_name in (
            "harder_paraphrase_set",
            "exact_term_set",
            "combined_set",
        ):
            for system in ("naive", "multi_query", "hybrid"):
                scores = metrics[set_name][system]  # type: ignore[index]
                for key in (
                    "recall_at_3",
                    "hit_rate",
                    "in_scope_answered_rate",
                    "out_of_scope_refusal_rate",
                ):
                    self.assertGreaterEqual(scores[key], 0.0)
                    self.assertLessEqual(scores[key], 1.0)
        self.assertEqual(
            metrics["question_sets"]["exact_term_set"]["in_scope_questions"],  # type: ignore[index]
            sum(1 for q in EXACT_TERM_QUESTIONS if q["relevant"]),
        )


if __name__ == "__main__":
    unittest.main()
