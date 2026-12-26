import unittest

from multi_query_rag import (
    MultiQueryRAG,
    evaluate,
    expand_queries,
    reciprocal_rank_fusion,
)


class TestExpandQueries(unittest.TestCase):
    def test_paraphrase_expands_to_corpus_terms(self):
        variants = expand_queries(
            "The model is too flexible and keeps memorising training examples."
        )
        self.assertGreater(len(variants), 1)
        self.assertIn("overfitting", variants[-1])

    def test_unknown_question_is_not_expanded(self):
        self.assertEqual(
            expand_queries("What is the capital of France?"),
            ["What is the capital of France?"],
        )


class TestFusion(unittest.TestCase):
    def test_chunk_found_by_two_variants_wins(self):
        a = [{"chunk_id": "x#c0", "doc_id": "x", "score": 0.5},
             {"chunk_id": "y#c0", "doc_id": "y", "score": 0.4}]
        b = [{"chunk_id": "y#c0", "doc_id": "y", "score": 0.6},
             {"chunk_id": "z#c0", "doc_id": "z", "score": 0.3}]
        fused = reciprocal_rank_fusion([a, b])
        self.assertEqual(fused[0]["chunk_id"], "y#c0")
        self.assertEqual(fused[0]["found_by_variants"], 2)
        self.assertEqual(len(fused), 3)  # deduplicated


class TestMultiQueryRAG(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rag = MultiQueryRAG()

    def test_paraphrase_question_answered_with_citations(self):
        result = self.rag.answer(
            "Our validation looks perfect because the pipeline is cheating "
            "by seeing future answers. What went wrong?"
        )
        self.assertFalse(result["refused"])
        self.assertTrue(result["citations"])
        self.assertIn("leakage", result["answer"].lower())

    def test_out_of_scope_refused(self):
        result = self.rag.answer("What is the capital of France?")
        self.assertTrue(result["refused"])
        self.assertEqual(result["citations"], [])

    def test_no_duplicate_chunks_in_retrieval(self):
        _, retrieved = self.rag.retrieve(
            "For rare disease screening, should we fear false alarms or missed cases more?"
        )
        ids = [item["chunk_id"] for item in retrieved]
        self.assertEqual(len(ids), len(set(ids)))


class TestEvaluation(unittest.TestCase):
    def test_baseline_and_multi_query_measured_on_same_set(self):
        metrics = evaluate(top_k=3)
        self.assertEqual(metrics["in_scope_questions"], 16)
        self.assertEqual(metrics["out_of_scope_questions"], 4)
        for name in ("naive_baseline", "multi_query"):
            self.assertIn("recall_at_3", metrics[name])
            self.assertEqual(
                metrics[name]["out_of_scope_refusal_rate"], 1.0
            )


if __name__ == "__main__":
    unittest.main()
