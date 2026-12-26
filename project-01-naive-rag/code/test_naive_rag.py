"""Tests for Project 1: Naive RAG. Run: python3 -m unittest discover -s code -v"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from naive_rag import CORPUS, NaiveRAG, chunk_corpus, evaluate, tokenize


class TestNaiveRAG(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rag = NaiveRAG()

    def test_tokenize_removes_stopwords(self) -> None:
        self.assertEqual(tokenize("What is the bias?"), ["bias"])

    def test_chunk_ids_are_stable_and_traceable(self) -> None:
        chunks = chunk_corpus(CORPUS)
        self.assertTrue(chunks)
        self.assertTrue(all("#c" in chunk.chunk_id for chunk in chunks))
        self.assertTrue(
            all(chunk.chunk_id.startswith(chunk.doc_id) for chunk in chunks)
        )

    def test_retrieval_finds_relevant_document(self) -> None:
        hits = self.rag.index.search("precision recall false alarm missed case", top_k=3)
        self.assertEqual(hits[0]["doc_id"], "precision-recall")

    def test_answer_is_grounded_with_citations(self) -> None:
        result = self.rag.answer("What is the difference between bias and variance?")
        self.assertFalse(result["refused"])
        self.assertTrue(result["citations"])
        for citation in result["citations"]:
            self.assertIn(f"[{citation}]", str(result["answer"]))

    def test_weak_evidence_is_refused(self) -> None:
        result = self.rag.answer("What is the capital of France?")
        self.assertTrue(result["refused"])
        self.assertEqual(result["citations"], [])

    def test_evaluation_reports_recall_and_hit_rate(self) -> None:
        metrics = evaluate(self.rag, top_k=3)
        self.assertIn("recall_at_3", metrics)
        self.assertIn("hit_rate", metrics)
        self.assertGreaterEqual(float(metrics["recall_at_3"]), 0.0)
        self.assertLessEqual(float(metrics["recall_at_3"]), 1.0)
        self.assertEqual(metrics["in_scope_questions"], 20)
        self.assertEqual(metrics["out_of_scope_questions"], 3)


if __name__ == "__main__":
    unittest.main()
