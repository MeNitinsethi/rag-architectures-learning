import importlib.util
import sys
import unittest
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "corrective_rag_p5", Path(__file__).with_name("corrective_rag.py")
)
assert _spec and _spec.loader
corrective = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = corrective
_spec.loader.exec_module(corrective)


class CorrectiveRAGTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.system = corrective.CorrectiveRAG()

    def test_correct_evidence_refines_without_fallback(self):
        result = self.system.answer(
            "L1 coefficients exactly zero: which penalty does that?"
        )
        self.assertFalse(result["refused"])
        self.assertEqual(result["action"], "refine_only")
        self.assertFalse(result["fallback_triggered"])
        self.assertIn("Correct", result["primary_verdicts"])
        self.assertIn("regularisation#c0", result["citations"])

    def test_ambiguous_evidence_refines_and_falls_back(self):
        result = self.system.answer(
            "Months after launch the data changed and results got worse "
            "over time. What do we watch?"
        )
        self.assertFalse(result["refused"])
        self.assertEqual(result["action"], "refine_and_fallback")
        self.assertTrue(result["fallback_triggered"])
        self.assertIn("model-drift#c0", result["citations"])

    def test_incorrect_evidence_discarded_fallback_answers(self):
        result = self.system.answer(
            "How does gradient boosting build trees one after another to "
            "fix errors?"
        )
        self.assertFalse(result["refused"])
        self.assertEqual(result["action"], "discard_and_fallback")
        self.assertEqual(
            result["primary_verdicts"], ["Incorrect"] * 3
        )
        self.assertIn("fallback-gradient-boosting#c0", result["citations"])

    def test_fallback_failure_still_refuses(self):
        result = self.system.answer("What is the capital of France?")
        self.assertTrue(result["refused"])
        self.assertTrue(result["fallback_triggered"])
        self.assertEqual(result["citations"], [])
        self.assertEqual(
            result["corrective_trace"][-1]["token"], "[Refuse]"
        )

    def test_exact_request_answered_partially_from_fallback(self):
        result = self.system.answer(
            "What exact learning rate should I use for XGBoost on tabular data?"
        )
        self.assertFalse(result["refused"])
        self.assertTrue(result["partial"])
        self.assertIn("only part of this question", result["answer"])
        self.assertTrue(
            any(c.startswith("fallback-") for c in result["citations"])
        )

    def test_strong_generic_match_is_not_correct_with_unknown_concepts(self):
        # HNSW/database/quickly are unknown to the primary corpus; the
        # embeddings chunk must not grade Correct and skip the fallback.
        result = self.system.answer(
            "How does HNSW search a vector database quickly?"
        )
        self.assertTrue(result["fallback_triggered"])
        self.assertIn("fallback-vector-databases#c0", result["citations"])

    def test_trace_logs_verdicts_and_action(self):
        result = self.system.answer(
            "What does PCA do with principal components and variance explained?"
        )
        steps = [s["step"] for s in result["corrective_trace"]]
        self.assertEqual(steps[0], "evaluate_primary")
        self.assertIn("action", steps)
        self.assertIn("knowledge_refinement", steps)

    def test_evaluation_covers_all_five_systems(self):
        metrics = corrective.evaluate()
        for set_name in ("combined_set", "reflection_set", "fallback_set",
                         "grand_total_set"):
            self.assertEqual(
                set(metrics[set_name]),
                {"naive", "multi_query", "hybrid", "self_rag", "corrective"},
            )
        fallback = metrics["fallback_set"]["corrective"]
        self.assertEqual(fallback["recall_at_3"], 1.0)
        self.assertEqual(fallback["in_scope_answered_rate"], 1.0)
        self.assertEqual(fallback["out_of_scope_refusal_rate"], 1.0)
        self.assertEqual(fallback["fallback_trigger_rate"], 1.0)
        self.assertEqual(fallback["unsupported_sentence_rate"], 0.0)
        # Earlier systems cannot access the fallback corpus.
        for name in ("naive", "multi_query", "hybrid", "self_rag"):
            self.assertEqual(
                metrics["fallback_set"][name]["recall_at_3"], 0.0
            )

    def test_verdict_distribution_reported(self):
        metrics = corrective.evaluate()
        dist = metrics["grand_total_set"]["corrective"][
            "primary_verdict_distribution"
        ]
        self.assertEqual(set(dist), {"Correct", "Ambiguous", "Incorrect"})
        total = sum(v["count"] for v in dist.values())
        self.assertEqual(total, 56 * 3)


if __name__ == "__main__":
    unittest.main()
