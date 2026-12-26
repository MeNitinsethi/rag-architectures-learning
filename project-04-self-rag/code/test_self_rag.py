import importlib.util
import sys
import unittest
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "self_rag_p4", Path(__file__).with_name("self_rag.py")
)
assert _spec and _spec.loader
self_rag = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = self_rag
_spec.loader.exec_module(self_rag)


class SelfRAGTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.system = self_rag.SelfRAG()

    def test_no_retrieve_for_unknown_concepts(self):
        result = self.system.answer("What is the capital of France?")
        self.assertTrue(result["refused"])
        self.assertEqual(
            result["reflection_trace"][0]["token"], "[NoRetrieve]"
        )

    def test_partial_answer_states_the_gap(self):
        result = self.system.answer(
            "What does calibration mean, and what exact threshold should a "
            "hospital use for screening?"
        )
        self.assertFalse(result["refused"])
        self.assertTrue(result["partial"])
        self.assertIn("only part of this question", result["answer"])
        self.assertIn("calibration#c0", result["citations"])

    def test_topical_lure_is_refused_after_revision(self):
        result = self.system.answer(
            "What exact learning rate should I use for XGBoost on tabular data?"
        )
        self.assertTrue(result["refused"])
        steps = [s["step"] for s in result["reflection_trace"]]
        self.assertIn("revise_retrieve_expanded", steps)
        self.assertEqual(result["reflection_trace"][-1]["token"], "[Refuse]")

    def test_paraphrase_revised_with_expanded_query(self):
        result = self.system.answer(
            "Months after launch the data changed and results got worse over "
            "time. What do we watch?"
        )
        self.assertFalse(result["refused"])
        self.assertIn("model-drift#c0", result["citations"])

    def test_final_answer_has_no_unsupported_sentences(self):
        for item in self_rag.REFLECTION_QUESTIONS:
            result = self.system.answer(str(item["question"]))
            self.assertEqual(result["unsupported_after"], 0)

    def test_reflection_trace_is_logged(self):
        result = self.system.answer("What is the difference between bias and variance?")
        steps = [s["step"] for s in result["reflection_trace"]]
        self.assertEqual(steps[0], "retrieve_decision")
        self.assertIn("grade_chunks", steps)
        self.assertIn("draft_and_check", steps)

    def test_evaluation_covers_all_four_systems(self):
        metrics = self_rag.evaluate()
        for set_name in ("combined_set", "reflection_set", "grand_total_set"):
            self.assertEqual(
                set(metrics[set_name]),
                {"naive", "multi_query", "hybrid", "self_rag"},
            )
        reflection = metrics["reflection_set"]["self_rag"]
        self.assertEqual(reflection["out_of_scope_refusal_rate"], 1.0)
        self.assertEqual(reflection["unsupported_sentence_rate"], 0.0)

    def test_draft_unsupported_rate_falls_after_reflection(self):
        metrics = self_rag.evaluate()
        draft = metrics["self_rag_draft_reflection"]
        self.assertGreater(draft["unsupported_rate_before"], 0.0)
        self.assertEqual(draft["unsupported_rate_after"], 0.0)


if __name__ == "__main__":
    unittest.main()
