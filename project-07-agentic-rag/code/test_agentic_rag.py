"""Tests for Project 7 Agentic RAG (standard library unittest only)."""

import importlib.util
import sys
import unittest
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "agentic_rag_p7", Path(__file__).resolve().parent / "agentic_rag.py"
)
assert _SPEC and _SPEC.loader
agentic = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = agentic
_SPEC.loader.exec_module(agentic)


class AgenticRAGTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.system = agentic.AgenticRAG()

    def test_planner_decomposes_compound_question(self):
        plan = agentic.plan(
            "How do L1 and L2 regularisation differ, and how does gradient "
            "boosting build trees to fix errors?"
        )
        self.assertEqual(len(plan), 2)
        self.assertEqual(plan[1]["tool"], "corrective_fallback")
        # Short follow-up clauses merge back into the main clause.
        merged = agentic.plan(
            "Months after launch the data changed and results got worse "
            "over time. What do we watch?"
        )
        self.assertEqual(len(merged), 1)
        # Merged clause matches drift/production/monitoring entities.
        self.assertEqual(merged[0]["tool"], "graph_global")

    def test_router_chooses_tool_by_subgoal_type(self):
        cases = {
            "What does the margin mean in a support vector machine?":
                "corrective_fallback",
            "How do bias, variance, overfitting and regularisation connect?":
                "graph_global",
            "L1 coefficients exactly zero: which penalty does that?":
                "hybrid_search",
            "The model is too flexible and keeps memorising examples.":
                "multi_query_search",
            "Which documents mention calibration?": "structured_lookup",
            "What does probability calibration mean?": "naive_search",
        }
        for question, tool in cases.items():
            self.assertEqual(agentic.plan(question)[0]["tool"], tool, question)

    def test_calculator_tool_is_safe_and_correct(self):
        self.assertEqual(agentic.safe_calculate("60 / 80 * 100"), 75.0)
        with self.assertRaises(ValueError):
            agentic.safe_calculate("__import__('os').system('echo hi')")
        result = self.system.answer(
            "A model flags 80 cases and 60 are truly positive. Compute "
            "precision as a percentage, and explain why precision and "
            "recall trade off at a threshold."
        )
        self.assertFalse(result["refused"])
        self.assertIn("75%", result["answer"])
        self.assertIn("calculator", result["tools_used"])
        self.assertTrue(result["citations"])

    def test_compound_primary_and_fallback_answer(self):
        result = self.system.answer(
            "How do L1 and L2 regularisation differ, and how does gradient "
            "boosting build trees to fix errors?"
        )
        self.assertFalse(result["refused"])
        cited_docs = {cid.split("#")[0] for cid in result["citations"]}
        self.assertIn("regularisation", cited_docs)
        self.assertIn("fallback-gradient-boosting", cited_docs)
        self.assertEqual(result["tool_calls"], 2)
        self.assertEqual(
            result["agent_trace"]["stop_reason"], "all_subgoals_satisfied"
        )

    def test_weak_evidence_replans_and_loop_is_prevented(self):
        result = self.system.answer("What is the capital of France?")
        self.assertTrue(result["refused"])
        self.assertEqual(result["citations"], [])
        self.assertGreaterEqual(result["replans"], 1)
        self.assertTrue(result["loop_prevented"])
        decisions = [s["decision"] for s in result["agent_trace"]["steps"]]
        self.assertIn("replan_weak_evidence", decisions)
        self.assertIn("stop_no_new_evidence", decisions)
        # No tool is repeated for the same sub-goal.
        pairs = [(s["subgoal_id"], s["tool"])
                 for s in result["agent_trace"]["steps"]]
        self.assertEqual(len(pairs), len(set(pairs)))

    def test_step_budget_is_enforced(self):
        small = agentic.AgenticRAG(step_budget=1)
        result = small.answer(
            "How do L1 and L2 regularisation differ, and how does gradient "
            "boosting build trees to fix errors?"
        )
        self.assertEqual(result["tool_calls"], 1)
        self.assertTrue(result["budget_exhausted"])
        self.assertEqual(
            result["agent_trace"]["stop_reason"], "budget_exhausted"
        )
        self.assertTrue(result["partial"])

    def test_structured_lookup_lists_documents(self):
        result = self.system.answer(
            "Which documents mention calibration, and what does "
            "calibration mean?"
        )
        self.assertFalse(result["refused"])
        self.assertIn("Documents mentioning calibration", result["answer"])
        self.assertIn("structured_lookup", result["tools_used"])
        cited_docs = {cid.split("#")[0] for cid in result["citations"]}
        self.assertTrue({"calibration", "roc-auc"} <= cited_docs)

    def test_partial_answer_states_the_gap(self):
        result = self.system.answer(
            "What is bias, and what is the capital of France?"
        )
        self.assertFalse(result["refused"])
        self.assertTrue(result["partial"])
        self.assertIn("bias-variance", {
            cid.split("#")[0] for cid in result["citations"]
        })

    def test_trace_is_complete_and_inspectable(self):
        result = self.system.answer(
            "How do precision, recall and calibration connect, and how "
            "does LoRA fine-tuning work?"
        )
        trace = result["agent_trace"]
        self.assertIn("not an LLM agent", trace["planner"])
        self.assertEqual(len(trace["plan"]), 2)
        for step in trace["steps"]:
            self.assertIn("tool", step)
            self.assertIn("observation", step)
            self.assertIn("decision", step)
        self.assertTrue(trace["visited_chunks"])
        self.assertLessEqual(result["tool_calls"], trace["step_budget"])
        self.assertLessEqual(len(result["retrieved"]), 6)

    def test_evaluation_structure_and_agentic_gain(self):
        metrics = agentic.evaluate(top_k=3)
        for set_name in (
            "combined_set", "reflection_set", "fallback_set",
            "relationship_set", "agentic_set", "grand_total_set",
        ):
            self.assertIn(set_name, metrics)
            for system_name in (
                "naive", "multi_query", "hybrid", "self_rag",
                "corrective", "graphrag", "agentic",
            ):
                self.assertIn(system_name, metrics[set_name])
        agentic_set = metrics["agentic_set"]
        self.assertGreater(
            agentic_set["agentic"]["recall_at_3"],
            agentic_set["corrective"]["recall_at_3"],
        )
        self.assertGreater(
            agentic_set["agentic"]["multi_step_success_rate"],
            agentic_set["graphrag"]["multi_step_success_rate"],
        )
        # The gain is bought with extra tool calls; cost must be reported.
        self.assertGreater(agentic_set["agentic"]["avg_tool_calls"], 1.0)
        self.assertIsNotNone(
            agentic_set["agentic"]["budget_exhaustion_rate"]
        )
        self.assertIsNotNone(agentic_set["agentic"]["loop_prevented_rate"])
        # Unsupported discipline is kept across every set.
        self.assertEqual(
            metrics["grand_total_set"]["agentic"]
            ["unsupported_sentence_rate"],
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
