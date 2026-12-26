"""Tests for Project 8 Multi-Hop RAG (standard library unittest only)."""

import importlib.util
import sys
import unittest
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "multi_hop_rag_p8", Path(__file__).resolve().parent / "multi_hop_rag.py"
)
assert _SPEC and _SPEC.loader
multi_hop = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = multi_hop
_SPEC.loader.exec_module(multi_hop)


class MultiHopRAGTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.system = multi_hop.MultiHopRAG()

    def test_two_hop_bridge_chain(self):
        result = self.system.answer(
            "My model memorises noise. What control should I use, and "
            "which variant of that control sets some weights to "
            "exactly zero?"
        )
        self.assertFalse(result["refused"])
        self.assertEqual(result["hops_used"], 2)
        self.assertEqual(result["bridges"], ["regularisation"])
        self.assertEqual(result["stop_reason"], "chain_complete")
        cited_docs = {cid.split("#")[0] for cid in result["citations"]}
        self.assertIn("regularisation", cited_docs)
        self.assertIn("overfitting", cited_docs)

    def test_bridge_leads_to_evaluation_document(self):
        result = self.system.answer(
            "The generator sounds fluent but its answer is unsupported. "
            "How is the search step measured, and what must each "
            "passage preserve so it can be inspected?"
        )
        self.assertEqual(result["hops_used"], 2)
        self.assertEqual(result["bridges"], ["retrieval"])
        cited_docs = {cid.split("#")[0] for cid in result["citations"]}
        self.assertTrue(
            {"rag-basics", "chunking", "rag-evaluation"} <= cited_docs
        )

    def test_direct_question_stops_at_one_hop(self):
        result = self.system.answer(
            "What does probability calibration mean?"
        )
        self.assertFalse(result["refused"])
        self.assertEqual(result["hops_used"], 1)
        self.assertEqual(result["bridges"], [])
        self.assertTrue(result["chain_complete"])
        self.assertIn("calibration#c0", result["citations"])

    def test_out_of_scope_chain_breaks_and_refuses(self):
        result = self.system.answer("What is the capital of France?")
        self.assertTrue(result["refused"])
        self.assertEqual(result["hops_used"], 1)
        self.assertEqual(result["stop_reason"], "chain_broken_no_evidence")
        self.assertEqual(result["citations"], [])

    def test_hop_trace_logs_queries_bridges_and_decisions(self):
        result = self.system.answer(
            "My model memorises noise. What control should I use, and "
            "which variant of that control sets some weights to "
            "exactly zero?"
        )
        hops = result["hop_trace"]["hops"]
        self.assertEqual(len(hops), 2)
        self.assertIn("regularisation", hops[1]["query"])
        self.assertEqual(
            hops[0]["bridge_candidates"][0]["entity"], "regularisation"
        )
        self.assertIn("overfitting",
                      hops[0]["bridge_candidates"][0]["leads_to_docs"])
        for hop in hops:
            self.assertIn("retrieved", hop)
            self.assertIn("coverage_after_hop", hop)
            self.assertIn("decision", hop)

    def test_bridge_extraction_requires_new_document(self):
        graded = [{
            "chunk_id": "regularisation#c0", "doc_id": "regularisation",
            "verdict": "Ambiguous", "confidence": 0.3,
            "text": "Regularisation penalises complexity. L1 can shrink "
                    "some coefficients exactly to zero, which helps "
                    "feature selection.",
        }]
        bridges = multi_hop.extract_bridges(
            "Which variant sets weights to zero?", graded,
            evidence_docs={"regularisation", "overfitting", "data-leakage"},
            used_bridges=set(),
            entity_docs=self.system.entity_docs,
        )
        # Every candidate leads only to documents already in evidence.
        self.assertEqual(bridges, [])

    def test_hop_query_combines_bridge_and_goal(self):
        query = multi_hop.hop_query(
            "What control sets weights to zero?",
            {"entity": "regularisation",
             "aliases": ["regularisation", "penalises complexity"]},
        )
        self.assertIn("regularisation", query)
        self.assertIn("penalises complexity", query)
        self.assertIn("zero", query)

    def test_max_hops_budget_is_respected(self):
        system = multi_hop.MultiHopRAG(max_hops=1)
        result = system.answer(
            "My model memorises noise. What control should I use, and "
            "which variant of that control sets some weights to "
            "exactly zero?"
        )
        self.assertEqual(result["hops_used"], 1)
        self.assertEqual(result["stop_reason"], "max_hops")
        self.assertTrue(result["partial"])

    def test_no_fallback_corpus_access(self):
        # Primary corpus only: fallback topics cannot be recalled.
        result = self.system.answer(
            "How does gradient boosting build trees to fix errors?"
        )
        retrieved_docs = {h["doc_id"] for h in result["retrieved"]}
        self.assertFalse(
            any(doc.startswith("fallback-") for doc in retrieved_docs)
        )

    def test_evaluation_covers_all_eight_systems(self):
        metrics = multi_hop.evaluate(top_k=3)
        for set_name in ("combined_set", "reflection_set", "fallback_set",
                         "relationship_set", "agentic_set", "multi_hop_set",
                         "grand_total_set"):
            self.assertEqual(
                set(metrics[set_name]),
                {"naive", "multi_query", "hybrid", "self_rag",
                 "corrective", "graphrag", "agentic", "multi_hop"},
                set_name,
            )
        chain = metrics["multi_hop_set"]["multi_hop"]
        self.assertIsNotNone(chain["avg_hops"])
        self.assertGreater(chain["chain_success_rate"], 0.5)
        self.assertEqual(
            metrics["fallback_set"]["multi_hop"]["recall_at_3"], 0.0
        )
        self.assertEqual(len(metrics["final_series_comparison"]), 8)


if __name__ == "__main__":
    unittest.main()
