"""Tests for Project 6 GraphRAG (standard library unittest only)."""

import importlib.util
import sys
import unittest
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "graph_rag_p6", Path(__file__).resolve().parent / "graph_rag.py"
)
assert _SPEC and _SPEC.loader
graph = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = graph
_SPEC.loader.exec_module(graph)


class GraphRAGTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.system = graph.GraphRAG()

    def test_entity_extraction_uses_lexicon_aliases(self):
        entities = graph.extract_entities(
            "The model is too flexible and keeps memorising examples."
        )
        self.assertIn("variance", entities)
        self.assertIn("overfitting", entities)

    def test_graph_has_provenance_on_edges(self):
        stats = self.system.graph_stats()
        self.assertGreater(stats["entity_nodes"], 40)
        self.assertGreater(stats["relationship_edges"], 80)
        self.assertGreater(stats["mention_edges"], 80)
        for edge in self.system.edges:
            self.assertTrue(edge["chunk_ids"])
            self.assertTrue(edge["doc_ids"])
            self.assertTrue(edge["relation_types"])
            self.assertGreaterEqual(edge["weight"], 1)

    def test_communities_cover_every_entity_once(self):
        covered = [
            entity
            for community in self.system.communities
            for entity in community["entities"]
        ]
        self.assertEqual(sorted(covered), self.system.entities)
        self.assertEqual(len(covered), len(set(covered)))
        self.assertGreater(len(self.system.communities), 3)

    def test_community_summaries_are_cited(self):
        for summary in self.system.community_summaries:
            self.assertTrue(summary["top_entities"])
            for entry in summary["summary_sentences"]:
                chunk = self.system.chunk_by_id[entry["citation"]]
                self.assertIn(entry["sentence"], chunk.text)

    def test_local_search_trace_and_answer(self):
        result = self.system.answer("What does probability calibration mean?")
        self.assertEqual(result["route"], "local")
        self.assertFalse(result["refused"])
        self.assertIn("calibration", result["matched_entities"])
        self.assertTrue(result["graph_trace"]["traversed_edges"])
        self.assertTrue(result["citations"])

    def test_global_relationship_search_connects_documents(self):
        result = self.system.answer(
            "How do bias, variance, overfitting and regularisation connect?"
        )
        self.assertEqual(result["route"], "global")
        self.assertFalse(result["refused"])
        cited_docs = {cid.split("#")[0] for cid in result["citations"]}
        self.assertTrue(
            {"bias-variance", "overfitting", "regularisation"} <= cited_docs
        )
        self.assertTrue(result["graph_trace"]["communities_used"])

    def test_global_theme_search_uses_communities(self):
        result = self.system.answer(
            "Across the corpus, what are the main themes connecting model "
            "quality, evaluation and deployment?"
        )
        self.assertEqual(result["route"], "global")
        self.assertFalse(result["refused"])
        self.assertGreaterEqual(
            len(result["graph_trace"]["communities_used"]), 2
        )
        self.assertGreaterEqual(len(result["citations"]), 2)

    def test_out_of_scope_refuses(self):
        result = self.system.answer("What is the capital of France?")
        self.assertTrue(result["refused"])
        self.assertEqual(result["citations"], [])

    def test_graph_export_shape(self):
        exported = self.system.graph_dict()
        self.assertIn("method", exported)
        self.assertIn("stats", exported)
        self.assertTrue(exported["nodes"])
        self.assertTrue(exported["edges"])
        self.assertTrue(exported["mention_edges"])
        self.assertTrue(exported["community_summaries"])

    def test_evaluation_structure_and_relationship_gain(self):
        metrics = graph.evaluate(top_k=3)
        for set_name in (
            "combined_set", "reflection_set", "fallback_set",
            "relationship_set", "grand_total_set",
        ):
            self.assertIn(set_name, metrics)
            for system_name in (
                "naive", "multi_query", "hybrid", "self_rag",
                "corrective", "graphrag",
            ):
                self.assertIn(system_name, metrics[set_name])
        relationship = metrics["relationship_set"]
        self.assertGreater(
            relationship["graphrag"]["recall_at_3"],
            relationship["naive"]["recall_at_3"],
        )
        self.assertGreater(
            relationship["graphrag"]["relationship_success_rate"],
            relationship["hybrid"]["relationship_success_rate"],
        )
        # GraphRAG searches only the primary corpus, so it must not
        # magically solve Project 5's fallback-only questions.
        self.assertEqual(
            metrics["fallback_set"]["graphrag"]["recall_at_3"], 0.0
        )


if __name__ == "__main__":
    unittest.main()
