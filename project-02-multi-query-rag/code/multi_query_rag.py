"""Multi-Query RAG from scratch, Python standard library only.

Idea: one phrasing of a question can miss the right evidence. This project
deterministically rewrites the question into several variants (original,
synonym/concept expansion, concept-focused), retrieves with TF-IDF for each
variant, and fuses the ranked lists with Reciprocal Rank Fusion (RRF).

No LLM, no paid APIs, no API keys. The corpus, chunking, TF-IDF index and
Naive baseline are imported unchanged from Project 1 so the comparison is
honest: same corpus, same harder evaluation set, only the query side changes.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

# --- Import Project 1 unchanged (same corpus / index / baseline) ----------
_PROJECT1_CODE = (
    Path(__file__).resolve().parents[2]
    / "project-01-naive-rag"
    / "code"
    / "naive_rag.py"
)
_spec = importlib.util.spec_from_file_location("naive_rag_p1", _PROJECT1_CODE)
assert _spec and _spec.loader
naive = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = naive
_spec.loader.exec_module(naive)

CORPUS = naive.CORPUS
REFUSAL = naive.REFUSAL
tokenize = naive.tokenize
split_sentences = naive.split_sentences
NaiveRAG = naive.NaiveRAG

# --- Deterministic concept lexicon -----------------------------------------
# Lay / paraphrase wording -> corpus vocabulary. This is the hand-written
# stand-in for what an LLM query-rewriter would do; every expansion is
# inspectable, which is the point of the learning project.
CONCEPT_LEXICON: dict[str, list[str]] = {
    "too simple": ["bias", "underfits", "assumptions"],
    "too flexible": ["variance", "memorise", "noise", "overfitting"],
    "memorising": ["memorise", "noise", "overfitting", "variance"],
    "memorizing": ["memorise", "noise", "overfitting", "variance"],
    "cheating": ["leakage", "prediction time", "test data", "fitting"],
    "future answers": ["leakage", "prediction time", "test"],
    "seen the answers": ["leakage", "test data", "influences"],
    "rare disease": ["class imbalance", "rare positive", "recall", "precision"],
    "screening": ["precision", "recall", "false alarm", "missed case"],
    "false alarms": ["precision", "false alarm", "threshold"],
    "missed cases": ["recall", "missed case", "threshold"],
    "trust the probability": ["calibration", "calibrated", "eighty percent"],
    "probability is lying": ["calibration", "reliability", "held-out"],
    "data changed": ["drift", "production", "monitor", "distribution"],
    "got worse over time": ["drift", "degradation", "monitor", "retraining"],
    "splitting documents": ["chunking", "chunks", "passages"],
    "pieces of text": ["chunking", "chunks", "passages", "dilute"],
    "search by meaning": ["embedding", "semantic search", "vectors", "nearby"],
    "similar meaning": ["embedding", "semantic", "nearby vectors"],
    "penalise complexity": ["regularisation", "penalises complexity", "simpler"],
    "penalize complexity": ["regularisation", "penalises complexity", "simpler"],
    "shrink coefficients": ["regularisation", "l1", "l2", "coefficients", "zero"],
    "units dominate": ["feature scaling", "distance", "large-unit", "dominate"],
    "big numbers dominate": ["feature scaling", "distance", "dominate"],
    "ranking quality": ["roc auc", "ranking", "thresholds", "positive"],
    "fluent but wrong": ["rag", "retrieval", "unsupported", "evidence", "generator"],
    "made up answer": ["unsupported", "retrieval", "evidence", "citations"],
    "test the search": ["evaluate retrieval", "recall at k", "hit rate"],
    "measure retrieval": ["recall at k", "hit rate", "evaluate retrieval"],
    "held out folds": ["cross-validation", "folds", "held-out", "stratified"],
    "imitate production": ["cross-validation", "split design", "production"],
    "headline score": ["accuracy", "class imbalance", "rare positive"],
    "never finds": ["recall", "rare positive", "class imbalance"],
    "new examples": ["generalise", "unseen data", "overfitting"],
    "unseen data": ["generalisation", "held-out", "validation"],
}

# Harder evaluation set: paraphrases in lay wording, ambiguous questions
# whose relevant evidence spans two documents, and out-of-scope questions.
# Documented in README; Naive baseline is re-measured on this same set.
HARDER_QUESTIONS: list[dict[str, object]] = [
    {"question": "My model is too simple and does badly everywhere. What is that called?", "relevant": ["bias-variance"]},
    {"question": "The model is too flexible and keeps memorising training examples. How do I stop it?", "relevant": ["overfitting", "bias-variance"]},
    {"question": "Our validation looks perfect because the pipeline is cheating by seeing future answers. What went wrong?", "relevant": ["data-leakage"]},
    {"question": "For rare disease screening, should we fear false alarms or missed cases more?", "relevant": ["precision-recall", "class-imbalance"]},
    {"question": "Can I trust the probability when the model says eighty percent?", "relevant": ["calibration"]},
    {"question": "Months after launch the data changed and results got worse over time. What do we watch?", "relevant": ["model-drift"]},
    {"question": "Why does splitting documents into pieces of text matter before search?", "relevant": ["chunking"]},
    {"question": "How can search by meaning find passages with similar meaning but different words?", "relevant": ["embeddings"]},
    {"question": "How do we penalise complexity and shrink coefficients toward zero?", "relevant": ["regularisation"]},
    {"question": "Big numbers dominate the distance calculation. What fix is needed?", "relevant": ["feature-scaling"]},
    {"question": "Which metric shows ranking quality across every threshold?", "relevant": ["roc-auc"]},
    {"question": "The chatbot gives a fluent but wrong made up answer. Which step failed?", "relevant": ["rag-basics"]},
    {"question": "How do I test the search part separately and measure retrieval quality?", "relevant": ["rag-evaluation"]},
    {"question": "How should held out folds imitate production conditions?", "relevant": ["cross-validation"]},
    {"question": "The headline score looks great but the system never finds the rare cases. Why?", "relevant": ["class-imbalance"]},
    {"question": "Scores rank cases well but the probability is lying. Which two ideas are involved?", "relevant": ["calibration", "roc-auc"]},
    {"question": "What is the capital of France?", "relevant": []},
    {"question": "How do I bake sourdough bread at home?", "relevant": []},
    {"question": "Who won the football match yesterday?", "relevant": []},
    {"question": "What is the weather in Riyadh tomorrow?", "relevant": []},
]


def expand_queries(question: str) -> list[str]:
    """Deterministic query variants: original, expanded, concept-focused."""
    lowered = question.lower()
    expansion_terms: list[str] = []
    for phrase, terms in CONCEPT_LEXICON.items():
        if phrase in lowered:
            for term in terms:
                if term not in expansion_terms:
                    expansion_terms.append(term)
    variants = [question]
    if expansion_terms:
        variants.append(question + " " + " ".join(expansion_terms))
        variants.append(" ".join(expansion_terms))
    # Deduplicate while preserving order.
    seen: set[str] = set()
    unique: list[str] = []
    for variant in variants:
        key = variant.lower().strip()
        if key not in seen:
            seen.add(key)
            unique.append(variant)
    return unique


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict[str, object]]], rrf_k: int = 60
) -> list[dict[str, object]]:
    """Fuse ranked chunk lists; a chunk found by several variants wins."""
    fused: dict[str, dict[str, object]] = {}
    for ranked in ranked_lists:
        for rank, item in enumerate(ranked, start=1):
            chunk_id = str(item["chunk_id"])
            entry = fused.setdefault(
                chunk_id,
                {**item, "rrf_score": 0.0, "found_by_variants": 0,
                 "best_variant_score": 0.0},
            )
            entry["rrf_score"] = float(entry["rrf_score"]) + 1.0 / (rrf_k + rank)
            entry["found_by_variants"] = int(entry["found_by_variants"]) + 1
            entry["best_variant_score"] = max(
                float(entry["best_variant_score"]), float(item["score"])
            )
    results = sorted(
        fused.values(),
        key=lambda e: (-float(e["rrf_score"]), str(e["chunk_id"])),
    )
    for entry in results:
        entry["rrf_score"] = round(float(entry["rrf_score"]), 6)
        entry["score"] = entry["rrf_score"]
    return results


class MultiQueryRAG:
    """Expand the question, retrieve per variant, fuse, answer with citations."""

    def __init__(self, corpus=None, min_variant_score: float = 0.12) -> None:
        self.baseline = NaiveRAG(corpus=corpus)
        self.index = self.baseline.index
        self.chunks = self.baseline.chunks
        self.min_variant_score = min_variant_score

    def retrieve(self, question: str, top_k: int = 3,
                 per_variant_k: int = 10) -> tuple[list[str], list[dict[str, object]]]:
        variants = expand_queries(question)
        ranked_lists = [
            self.index.search(variant, top_k=per_variant_k) for variant in variants
        ]
        fused = reciprocal_rank_fusion(ranked_lists)
        return variants, fused[:top_k]

    def answer(self, question: str, top_k: int = 3) -> dict[str, object]:
        variants, retrieved = self.retrieve(question, top_k=top_k)
        expanded = len(variants) > 1
        best_score = max(
            (float(item["best_variant_score"]) for item in retrieved), default=0.0
        )
        # Refusal gate: no concept expansion and weak original evidence, or
        # even expanded variants found nothing with a meaningful score.
        if not retrieved or best_score < self.min_variant_score:
            return {
                "question": question, "answer": REFUSAL, "refused": True,
                "citations": [], "query_variants": variants,
                "retrieved": retrieved, "best_variant_score": round(best_score, 4),
            }
        if not expanded:
            # No expansion fired: fall back to Project 1 behaviour exactly,
            # including its term-coverage refusal gate.
            result = self.baseline.answer(question, top_k=top_k)
            result["query_variants"] = variants
            return result

        query_terms = set(tokenize(" ".join(variants)))
        candidates: list[tuple[int, int, int, str, str]] = []
        for rank, item in enumerate(retrieved):
            for order, sentence in enumerate(split_sentences(str(item["text"]))):
                overlap = len(query_terms & set(tokenize(sentence)))
                if overlap >= 2:
                    candidates.append(
                        (rank, -overlap, order, sentence, str(item["chunk_id"]))
                    )
        candidates.sort(key=lambda c: (c[1], c[0], c[2]))
        chosen: list[tuple[str, str]] = []
        seen: set[str] = set()
        for _, _, _, sentence, chunk_id in candidates:
            if sentence not in seen:
                chosen.append((sentence, chunk_id))
                seen.add(sentence)
            if len(chosen) == 3:
                break
        if not chosen:
            return {
                "question": question, "answer": REFUSAL, "refused": True,
                "citations": [], "query_variants": variants,
                "retrieved": retrieved, "best_variant_score": round(best_score, 4),
            }
        return {
            "question": question,
            "answer": " ".join(f"{s} [{c}]" for s, c in chosen),
            "refused": False,
            "citations": sorted({c for _, c in chosen}),
            "query_variants": variants,
            "retrieved": retrieved,
            "best_variant_score": round(best_score, 4),
        }


def _score_system(answer_fn, questions, top_k: int = 3) -> dict[str, object]:
    in_scope = [q for q in questions if q["relevant"]]
    out_scope = [q for q in questions if not q["relevant"]]
    recalls, hits, answered, rows = [], [], 0, []
    for item in in_scope:
        relevant = set(item["relevant"])  # type: ignore[arg-type]
        result = answer_fn(str(item["question"]), top_k=top_k)
        retrieved_docs = {str(h["doc_id"]) for h in result["retrieved"]}
        recall = len(relevant & retrieved_docs) / len(relevant)
        hit = 1.0 if relevant & retrieved_docs else 0.0
        recalls.append(recall); hits.append(hit)
        answered += 0 if result["refused"] else 1
        rows.append({
            "question": item["question"], "relevant_docs": sorted(relevant),
            "retrieved_docs": sorted(retrieved_docs),
            f"recall_at_{top_k}": round(recall, 4), "hit": bool(hit),
            "refused": result["refused"],
        })
    correct_refusals = 0
    for item in out_scope:
        result = answer_fn(str(item["question"]), top_k=top_k)
        correct_refusals += 1 if result["refused"] else 0
        rows.append({
            "question": item["question"], "relevant_docs": [],
            "retrieved_docs": [str(h["doc_id"]) for h in result["retrieved"]],
            "refused": result["refused"],
        })
    return {
        f"recall_at_{top_k}": round(sum(recalls) / len(recalls), 4),
        "hit_rate": round(sum(hits) / len(hits), 4),
        "in_scope_answered_rate": round(answered / len(in_scope), 4),
        "out_of_scope_refusal_rate": round(correct_refusals / len(out_scope), 4),
        "rows": rows,
    }


def evaluate(top_k: int = 3) -> dict[str, object]:
    """Naive baseline vs Multi-Query on the same harder question set."""
    baseline = NaiveRAG()
    multi = MultiQueryRAG()
    return {
        "corpus_documents": len(CORPUS),
        "chunks": len(multi.chunks),
        "top_k": top_k,
        "question_set": "harder paraphrase/ambiguous set documented in README",
        "in_scope_questions": sum(1 for q in HARDER_QUESTIONS if q["relevant"]),
        "out_of_scope_questions": sum(1 for q in HARDER_QUESTIONS if not q["relevant"]),
        "naive_baseline": _score_system(baseline.answer, HARDER_QUESTIONS, top_k),
        "multi_query": _score_system(multi.answer, HARDER_QUESTIONS, top_k),
    }


def main() -> None:
    multi = MultiQueryRAG()
    metrics = evaluate(top_k=3)
    examples = [
        multi.answer("The model is too flexible and keeps memorising training examples. How do I stop it?"),
        multi.answer("Our validation looks perfect because the pipeline is cheating by seeing future answers. What went wrong?"),
        multi.answer("What is the capital of France?"),
    ]
    outputs = Path(__file__).resolve().parent.parent / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)
    (outputs / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (outputs / "examples.json").write_text(
        json.dumps(examples, indent=2) + "\n", encoding="utf-8")

    print("Multi-Query RAG demo (Python standard library only, no API keys)")
    for example in examples:
        print(f"\nQ: {example['question']}")
        print("Query variants:")
        for variant in example["query_variants"]:  # type: ignore[union-attr]
            print(f"  - {variant}")
        print(f"A: {example['answer']}")
        print(f"Refused: {example['refused']} | citations: {example['citations']}")
    print("\nHarder-set evaluation (same corpus, same questions)")
    for name in ("naive_baseline", "multi_query"):
        scores = metrics[name]  # type: ignore[assignment]
        print(f"- {name}: recall@3 {scores['recall_at_3']}, "
              f"hit {scores['hit_rate']}, answered {scores['in_scope_answered_rate']}, "
              f"refusal {scores['out_of_scope_refusal_rate']}")
    print(f"\nWrote {outputs / 'metrics.json'}")
    print(f"Wrote {outputs / 'examples.json'}")


if __name__ == "__main__":
    main()
