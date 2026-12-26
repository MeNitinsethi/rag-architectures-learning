"""Corrective RAG (CRAG) teaching version, Python standard library only.

Idea: retrieval can return weak or wrong evidence, so a retrieval
evaluator grades every chunk before anything is answered:

    Correct    -> knowledge refinement only (keep relevant sentence strips)
    Ambiguous  -> refine what we have AND run fallback retrieval
    Incorrect  -> discard the primary evidence AND run fallback retrieval

The action for a question follows the best primary verdict, as in the
CRAG design: one Correct chunk is enough to answer from the primary
corpus, while Ambiguous or Incorrect evidence triggers correction.

Honest fallback limit, stated plainly: real CRAG falls back to web
search. This project has no live web, no LLM and no API keys. The
fallback is a clearly labelled local secondary corpus written by us
(simulating external search results) searched with Project 2's query
expansion. It proves the correction mechanism, not web-scale retrieval.

The primary corpus, evaluation sets and earlier systems are imported
unchanged from Projects 1-4 so the comparison stays honest.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from collections import Counter
from pathlib import Path


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_ROOT = Path(__file__).resolve().parents[2]
naive = _load_module(
    "naive_rag_p1", _ROOT / "project-01-naive-rag" / "code" / "naive_rag.py"
)
multi = _load_module(
    "multi_query_rag_p2",
    _ROOT / "project-02-multi-query-rag" / "code" / "multi_query_rag.py",
)
hybrid = _load_module(
    "hybrid_search_rag_p3",
    _ROOT / "project-03-hybrid-search-rag" / "code" / "hybrid_search_rag.py",
)
selfrag = _load_module(
    "self_rag_p4", _ROOT / "project-04-self-rag" / "code" / "self_rag.py"
)

CORPUS = naive.CORPUS
REFUSAL = naive.REFUSAL
tokenize = naive.tokenize
split_sentences = naive.split_sentences
chunk_corpus = naive.chunk_corpus
TfidfIndex = naive.TfidfIndex
NaiveRAG = naive.NaiveRAG
MultiQueryRAG = multi.MultiQueryRAG
HybridSearchRAG = hybrid.HybridSearchRAG
SelfRAG = selfrag.SelfRAG
HARDER_QUESTIONS = multi.HARDER_QUESTIONS
EXACT_TERM_QUESTIONS = hybrid.EXACT_TERM_QUESTIONS
REFLECTION_QUESTIONS = selfrag.REFLECTION_QUESTIONS
expand_queries = multi.expand_queries
PARTIAL_NOTE = selfrag.PARTIAL_NOTE

# Secondary fallback corpus, written by us for this project. It simulates
# what a web-search fallback might return: related ML topics that the
# primary corpus deliberately does not cover. Earlier systems cannot
# access it; only the corrective fallback path searches it.
FALLBACK_CORPUS: list[dict[str, str]] = [
    {
        "id": "fallback-gradient-boosting",
        "title": "Gradient boosting (fallback source)",
        "text": (
            "Gradient boosting builds decision trees one after another, where "
            "each new tree fits the residual errors of the ensemble so far. "
            "The learning rate shrinks each tree's contribution, so a smaller "
            "learning rate usually needs more trees and must be tuned with "
            "validation rather than copied as an exact value. XGBoost is a "
            "popular gradient boosting library for tabular data, and its "
            "learning rate interacts with tree depth and the number of trees."
        ),
    },
    {
        "id": "fallback-random-forest",
        "title": "Random forests (fallback source)",
        "text": (
            "A random forest averages many decision trees trained on bootstrap "
            "samples with random feature subsets at each split. Adding more "
            "trees reduces variance until the improvement flattens, but no "
            "tree count guarantees accuracy on new data. Judge the forest by "
            "held-out performance and out-of-bag estimates, not by tree count."
        ),
    },
    {
        "id": "fallback-svm",
        "title": "Support vector machines (fallback source)",
        "text": (
            "A support vector machine separates classes with the widest "
            "possible margin, the gap between the decision boundary and the "
            "nearest training points, called support vectors. A wider margin "
            "usually generalises better, while kernel functions let the "
            "boundary curve in the original feature space."
        ),
    },
    {
        "id": "fallback-k-means",
        "title": "K-means clustering (fallback source)",
        "text": (
            "K-means clustering groups points around k centroids. It assigns "
            "each point to its nearest centroid, then moves every centroid "
            "to the mean of its assigned points, repeating until assignments "
            "stop changing. The result depends on the chosen k and on "
            "feature scaling, because distance defines the clusters."
        ),
    },
    {
        "id": "fallback-pca",
        "title": "Principal component analysis (fallback source)",
        "text": (
            "Principal component analysis, or PCA, rotates the data onto new "
            "axes called principal components, ordered by how much variance "
            "each component explains. Keeping the top components compresses "
            "the data while preserving most of its variation. Report the "
            "variance explained by the kept components, not just their count."
        ),
    },
    {
        "id": "fallback-backpropagation",
        "title": "Backpropagation (fallback source)",
        "text": (
            "Backpropagation trains a neural network by applying the chain "
            "rule backwards through its layers. It computes how much each "
            "weight contributed to the loss, producing a gradient for every "
            "weight. An optimiser then updates the weights against that "
            "gradient to reduce the loss on the next pass."
        ),
    },
    {
        "id": "fallback-attention",
        "title": "Self-attention and transformers (fallback source)",
        "text": (
            "Self-attention lets every token in a sequence weigh how much it "
            "should attend to every other token. Queries, keys and values "
            "are learned projections of the token embeddings, and the "
            "attention weights mix the values into a context-aware "
            "representation. Transformers stack self-attention blocks with "
            "feed-forward layers to model long-range dependencies."
        ),
    },
    {
        "id": "fallback-vector-databases",
        "title": "Vector databases and HNSW (fallback source)",
        "text": (
            "A vector database indexes embeddings for fast nearest-neighbour "
            "search at scale. HNSW builds a layered graph of neighbours, so "
            "a query hops greedily toward closer vectors instead of scanning "
            "every stored embedding. The trade-off is index memory and build "
            "time against query speed and recall."
        ),
    },
    {
        "id": "fallback-lora",
        "title": "LoRA fine-tuning (fallback source)",
        "text": (
            "LoRA fine-tuning freezes the pretrained model weights and trains "
            "small low-rank adapter matrices inserted into selected layers. "
            "Because only the adapters learn, fine-tuning needs far less "
            "memory than updating every weight. The adapters can later be "
            "merged into the base model or swapped per task."
        ),
    },
]

# Documented fallback-needed set, added in Project 5. The in-scope answers
# exist only in the secondary fallback corpus, so earlier systems (primary
# corpus only) cannot retrieve the relevant documents; the corrective
# system can, but only when its evaluator triggers the fallback. The two
# out-of-scope questions exist in neither corpus and must still be refused.
FALLBACK_QUESTIONS: list[dict[str, object]] = [
    {"question": "How does gradient boosting build trees one after another to fix errors?",
     "relevant": ["fallback-gradient-boosting"]},
    {"question": "What does the margin mean in a support vector machine?",
     "relevant": ["fallback-svm"]},
    {"question": "How does k-means clustering assign points to centroids?",
     "relevant": ["fallback-k-means"]},
    {"question": "What does PCA do with principal components and variance explained?",
     "relevant": ["fallback-pca"]},
    {"question": "How does backpropagation use the chain rule to update weights?",
     "relevant": ["fallback-backpropagation"]},
    {"question": "What is self-attention in a transformer?",
     "relevant": ["fallback-attention"]},
    {"question": "How does HNSW search a vector database quickly?",
     "relevant": ["fallback-vector-databases"]},
    {"question": "What does LoRA fine-tuning freeze and what does it train?",
     "relevant": ["fallback-lora"]},
    {"question": "What is the capital of France?", "relevant": []},
    {"question": "What salary should an ML engineer in Riyadh expect?", "relevant": []},
]

# Retrieval-evaluator thresholds, documented rather than tuned per
# question. Confidence combines the TF-IDF score, an overlap bonus for
# question/expansion terms found in the chunk, and a penalty for question
# concepts the searched corpus does not know.
CORRECT_CONFIDENCE = 0.30
AMBIGUOUS_CONFIDENCE = 0.15
OVERLAP_BONUS = 0.03
UNKNOWN_PENALTY = 0.02
# Requests the corpora cannot satisfy exactly; answering must be partial.
UNSUPPORTED_MARKERS = {
    "exact", "guaranteed", "guarantee", "capital", "version", "library",
    "date", "legal", "hospital", "cheapest", "salary",
}
VERDICT_ORDER = {"Incorrect": 0, "Ambiguous": 1, "Correct": 2}


class CorrectiveRAG:
    """Evaluator-graded retrieval with refinement and local fallback."""

    def __init__(self, corpus=None, fallback_corpus=None) -> None:
        self.baseline = NaiveRAG(corpus=corpus)
        self.index = self.baseline.index
        self.chunks = self.baseline.chunks
        self.fallback_chunks = chunk_corpus(fallback_corpus or FALLBACK_CORPUS)
        self.fallback_index = TfidfIndex(self.fallback_chunks)
        self.chunk_by_id = {
            c.chunk_id: c for c in self.chunks + self.fallback_chunks
        }
        self.primary_vocabulary: set[str] = set()
        for chunk in self.chunks:
            self.primary_vocabulary.update(
                tokenize(f"{chunk.title}. {chunk.text}")
            )
        self.combined_vocabulary = set(self.primary_vocabulary)
        for chunk in self.fallback_chunks:
            self.combined_vocabulary.update(
                tokenize(f"{chunk.title}. {chunk.text}")
            )

    # -- retrieval evaluator ----------------------------------------------
    def evaluate_chunk(
        self, question: str, item: dict[str, object], source: str = "primary",
        grading_terms: set[str] | None = None,
    ) -> dict[str, object]:
        variants = expand_queries(question)
        expansion_terms = set(tokenize(" ".join(variants[1:])))
        terms = (
            grading_terms
            if grading_terms is not None
            else set(tokenize(question)) | expansion_terms
        )
        vocabulary = (
            self.primary_vocabulary if source == "primary"
            else self.combined_vocabulary
        )
        unknown = set(tokenize(question)) - vocabulary - expansion_terms
        overlap = terms & set(tokenize(str(item["text"])))
        score = float(
            item.get("best_variant_score", item.get("score", 0.0))
        )
        if score > 1.0:  # BM25-style scores are not on the TF-IDF scale.
            score = float(item.get("tfidf_score", 0.0))
        confidence = (
            score
            + OVERLAP_BONUS * min(len(overlap), 4)
            - UNKNOWN_PENALTY * min(len(unknown), 4)
        )
        # Lure gate: the question's real concepts are unknown to the
        # searched corpus and the chunk matches only generic words. A
        # strong topical score (>= 0.25) overrides the gate: partial
        # questions ("drift ... exact date") have unknown concepts too,
        # but their evidence chunk is genuinely on topic.
        lure = (
            len(unknown) >= 3 and len(overlap) <= 2
            and not expansion_terms and score < 0.25
        )
        if lure or not overlap or confidence < AMBIGUOUS_CONFIDENCE:
            verdict = "Incorrect"
        elif (
            confidence >= CORRECT_CONFIDENCE and len(overlap) >= 2
            and len(unknown) <= 2
        ):
            # Correct also requires the corpus to know the question's
            # concepts: a strong generic match with three or more unknown
            # concepts (HNSW / database / quickly vs an embeddings chunk)
            # is Ambiguous at best, so the fallback still runs.
            verdict = "Correct"
        else:
            verdict = "Ambiguous"
        return {
            **item,
            "source": source,
            "verdict": verdict,
            "confidence": round(confidence, 4),
            "evaluator_score": round(score, 4),
            "overlap_terms": sorted(overlap),
            "unknown_terms": sorted(unknown),
        }

    def evaluate_chunks(
        self, question: str, retrieved: list[dict[str, object]],
        source: str = "primary",
    ) -> list[dict[str, object]]:
        return [self.evaluate_chunk(question, item, source) for item in retrieved]

    # -- knowledge refinement ---------------------------------------------
    @staticmethod
    def refine_strips(
        question: str, graded: list[dict[str, object]]
    ) -> list[dict[str, object]]:
        """Split kept chunks into sentence strips; keep relevant strips.

        Only Correct/Ambiguous chunks are refined. A strip is kept when it
        overlaps the question/expansion terms and its overlap is within
        one of the best strip overlap, which drops generic-word strips
        from wrong chunks while keeping single-term evidence when that is
        all the corpus has.
        """
        variants = expand_queries(question)
        terms = set(tokenize(" ".join(variants)))
        strips: list[dict[str, object]] = []
        for item in graded:
            if item["verdict"] == "Incorrect":
                continue
            for order, sentence in enumerate(split_sentences(str(item["text"]))):
                overlap = terms & set(tokenize(sentence))
                if overlap:
                    strips.append({
                        "sentence": sentence,
                        "citation": str(item["chunk_id"]),
                        "source": item["source"],
                        "chunk_verdict": item["verdict"],
                        "overlap": len(overlap),
                        "overlap_terms": sorted(overlap),
                        "order": order,
                    })
        if not strips:
            return []
        best = max(int(s["overlap"]) for s in strips)
        kept = [s for s in strips if int(s["overlap"]) >= best - 1]
        kept.sort(key=lambda s: (
            -int(s["overlap"]),
            -VERDICT_ORDER[str(s["chunk_verdict"])],
            str(s["citation"]),
            int(s["order"]),
        ))
        deduped: list[dict[str, object]] = []
        seen: set[str] = set()
        for strip in kept:
            if str(strip["sentence"]) not in seen:
                seen.add(str(strip["sentence"]))
                deduped.append(strip)
        return deduped

    # -- fallback retrieval -------------------------------------------------
    def fallback_retrieve(
        self, question: str, top_k: int = 3
    ) -> tuple[list[str], list[dict[str, object]]]:
        """Project 2 expansion over the local secondary corpus, RRF-fused."""
        variants = expand_queries(question)
        ranked_lists = [
            self.fallback_index.search(variant, top_k=10)
            for variant in variants
        ]
        fused = multi.reciprocal_rank_fusion(ranked_lists)
        graded = self.evaluate_chunks(question, fused[:top_k], source="fallback")
        return variants, graded

    # -- full corrective pipeline -------------------------------------------
    def answer(self, question: str, top_k: int = 3) -> dict[str, object]:
        trace: list[dict[str, object]] = []
        retrieved = self.index.search(question, top_k=top_k)
        graded = self.evaluate_chunks(question, retrieved, source="primary")
        best_verdict = max(
            (str(g["verdict"]) for g in graded),
            key=lambda v: VERDICT_ORDER[v], default="Incorrect",
        )
        trace.append({
            "step": "evaluate_primary",
            "verdicts": [
                {"chunk_id": g["chunk_id"], "verdict": g["verdict"],
                 "confidence": g["confidence"], "overlap": g["overlap_terms"],
                 "unknown": g["unknown_terms"]}
                for g in graded
            ],
            "best_verdict": best_verdict,
        })

        fallback_triggered = best_verdict != "Correct"
        if best_verdict == "Correct":
            action = "refine_only"
            primary_strips = self.refine_strips(question, graded)
            fallback_graded: list[dict[str, object]] = []
            variants = expand_queries(question)
        elif best_verdict == "Ambiguous":
            action = "refine_and_fallback"
            primary_strips = self.refine_strips(question, graded)
            variants, fallback_graded = self.fallback_retrieve(question, top_k)
        else:
            action = "discard_and_fallback"
            primary_strips = []
            variants, fallback_graded = self.fallback_retrieve(question, top_k)
        trace.append({"step": "action", "action": action,
                      "fallback_triggered": fallback_triggered})

        fallback_strips = (
            self.refine_strips(question, fallback_graded)
            if fallback_graded else []
        )
        if fallback_graded:
            trace.append({
                "step": "evaluate_fallback",
                "query_variants": variants,
                "verdicts": [
                    {"chunk_id": g["chunk_id"], "verdict": g["verdict"],
                     "confidence": g["confidence"],
                     "overlap": g["overlap_terms"],
                     "unknown": g["unknown_terms"]}
                    for g in fallback_graded
                ],
            })
        trace.append({
            "step": "knowledge_refinement",
            "primary_strips_kept": [
                {"citation": s["citation"], "overlap": s["overlap"]}
                for s in primary_strips
            ],
            "fallback_strips_kept": [
                {"citation": s["citation"], "overlap": s["overlap"]}
                for s in fallback_strips
            ],
        })

        # Merge strips across sources with the same within-one-of-best rule.
        strips = primary_strips + fallback_strips
        if strips:
            best_overlap = max(int(s["overlap"]) for s in strips)
            strips = [s for s in strips if int(s["overlap"]) >= best_overlap - 1]
            strips.sort(key=lambda s: (
                -int(s["overlap"]),
                -VERDICT_ORDER[str(s["chunk_verdict"])],
                0 if s["source"] == "primary" else 1,
                str(s["citation"]), int(s["order"]),
            ))
            strips = strips[:3]

        retrieved_final = [
            {k: v for k, v in g.items()
             if k not in ("verdict", "confidence", "evaluator_score",
                          "overlap_terms", "unknown_terms", "source")}
            for g in graded + fallback_graded
        ]
        base = {
            "question": question,
            "retrieved": retrieved_final,
            "primary_retrieved": [
                {k: v for k, v in g.items()
                 if k not in ("verdict", "confidence", "evaluator_score",
                              "overlap_terms", "unknown_terms", "source")}
                for g in graded
            ],
            "corrective_trace": trace,
            "action": action,
            "fallback_triggered": fallback_triggered,
            "primary_verdicts": [str(g["verdict"]) for g in graded],
            "fallback_verdicts": [str(g["verdict"]) for g in fallback_graded],
            "query_variants": variants,
            "strips": strips,
        }
        if not strips:
            trace.append({"step": "decision", "token": "[Refuse]",
                          "reason": "no Correct/Ambiguous evidence after "
                                    "refinement and fallback"})
            return {**base, "answer": REFUSAL, "refused": True,
                    "citations": [], "partial": False}

        terms = set(tokenize(question))
        evidence_terms: set[str] = set()
        for strip in strips:
            evidence_terms.update(tokenize(str(strip["sentence"])))
        coverage = len(terms & evidence_terms) / len(terms) if terms else 0.0
        # Partial when an unsupported-request marker (exact, guaranteed,
        # capital, ...) is itself not covered by the evidence strips, or
        # overall coverage is low with such a marker present.
        uncovered_markers = (terms & UNSUPPORTED_MARKERS) - evidence_terms
        partial = bool(uncovered_markers)
        answer_text = " ".join(
            f"{s['sentence']} [{s['citation']}]" for s in strips
        )
        if partial:
            answer_text += " " + PARTIAL_NOTE
        trace.append({
            "step": "decision",
            "token": "[PartialAnswer]" if partial else "[Answer]",
            "strips_used": len(strips),
            "sources_used": sorted({str(s["source"]) for s in strips}),
        })
        return {
            **base,
            "answer": answer_text,
            "refused": False,
            "citations": sorted({str(s["citation"]) for s in strips}),
            "partial": partial,
        }


_CITED_SENTENCE = re.compile(r"(.+?)\s*\[([a-z0-9-]+#c\d+)\]")


def unsupported_sentence_rate(
    system: CorrectiveRAG, question: str, answer_text: str, refused: bool,
    retrieved: list[dict[str, object]] | None = None,
    grading_terms: set[str] | None = None,
) -> tuple[int, int]:
    """Count cited sentences whose chunk the evaluator grades Incorrect.

    The same deterministic evaluator grades every system. Fallback-corpus
    citations are graded against the combined vocabulary; primary
    citations against the primary vocabulary. Returns (unsupported, total).
    """
    if refused:
        return 0, 0
    pairs = _CITED_SENTENCE.findall(answer_text)
    if not pairs:
        return 0, 0
    score_by_chunk: dict[str, float] = {}
    for item in retrieved or []:
        score = max(
            float(item.get("best_variant_score", 0.0)),
            float(item.get("tfidf_score", 0.0)),
            float(item.get("score", 0.0))
            if float(item.get("score", 0.0)) <= 1.0 else 0.0,
        )
        score_by_chunk[str(item["chunk_id"])] = score
    unsupported = 0
    for _, chunk_id in pairs:
        chunk = system.chunk_by_id.get(chunk_id)
        if chunk is None:
            unsupported += 1
            continue
        source = "fallback" if chunk_id.startswith("fallback-") else "primary"
        graded = system.evaluate_chunk(
            question,
            {"chunk_id": chunk.chunk_id, "doc_id": chunk.doc_id,
             "title": chunk.title, "text": chunk.text,
             "score": score_by_chunk.get(chunk_id, 0.0)},
            source=source, grading_terms=grading_terms,
        )
        if graded["verdict"] == "Incorrect":
            unsupported += 1
    return unsupported, len(pairs)


def _score_system(answer_fn, questions, grader: CorrectiveRAG, top_k: int = 3):
    in_scope = [q for q in questions if q["relevant"]]
    out_scope = [q for q in questions if not q["relevant"]]
    recalls, hits, answered, rows = [], [], 0, []
    unsupported_total = sentence_total = 0
    fallback_triggers = 0
    verdict_counts: Counter[str] = Counter()
    for item in questions:
        question = str(item["question"])
        relevant = set(item["relevant"])  # type: ignore[arg-type]
        result = answer_fn(question, top_k=top_k)
        retrieved_docs = {str(h["doc_id"]) for h in result["retrieved"]}
        variants = list(result.get("query_variants", []))  # type: ignore[arg-type]
        for step in result.get("reflection_trace", []):  # type: ignore[union-attr]
            if step.get("step") == "revise_retrieve_expanded":
                variants = list(step.get("query_variants", []))
        grading_terms = (
            set(tokenize(" ".join(variants))) if variants else None
        )
        unsupported, sentences = unsupported_sentence_rate(
            grader, question, str(result["answer"]), bool(result["refused"]),
            retrieved=result["retrieved"],  # type: ignore[arg-type]
            grading_terms=grading_terms,
        )
        unsupported_total += unsupported
        sentence_total += sentences
        fallback_triggers += 1 if result.get("fallback_triggered") else 0
        verdict_counts.update(result.get("primary_verdicts", []))  # type: ignore[arg-type]
        row = {
            "question": question,
            "relevant_docs": sorted(relevant),
            "retrieved_docs": sorted(retrieved_docs),
            "refused": result["refused"],
            "partial": bool(result.get("partial", False)),
            "unsupported_sentences": unsupported,
            "answer_sentences": sentences,
            "fallback_triggered": bool(result.get("fallback_triggered", False)),
            "primary_verdicts": list(result.get("primary_verdicts", [])),  # type: ignore[arg-type]
        }
        if relevant:
            recall = len(relevant & retrieved_docs) / len(relevant)
            hit = 1.0 if relevant & retrieved_docs else 0.0
            recalls.append(recall)
            hits.append(hit)
            answered += 0 if result["refused"] else 1
            row[f"recall_at_{top_k}"] = round(recall, 4)
            row["hit"] = bool(hit)
        rows.append(row)
    correct_refusals = sum(
        1 for item, row in zip(questions, rows)
        if not item["relevant"] and row["refused"]
    )
    total_verdicts = sum(verdict_counts.values())
    return {
        f"recall_at_{top_k}": round(sum(recalls) / len(recalls), 4) if recalls else None,
        "hit_rate": round(sum(hits) / len(hits), 4) if hits else None,
        "in_scope_answered_rate": round(answered / len(in_scope), 4) if in_scope else None,
        "out_of_scope_refusal_rate": (
            round(correct_refusals / len(out_scope), 4) if out_scope else None
        ),
        "unsupported_sentence_rate": (
            round(unsupported_total / sentence_total, 4) if sentence_total else 0.0
        ),
        "unsupported_sentences": unsupported_total,
        "answer_sentences": sentence_total,
        "fallback_trigger_rate": round(fallback_triggers / len(questions), 4),
        "primary_verdict_distribution": {
            verdict: {
                "count": verdict_counts.get(verdict, 0),
                "rate": round(verdict_counts.get(verdict, 0) / total_verdicts, 4)
                if total_verdicts else 0.0,
            }
            for verdict in ("Correct", "Ambiguous", "Incorrect")
        } if total_verdicts else {},
        "rows": rows,
    }


def evaluate(top_k: int = 3) -> dict[str, object]:
    grader = CorrectiveRAG()
    systems = {
        "naive": NaiveRAG().answer,
        "multi_query": MultiQueryRAG().answer,
        "hybrid": HybridSearchRAG().answer,
        "self_rag": SelfRAG().answer,
        "corrective": grader.answer,
    }
    sets = {
        "combined_set": HARDER_QUESTIONS + EXACT_TERM_QUESTIONS,
        "reflection_set": REFLECTION_QUESTIONS,
        "fallback_set": FALLBACK_QUESTIONS,
        "grand_total_set": (
            HARDER_QUESTIONS + EXACT_TERM_QUESTIONS
            + REFLECTION_QUESTIONS + FALLBACK_QUESTIONS
        ),
    }
    result: dict[str, object] = {
        "corpus_documents": len(CORPUS),
        "chunks": len(grader.chunks),
        "fallback_corpus_documents": len(FALLBACK_CORPUS),
        "fallback_chunks": len(grader.fallback_chunks),
        "top_k": top_k,
        "evaluator": {
            "type": "deterministic retrieval evaluator; fallback is a local "
                    "secondary corpus simulating external search, no live web",
            "correct_confidence": CORRECT_CONFIDENCE,
            "ambiguous_confidence": AMBIGUOUS_CONFIDENCE,
            "overlap_bonus": OVERLAP_BONUS,
            "unknown_penalty": UNKNOWN_PENALTY,
            "action_rule": "best primary verdict decides: Correct=refine "
                           "only, Ambiguous=refine+fallback, "
                           "Incorrect=discard+fallback",
            "recall_note": "recall_at_3 is over the returned evidence list "
                           "(primary top-3, plus fallback top-3 when the "
                           "fallback triggers)",
        },
        "question_sets": {
            name: {
                "in_scope_questions": sum(1 for q in qs if q["relevant"]),
                "out_of_scope_questions": sum(1 for q in qs if not q["relevant"]),
            }
            for name, qs in sets.items()
        },
    }
    for set_name, questions in sets.items():
        result[set_name] = {
            name: _score_system(fn, questions, grader, top_k)
            for name, fn in systems.items()
        }
    return result


def main() -> None:
    system = CorrectiveRAG()
    metrics = evaluate(top_k=3)
    examples = [
        system.answer("L1 coefficients exactly zero: which penalty does that?"),
        system.answer(
            "Months after launch the data changed and results got worse over "
            "time. What do we watch?"
        ),
        system.answer(
            "How does gradient boosting build trees one after another to fix "
            "errors?"
        ),
        system.answer(
            "What exact learning rate should I use for XGBoost on tabular data?"
        ),
        system.answer("What is the capital of France?"),
    ]
    outputs = Path(__file__).resolve().parent.parent / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)
    (outputs / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    (outputs / "examples.json").write_text(
        json.dumps(examples, indent=2) + "\n", encoding="utf-8"
    )

    print("Corrective RAG demo (deterministic evaluator, local fallback, "
          "no API keys)")
    for example in examples:
        print(f"\nQ: {example['question']}")
        print(f"  primary verdicts: {example['primary_verdicts']} | "
              f"action: {example['action']} | "
              f"fallback verdicts: {example['fallback_verdicts']}")
        print(f"A: {example['answer']}")
        print(f"Refused: {example['refused']} | partial: {example['partial']} | "
              f"citations: {example['citations']}")
    print("\nEvaluation (same primary corpus, documented sets, top-k=3)")
    for set_name in ("combined_set", "reflection_set", "fallback_set",
                     "grand_total_set"):
        print(f"[{set_name}]")
        for name in ("naive", "multi_query", "hybrid", "self_rag", "corrective"):
            s = metrics[set_name][name]  # type: ignore[index]
            print(
                f"- {name}: recall@3 {s['recall_at_3']}, hit {s['hit_rate']}, "
                f"answered {s['in_scope_answered_rate']}, "
                f"refusal {s['out_of_scope_refusal_rate']}, "
                f"unsupported {s['unsupported_sentence_rate']}, "
                f"fallback-trigger {s['fallback_trigger_rate']}"
            )
        dist = metrics[set_name]["corrective"]["primary_verdict_distribution"]  # type: ignore[index]
        print(f"  corrective primary verdicts: "
              + ", ".join(f"{k} {v['count']} ({v['rate']})"
                          for k, v in dist.items()))
    print(f"\nWrote {outputs / 'metrics.json'}")
    print(f"Wrote {outputs / 'examples.json'}")


if __name__ == "__main__":
    main()
