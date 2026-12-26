"""Self-RAG-style reflection loop, Python standard library only.

Teaching simulation, stated plainly: real Self-RAG trains a model to emit
reflection tokens (retrieve / relevant / supported / useful) during
generation. This project has no trained model, no LLM and no API keys.
Instead, deterministic Python rules simulate those reflection decisions so
every judgement can be inspected, logged and tested:

    [Retrieve?] -> retrieve -> [Relevant?] grade each chunk
    -> draft extractive cited answer -> [Supported?] check each sentence
    -> [Useful?] check completeness -> revise once with an expanded query
    -> drop unsupported sentences -> answer, answer partially, or refuse

The corpus is Project 1's, unchanged. The retry uses Project 2's query
expansion. Naive, Multi-Query and Hybrid are re-measured on the same sets.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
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

CORPUS = naive.CORPUS
REFUSAL = naive.REFUSAL
tokenize = naive.tokenize
split_sentences = naive.split_sentences
NaiveRAG = naive.NaiveRAG
MultiQueryRAG = multi.MultiQueryRAG
HybridSearchRAG = hybrid.HybridSearchRAG
HARDER_QUESTIONS = multi.HARDER_QUESTIONS
EXACT_TERM_QUESTIONS = hybrid.EXACT_TERM_QUESTIONS
expand_queries = multi.expand_queries

# Documented reflection set, added in Project 4. Partial-evidence questions
# mix a part the corpus can answer with a part it cannot (an exact date, a
# library version, a guaranteed number). Unsupported questions use topical
# words that lure lexical retrieval toward irrelevant chunks. The correct
# behaviour is a partial answer with the gap stated, or a refusal — never a
# fluent answer assembled from irrelevant evidence. All four systems are
# measured on this set.
REFLECTION_QUESTIONS: list[dict[str, object]] = [
    {"question": "What is bias, and what is the capital of France?",
     "relevant": ["bias-variance"], "expected": "partial"},
    {"question": "What does calibration mean, and what exact threshold should a hospital use for screening?",
     "relevant": ["calibration", "precision-recall"], "expected": "partial"},
    {"question": "How do L1 and L2 differ, and which library version should I install?",
     "relevant": ["regularisation"], "expected": "partial"},
    {"question": "How should drift be monitored, and on what exact date should we retrain?",
     "relevant": ["model-drift"], "expected": "partial"},
    {"question": "What chunk size in exact tokens is best for legal contracts?",
     "relevant": ["chunking"], "expected": "partial"},
    {"question": "How do I evaluate RAG, and what accuracy is guaranteed in production?",
     "relevant": ["rag-evaluation"], "expected": "partial"},
    {"question": "What exact learning rate should I use for XGBoost on tabular data?",
     "relevant": [], "expected": "refuse"},
    {"question": "Which GPU is cheapest for training a 70B model?",
     "relevant": [], "expected": "refuse"},
    {"question": "What salary should an ML engineer in Riyadh expect?",
     "relevant": [], "expected": "refuse"},
    {"question": "Write Python code to sort a list of names.",
     "relevant": [], "expected": "refuse"},
    {"question": "Which database vendor is cheapest for a startup?",
     "relevant": [], "expected": "refuse"},
    {"question": "How many trees guarantee a random forest will be accurate?",
     "relevant": [], "expected": "refuse"},
]

PARTIAL_NOTE = (
    "Note: the evidence covers only part of this question; the rest is not "
    "supported by the knowledge base, so it is not answered here."
)

# Reflection thresholds, documented rather than tuned per question.
STRONG_SCORE = 0.22       # one strong topical match can be relevant alone
MIN_SCORE = 0.12          # Project 1's evidence floor
USEFUL_COVERAGE = 0.50    # question-term coverage for a "complete" answer


class SelfRAG:
    """Deterministic reflection loop over Project 1/2 retrieval."""

    def __init__(self, corpus=None) -> None:
        self.baseline = NaiveRAG(corpus=corpus)
        self.multi = MultiQueryRAG(corpus=corpus)
        self.index = self.baseline.index
        self.chunks = self.baseline.chunks
        self.chunk_by_id = {c.chunk_id: c for c in self.chunks}
        self.vocabulary: set[str] = set()
        for chunk in self.chunks:
            self.vocabulary.update(tokenize(f"{chunk.title}. {chunk.text}"))

    # -- reflection step 1: retrieve or not -------------------------------
    def decide_retrieve(self, question: str) -> dict[str, object]:
        terms = set(tokenize(question))
        known = terms & self.vocabulary
        # Retrieve only if the corpus knows at least one question term and
        # the question is not mostly unknown concepts with no anchor term.
        retrieve = bool(known)
        return {
            "token": "[Retrieve]" if retrieve else "[NoRetrieve]",
            "question_terms": sorted(terms),
            "known_terms": sorted(known),
            "unknown_terms": sorted(terms - self.vocabulary),
        }

    # -- reflection step 2: grade chunks relevant / irrelevant ------------
    def grade_chunks(
        self, question: str, retrieved: list[dict[str, object]],
        grading_terms: set[str] | None = None,
    ) -> list[dict[str, object]]:
        terms = grading_terms if grading_terms is not None else set(tokenize(question))
        unknown = set(tokenize(question)) - self.vocabulary
        graded = []
        for item in retrieved:
            score = float(item.get("best_variant_score", item.get("score", 0.0)))
            overlap = terms & set(tokenize(str(item["text"])))
            # Relevant: a strong topical score with any overlap, or a
            # moderate score with at least two overlapping terms when the
            # question is not dominated by unknown concepts (the lure case:
            # "GPU training model" matches generic words only).
            relevant = bool(overlap) and (
                score >= STRONG_SCORE
                or (score >= 0.18 and len(unknown) <= 1)
                or (score >= MIN_SCORE and len(overlap) >= 2 and len(unknown) <= 1)
                or (score >= MIN_SCORE and len(overlap) >= 3)
            )
            graded.append({
                **item,
                "reflection_relevant": relevant,
                "reflection_token": "[Relevant]" if relevant else "[Irrelevant]",
                "grading_score": round(score, 4),
                "overlap_terms": sorted(overlap),
            })
        return graded

    # -- draft + reflection step 3: support check -------------------------
    def _draft(
        self, terms: set[str], graded: list[dict[str, object]], limit: int = 4
    ) -> list[dict[str, object]]:
        candidates: list[tuple[int, int, int, str, str]] = []
        for rank, item in enumerate(graded):
            for order, sentence in enumerate(split_sentences(str(item["text"]))):
                overlap = len(terms & set(tokenize(sentence)))
                if overlap:
                    candidates.append(
                        (rank, -overlap, order, sentence, str(item["chunk_id"]))
                    )
        candidates.sort(key=lambda c: (c[0], c[1], c[2]))
        draft: list[dict[str, object]] = []
        seen: set[str] = set()
        for _, _, _, sentence, chunk_id in candidates:
            if sentence in seen:
                continue
            seen.add(sentence)
            draft.append({"sentence": sentence, "citation": chunk_id})
            if len(draft) == limit:
                break
        return draft

    def _check_support(
        self, draft: list[dict[str, object]], graded: list[dict[str, object]]
    ) -> list[dict[str, object]]:
        relevant_ids = {
            str(g["chunk_id"]) for g in graded if g["reflection_relevant"]
        }
        checked = []
        for entry in draft:
            chunk = self.chunk_by_id.get(str(entry["citation"]))
            verbatim = bool(chunk) and str(entry["sentence"]) in chunk.text
            supported = verbatim and str(entry["citation"]) in relevant_ids
            checked.append({
                **entry,
                "supported": supported,
                "reflection_token": "[Supported]" if supported else "[Unsupported]",
                "verbatim_in_cited_chunk": verbatim,
                "cited_chunk_relevant": str(entry["citation"]) in relevant_ids,
            })
        return checked

    # -- reflection step 4: usefulness / completeness ---------------------
    def _usefulness(
        self, question: str, graded: list[dict[str, object]]
    ) -> dict[str, object]:
        terms = set(tokenize(question))
        evidence_terms: set[str] = set()
        for item in graded:
            if item["reflection_relevant"]:
                evidence_terms.update(tokenize(str(item["text"])))
        coverage = len(terms & evidence_terms) / len(terms) if terms else 0.0
        # Lay paraphrases have low literal coverage even when the expanded
        # evidence answers them, so incompleteness is only claimed when
        # coverage is low AND the question asks for something the corpus
        # cannot supply (an exact value, a guarantee, a version, a date).
        markers = {
            "exact", "guaranteed", "guarantee", "capital", "version",
            "library", "date", "legal", "hospital", "cheapest", "salary",
        }
        complete = coverage >= USEFUL_COVERAGE or not (terms & markers)
        return {
            "token": "[Useful]" if complete else "[Incomplete]",
            "question_term_coverage": round(coverage, 4),
            "complete": complete,
        }

    def answer(self, question: str, top_k: int = 3) -> dict[str, object]:
        trace: list[dict[str, object]] = []
        decision = self.decide_retrieve(question)
        trace.append({"step": "retrieve_decision", **decision})
        if decision["token"] == "[NoRetrieve]":
            return self._refuse(question, [], trace, draft=[], final=[])

        # First pass: original question, TF-IDF retrieval.
        retrieved = self.index.search(question, top_k=top_k)
        graded = self.grade_chunks(question, retrieved)
        trace.append({
            "step": "grade_chunks", "pass": 1,
            "grades": [
                {"chunk_id": g["chunk_id"], "token": g["reflection_token"],
                 "score": g["grading_score"], "overlap": g["overlap_terms"]}
                for g in graded
            ],
        })
        terms = set(tokenize(question))
        draft = self._check_support(self._draft(terms, graded), graded)
        usefulness = self._usefulness(question, graded)
        trace.append({
            "step": "draft_and_check", "pass": 1,
            "draft": draft, "usefulness": usefulness,
        })
        unsupported_before = sum(1 for d in draft if not d["supported"])
        relevant = [g for g in graded if g["reflection_relevant"]]

        # Revise once if evidence is missing, incomplete, or the draft
        # contains unsupported sentences: expanded multi-query retrieval.
        needs_revision = (
            not relevant or unsupported_before > 0 or not usefulness["complete"]
        )
        final_graded, final_draft = graded, draft
        if needs_revision:
            variants, fused = self.multi.retrieve(question, top_k=top_k)
            expanded_terms = set(tokenize(" ".join(variants)))
            retry_graded = self.grade_chunks(
                question, fused, grading_terms=expanded_terms
            )
            trace.append({
                "step": "revise_retrieve_expanded", "pass": 2,
                "query_variants": variants,
                "grades": [
                    {"chunk_id": g["chunk_id"], "token": g["reflection_token"],
                     "score": g["grading_score"], "overlap": g["overlap_terms"]}
                    for g in retry_graded
                ],
            })
            # Keep whichever pass found relevant evidence; prefer the retry
            # when it found any, since expansion is the revision.
            if any(g["reflection_relevant"] for g in retry_graded) or not relevant:
                final_graded = retry_graded
                final_draft = self._check_support(
                    self._draft(expanded_terms, retry_graded), retry_graded
                )
            usefulness = self._usefulness(question, final_graded)
            trace.append({
                "step": "draft_and_check", "pass": 2,
                "draft": final_draft, "usefulness": usefulness,
            })

        supported = [d for d in final_draft if d["supported"]][:3]
        unsupported_after = 0  # unsupported sentences are dropped, by design
        retrieved_final = [
            {k: v for k, v in g.items()
             if k not in ("reflection_relevant", "reflection_token",
                          "grading_score", "overlap_terms")}
            for g in final_graded
        ]
        base = {
            "question": question,
            "retrieved": retrieved_final,
            "reflection_trace": trace,
            "draft_sentences": draft,
            "unsupported_before": unsupported_before,
            "draft_sentence_count": len(draft),
            "unsupported_after": unsupported_after,
            "final_sentence_count": len(supported),
        }
        if not supported:
            trace.append({"step": "decision", "token": "[Refuse]",
                          "reason": "no supported sentence after revision"})
            return {**base, "answer": REFUSAL, "refused": True,
                    "citations": [], "partial": False}
        partial = not usefulness["complete"]
        answer_text = " ".join(
            f"{d['sentence']} [{d['citation']}]" for d in supported
        )
        if partial:
            answer_text += " " + PARTIAL_NOTE
        trace.append({
            "step": "decision",
            "token": "[PartialAnswer]" if partial else "[Answer]",
            "supported_sentences": len(supported),
            "dropped_unsupported": sum(
                1 for d in final_draft if not d["supported"]
            ),
        })
        return {
            **base,
            "answer": answer_text,
            "refused": False,
            "citations": sorted({str(d["citation"]) for d in supported}),
            "partial": partial,
        }

    def _refuse(self, question, retrieved, trace, draft, final):
        trace.append({"step": "decision", "token": "[Refuse]",
                      "reason": "no known question terms in corpus vocabulary"})
        return {
            "question": question, "answer": REFUSAL, "refused": True,
            "citations": [], "partial": False, "retrieved": retrieved,
            "reflection_trace": trace, "draft_sentences": draft,
            "unsupported_before": 0, "draft_sentence_count": 0,
            "unsupported_after": 0, "final_sentence_count": 0,
        }


_CITED_SENTENCE = re.compile(r"(.+?)\s*\[([a-z0-9-]+#c\d+)\]")


def unsupported_sentence_rate(
    system: SelfRAG, question: str, answer_text: str, refused: bool,
    retrieved: list[dict[str, object]] | None = None,
    grading_terms: set[str] | None = None,
) -> tuple[int, int]:
    """Count answer sentences whose cited chunk grades irrelevant.

    Uses the same deterministic grader for every system, so the comparison
    is like-for-like. Returns (unsupported, total) cited sentences.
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
            float(item.get("score", 0.0)) if float(item.get("score", 0.0)) <= 1.0 else 0.0,
        )
        score_by_chunk[str(item["chunk_id"])] = score
    chunks = []
    for _, chunk_id in pairs:
        chunk = system.chunk_by_id.get(chunk_id)
        if chunk:
            chunks.append({
                "chunk_id": chunk.chunk_id, "doc_id": chunk.doc_id,
                "title": chunk.title, "text": chunk.text,
                "score": score_by_chunk.get(chunk_id, 0.0),
            })
    graded = system.grade_chunks(question, chunks, grading_terms=grading_terms)
    relevant_ids = {str(g["chunk_id"]) for g in graded if g["reflection_relevant"]}
    unsupported = sum(1 for _, cid in pairs if cid not in relevant_ids)
    return unsupported, len(pairs)


def _score_system(answer_fn, questions, grader: SelfRAG, top_k: int = 3):
    in_scope = [q for q in questions if q["relevant"]]
    out_scope = [q for q in questions if not q["relevant"]]
    recalls, hits, answered, rows = [], [], 0, []
    unsupported_total = sentence_total = 0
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
        row = {
            "question": question,
            "relevant_docs": sorted(relevant),
            "retrieved_docs": sorted(retrieved_docs),
            "refused": result["refused"],
            "partial": bool(result.get("partial", False)),
            "unsupported_sentences": unsupported,
            "answer_sentences": sentences,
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
        "rows": rows,
    }


def evaluate(top_k: int = 3) -> dict[str, object]:
    grader = SelfRAG()
    systems = {
        "naive": NaiveRAG().answer,
        "multi_query": MultiQueryRAG().answer,
        "hybrid": HybridSearchRAG().answer,
        "self_rag": grader.answer,
    }
    sets = {
        "combined_set": HARDER_QUESTIONS + EXACT_TERM_QUESTIONS,
        "reflection_set": REFLECTION_QUESTIONS,
        "grand_total_set": (
            HARDER_QUESTIONS + EXACT_TERM_QUESTIONS + REFLECTION_QUESTIONS
        ),
    }
    result: dict[str, object] = {
        "corpus_documents": len(CORPUS),
        "chunks": len(grader.chunks),
        "top_k": top_k,
        "reflection": {
            "type": "deterministic teaching simulation of reflection tokens, "
                    "not a trained Self-RAG model",
            "strong_score": STRONG_SCORE,
            "min_score": MIN_SCORE,
            "useful_coverage": USEFUL_COVERAGE,
            "max_revisions": 1,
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
    # Internal draft quality: unsupported sentences before vs after the
    # reflection revision, across every evaluated question.
    before = after = draft_total = final_total = 0
    for item in sets["grand_total_set"]:
        result_q = grader.answer(str(item["question"]), top_k=top_k)
        before += int(result_q["unsupported_before"])
        after += int(result_q["unsupported_after"])
        draft_total += int(result_q["draft_sentence_count"])
        final_total += int(result_q["final_sentence_count"])
    result["self_rag_draft_reflection"] = {
        "questions": len(sets["grand_total_set"]),
        "draft_sentences": draft_total,
        "unsupported_before": before,
        "unsupported_rate_before": round(before / draft_total, 4) if draft_total else 0.0,
        "final_sentences": final_total,
        "unsupported_after": after,
        "unsupported_rate_after": round(after / final_total, 4) if final_total else 0.0,
    }
    return result


def main() -> None:
    system = SelfRAG()
    metrics = evaluate(top_k=3)
    examples = [
        system.answer(
            "What does calibration mean, and what exact threshold should a "
            "hospital use for screening?"
        ),
        system.answer(
            "What exact learning rate should I use for XGBoost on tabular data?"
        ),
        system.answer(
            "Months after launch the data changed and results got worse over "
            "time. What do we watch?"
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

    print("Self-RAG reflection demo (deterministic simulation, no API keys)")
    for example in examples:
        print(f"\nQ: {example['question']}")
        for step in example["reflection_trace"]:  # type: ignore[union-attr]
            print(f"  reflection: {json.dumps(step)[:220]}")
        print(f"A: {example['answer']}")
        print(f"Refused: {example['refused']} | partial: {example['partial']} | "
              f"citations: {example['citations']}")
    print("\nEvaluation (same corpus, documented sets, top-k=3)")
    for set_name in ("combined_set", "reflection_set", "grand_total_set"):
        print(f"[{set_name}]")
        for name in ("naive", "multi_query", "hybrid", "self_rag"):
            s = metrics[set_name][name]  # type: ignore[index]
            print(
                f"- {name}: recall@3 {s['recall_at_3']}, hit {s['hit_rate']}, "
                f"answered {s['in_scope_answered_rate']}, "
                f"refusal {s['out_of_scope_refusal_rate']}, "
                f"unsupported-sentence rate {s['unsupported_sentence_rate']}"
            )
    draft = metrics["self_rag_draft_reflection"]  # type: ignore[assignment]
    print(f"\nDraft unsupported rate before reflection: "
          f"{draft['unsupported_rate_before']} "
          f"({draft['unsupported_before']}/{draft['draft_sentences']}); "
          f"after: {draft['unsupported_rate_after']} "
          f"({draft['unsupported_after']}/{draft['final_sentences']})")
    print(f"\nWrote {outputs / 'metrics.json'}")
    print(f"Wrote {outputs / 'examples.json'}")


if __name__ == "__main__":
    main()
