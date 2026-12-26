"""Multi-Hop RAG teaching version, Python standard library only.

Idea: some questions cannot be answered from the first retrieved
passages alone, because the second fact you need is only named inside
the first fact. Multi-hop RAG chains retrieval:

    hop 1: retrieve with the original question
           -> extract bridge entities/facts from the usable evidence
    hop 2: formulate a new query from a bridge + the original goal
           -> retrieve again, excluding chunks already visited
    hop 3: repeat once more if the chain is still incomplete
           -> synthesise an extractive answer, cited per hop,
              or a partial answer / refusal if the chain breaks

How this differs from its neighbours in this series:

- vs Agentic RAG (Project 7): there is no planner, no decomposition
  into sub-goals and no tool choice. The loop is fixed: retrieve,
  bridge, retrieve. Every hop uses the same TF-IDF retriever.
- vs GraphRAG (Project 6): there is no prebuilt entity graph and no
  communities. Bridges are extracted at query time from whatever the
  previous hop actually retrieved, so the chain is retrieval-driven
  and can only follow evidence it has already seen.

Honest scope: real multi-hop systems usually use an LLM to write the
next hop's query and judge when the chain is complete. This project
has no LLM, no paid APIs and no API keys. Bridge extraction reuses
Project 6's documented entity lexicon, hop queries are built by a
documented template, and completeness is a documented coverage rule,
so every hop is inspectable in the hop trace.

The search space is the same 15-document primary corpus as Projects
1, 2, 3, 4 and 6. Project 5's fallback corpus is deliberately not
searched: correction already taught the coverage lesson, and this
project isolates the chaining lesson. Fallback-set recall therefore
stays at zero, and the README says so plainly. The agent in Project 7
may return up to six evidence chunks; this system may too (up to
three hops x top-3), so average hops and evidence size are reported
as cost rather than hidden.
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
agentic = _load_module(
    "agentic_rag_p7", _ROOT / "project-07-agentic-rag" / "code" / "agentic_rag.py"
)
corrective = agentic.corrective

CORPUS = agentic.CORPUS
REFUSAL = agentic.REFUSAL
PARTIAL_NOTE = agentic.PARTIAL_NOTE
tokenize = agentic.tokenize
split_sentences = agentic.split_sentences
extract_entities = agentic.extract_entities
ENTITY_LEXICON = agentic.ENTITY_LEXICON
UNSUPPORTED_MARKERS = agentic.UNSUPPORTED_MARKERS
NaiveRAG = agentic.NaiveRAG
MultiQueryRAG = agentic.MultiQueryRAG
HybridSearchRAG = agentic.HybridSearchRAG
SelfRAG = agentic.SelfRAG
CorrectiveRAG = agentic.CorrectiveRAG
GraphRAG = agentic.GraphRAG
AgenticRAG = agentic.AgenticRAG
HARDER_QUESTIONS = agentic.HARDER_QUESTIONS
EXACT_TERM_QUESTIONS = agentic.EXACT_TERM_QUESTIONS
REFLECTION_QUESTIONS = agentic.REFLECTION_QUESTIONS
FALLBACK_QUESTIONS = agentic.FALLBACK_QUESTIONS
RELATIONSHIP_QUESTIONS = agentic.RELATIONSHIP_QUESTIONS
AGENTIC_QUESTIONS = agentic.AGENTIC_QUESTIONS

# ---------------------------------------------------------------------------
# Chain rules (documented, deterministic)
# ---------------------------------------------------------------------------
MAX_HOPS = 3
MAX_EVIDENCE_CHUNKS = 6
# The chain is complete when every entity named in the question is
# covered by usable evidence and at least this share of the question's
# content terms appears in that evidence. Below that, another hop is
# attempted if a bridge leads to a document not yet in evidence.
GOAL_COVERAGE_COMPLETE = 0.75

# Documented chain set, added in Project 8. In-scope questions need a
# bridge fact: the first document names the concept (regularisation,
# calibration, citations, ...) that the second document explains, and
# the question deliberately avoids naming that bridge directly where
# possible. expected_hops records the designed chain length; it is a
# diagnostic for this system, not part of the outcome score, because
# earlier systems have no hops to count. All eight systems are
# measured on this set. The corpus is tiny, so hop 1 sometimes
# retrieves both documents at once; that saturation is reported, not
# hidden, and average hops shows how often chaining was needed.
MULTI_HOP_QUESTIONS: list[dict[str, object]] = [
    {"question": "My model memorises noise. What control should I use, "
                 "and which variant of that control sets some weights "
                 "to exactly zero?",
     "relevant": ["overfitting", "regularisation"], "expected_hops": 2},
    {"question": "Validation looks suspiciously perfect. What should "
                 "the split imitate, and which split type stops future "
                 "information entering training?",
     "relevant": ["data-leakage", "cross-validation"], "expected_hops": 2},
    {"question": "Ranking looks optimistic when positives are rare. "
                 "What else should I check before treating scores as "
                 "probabilities?",
     "relevant": ["roc-auc", "calibration"], "expected_hops": 2},
    {"question": "Passages are too small and lose the explaining "
                 "sentence. How do I know whether the needed evidence "
                 "is being found at all?",
     "relevant": ["chunking", "rag-evaluation"], "expected_hops": 2},
    {"question": "Similar meaning should sit nearby geometrically. "
                 "What can go wrong when the generator receives the "
                 "wrong passages?",
     "relevant": ["embeddings", "rag-basics"], "expected_hops": 2},
    {"question": "A large-unit feature dominates distance. Where must "
                 "its transform be fitted so the test set cannot "
                 "influence it?",
     "relevant": ["feature-scaling", "data-leakage"], "expected_hops": 2},
    {"question": "Train error is much lower than validation error and "
                 "the model memorises noise. Which control should I "
                 "tune, and what does it penalise?",
     "relevant": ["bias-variance", "overfitting", "regularisation"],
     "expected_hops": 3},
    {"question": "Accuracy is high but the model never finds the rare "
                 "positive class. What should I inspect, and can I "
                 "trust its scores as probabilities?",
     "relevant": ["class-imbalance", "precision-recall", "calibration"],
     "expected_hops": 3},
    {"question": "Production behaviour changed after launch. What "
                 "split design should training imitate, and what "
                 "should trigger a refresh?",
     "relevant": ["model-drift", "cross-validation"], "expected_hops": 2},
    {"question": "The generator sounds fluent but its answer is "
                 "unsupported. How is the search step measured, and "
                 "what must each passage preserve so it can be "
                 "inspected?",
     "relevant": ["rag-basics", "rag-evaluation", "chunking"],
     "expected_hops": 3},
    {"question": "What is the capital of France?", "relevant": []},
    {"question": "What salary should an ML engineer in Riyadh expect?",
     "relevant": []},
]

# Final series comparison, measured in this project and Projects 1-7.
# Qualitative cells summarise each project's documented results; the
# numbers behind them are in each project README and metrics.json.
FINAL_SERIES_COMPARISON: list[dict[str, str]] = [
    {"architecture": "1 Naive RAG",
     "best_at": "Simple direct questions; the baseline every later "
                "project is measured against",
     "weakness": "Paraphrases it cannot match; answers from irrelevant "
                 "chunks (unsupported 0.3623 grand total in Project 4)",
     "cost": "1 retrieval",
     "when_to_use": "Start here; small clean corpus, exact wording"},
    {"architecture": "2 Multi-Query RAG",
     "best_at": "Lay paraphrases (harder-set recall@3 0.9375 -> "
                "0.9688, answered 0.8125 -> 1.0000)",
     "weakness": "Expansion noise; still answers lure questions",
     "cost": "3 retrievals + rank fusion",
     "when_to_use": "Users phrase questions differently from documents"},
    {"architecture": "3 Hybrid Search RAG",
     "best_at": "Exact terms, codes and acronyms (BM25 keyword match)",
     "weakness": "Both retrievers are lexical; paraphrase answered "
                 "rate unchanged vs Naive",
     "cost": "2 retrievers + rank fusion",
     "when_to_use": "IDs, codes, names and exact phrases matter"},
    {"architecture": "4 Self-RAG",
     "best_at": "Answer discipline: unsupported sentences 0.0000, "
                "partial answers with the gap stated, lure refusal",
     "weakness": "Does not improve recall; reflection thresholds are "
                 "hand-written here, trained in the real method",
     "cost": "Grading + at most 1 revision retrieval",
     "when_to_use": "Wrong-but-fluent answers are the main risk"},
    {"architecture": "5 Corrective RAG",
     "best_at": "Coverage: fallback-set recall 0.0000 -> 1.0000 when "
                "primary retrieval is graded Incorrect",
     "weakness": "Primary-corpus recall unchanged; needs a fallback "
                 "source worth trusting",
     "cost": "Evaluator + fallback search on 0.5536 of questions",
     "when_to_use": "Knowledge base has gaps; a second source exists"},
    {"architecture": "6 GraphRAG",
     "best_at": "Relationship/global questions (recall@3 0.7917, "
                "success 0.5000 vs 0.1000-0.2000 earlier)",
     "weakness": "No coverage gain (fallback recall 0.0000); graph "
                 "must be built and maintained",
     "cost": "Offline extraction + community detection",
     "when_to_use": "Questions connect entities across many documents"},
    {"architecture": "7 Agentic RAG",
     "best_at": "Compound multi-step questions (agentic-set recall "
                "1.0000, success 1.0000; grand-total recall 0.9583)",
     "weakness": "Most moving parts; planner errors route wrongly; "
                 "GraphRAG alone beat it on the combined set",
     "cost": "Average 2.0000 tool calls on the agentic set, budget 6",
     "when_to_use": "Questions mix sub-goals needing different tools"},
    {"architecture": "8 Multi-Hop RAG",
     "best_at": "Bridge questions where hop 1 names the concept hop 2 "
                "must explain; cited chain per hop",
     "weakness": "Chain breaks if hop 1 misses or the bridge is "
                 "wrong; primary corpus only, so no coverage gain",
     "cost": "Up to 3 sequential retrievals; average hops reported",
     "when_to_use": "Answer requires following facts across documents"},
]


# ---------------------------------------------------------------------------
# Bridge extraction: retrieval-driven, no prebuilt graph
# ---------------------------------------------------------------------------
def extract_bridges(
    question: str,
    graded: list[dict[str, object]],
    evidence_docs: set[str],
    used_bridges: set[str],
    entity_docs: dict[str, set[str]],
) -> list[dict[str, object]]:
    """Rank bridge entities found in usable evidence.

    A bridge must (a) appear in a chunk graded Correct or Ambiguous,
    (b) not already be named in the question or used in an earlier
    hop, and (c) lead to at least one document not yet in evidence —
    otherwise the next hop cannot add anything. Ranking prefers
    bridges from confident chunks whose bridge sentence overlaps the
    original goal, and bridges that open more new documents. The
    bridge fact is the sentence in the source chunk that mentions
    the bridge entity.
    """
    question_entities = set(extract_entities(question))
    goal_terms = set(tokenize(question))
    candidates: dict[str, dict[str, object]] = {}
    for item in graded:
        if item["verdict"] == "Incorrect":
            continue
        for entity in extract_entities(str(item["text"])):
            if entity in question_entities or entity in used_bridges:
                continue
            leads_to = sorted(entity_docs.get(entity, set()) - evidence_docs)
            if not leads_to:
                continue
            bridge_fact = ""
            fact_overlap = -1
            for sentence in split_sentences(str(item["text"])):
                if entity in extract_entities(sentence):
                    overlap = len(goal_terms & set(tokenize(sentence)))
                    if overlap > fact_overlap:
                        bridge_fact, fact_overlap = sentence, overlap
            # Specific bridges beat generic ones: opening many new
            # documents is capped, and entities mentioned in many
            # documents (validation, production) are penalised,
            # because they lead everywhere and therefore nowhere.
            score = (
                float(item["confidence"])
                + 0.05 * max(fact_overlap, 0)
                + 0.10 * min(len(leads_to), 2)
                - 0.03 * len(entity_docs.get(entity, set()))
                # A bridge that names a document topic (regularisation,
                # calibration, chunking) is a stronger chain link than
                # a passing mention.
                + (0.25 if any(
                    entity == doc.replace("-", " ")
                    or entity in doc.replace("-", " ")
                    for doc in entity_docs.get(entity, set())
                ) else 0.0)
            )
            previous = candidates.get(entity)
            if previous is None or score > float(previous["score"]):
                candidates[entity] = {
                    "entity": entity,
                    "aliases": ENTITY_LEXICON[entity],
                    "source_chunk_id": item["chunk_id"],
                    "source_doc_id": item["doc_id"],
                    "bridge_fact": bridge_fact,
                    "leads_to_docs": leads_to,
                    "score": round(score, 4),
                }
    return sorted(
        candidates.values(),
        key=lambda b: (-float(b["score"]), str(b["entity"])),
    )


def hop_query(question: str, bridge: dict[str, object]) -> str:
    """Next hop's query: bridge + aliases + original goal terms.

    This template is the deterministic stand-in for an LLM writing
    the follow-up query from the bridge fact and the original goal.
    """
    goal_terms = sorted(set(tokenize(question)))
    aliases = " ".join(bridge["aliases"])  # type: ignore[arg-type]
    return f"{bridge['entity']} {aliases} {' '.join(goal_terms)}".strip()


# ---------------------------------------------------------------------------
# Multi-hop chain
# ---------------------------------------------------------------------------
class MultiHopRAG:
    """Fixed retrieve -> bridge -> retrieve chain over the primary corpus."""

    def __init__(self, corpus=None, max_hops: int = MAX_HOPS):
        self.baseline = NaiveRAG(corpus=corpus)
        self.index = self.baseline.index
        self.chunks = self.baseline.chunks
        self.grader = CorrectiveRAG(corpus=corpus)
        self.max_hops = max_hops
        # Entity -> documents, computed from chunk text at start-up.
        # This is only a bridge filter (does the bridge lead anywhere
        # new?); unlike GraphRAG there are no edges or communities,
        # and bridges still come from retrieved evidence at query time.
        self.entity_docs: dict[str, set[str]] = {}
        for chunk in self.chunks:
            for entity in extract_entities(f"{chunk.title}. {chunk.text}"):
                self.entity_docs.setdefault(entity, set()).add(chunk.doc_id)

    def _retrieve(self, query: str, visited: set[str], top_k: int):
        """Top-k TF-IDF hits excluding chunks visited in earlier hops."""
        hits = self.index.search(query, top_k=top_k + len(visited) + 3)
        fresh = [h for h in hits if str(h["chunk_id"]) not in visited]
        return fresh[:top_k]

    @staticmethod
    def _usable(graded: list[dict[str, object]]):
        return [g for g in graded if g["verdict"] != "Incorrect"]

    @staticmethod
    def _stem(term: str) -> str:
        """Light suffix stripping for coverage/overlap matching only."""
        for suffix, replacement in (("ies", "y"), ("ing", ""), ("ed", ""),
                                    ("es", ""), ("s", "")):
            if term.endswith(suffix) and len(term) - len(suffix) >= 3:
                return term[: -len(suffix)] + replacement
        return term

    def _coverage(self, question: str,
                  usable: list[dict[str, object]]) -> dict[str, object]:
        question_entities = set(extract_entities(question))
        evidence_entities: set[str] = set()
        evidence_terms: set[str] = set()
        for item in usable:
            evidence_entities.update(extract_entities(str(item["text"])))
            evidence_terms.update(tokenize(str(item["text"])))
        # Only goal terms the corpus vocabulary knows can ever be
        # covered; counting unknown words (mean, strength, tuned)
        # would make every chain look incomplete and wander.
        vocabulary = self.grader.primary_vocabulary
        goal_terms = {
            self._stem(t) for t in tokenize(question) if t in vocabulary
        }
        evidence_terms = {self._stem(t) for t in evidence_terms}
        entity_coverage = (
            len(question_entities & evidence_entities)
            / len(question_entities) if question_entities else 1.0
        )
        goal_coverage = (
            len(goal_terms & evidence_terms) / len(goal_terms)
            if goal_terms else 1.0
        )
        # Compound questions are complete only when every clause is
        # covered: overall coverage can look fine while the second
        # half of the question has no evidence at all, which is
        # exactly when another hop is needed.
        clauses = [
            part for part in re.split(
                r"(?<=[?.])\s+|;\s*|,\s+and\s+", question.strip()
            ) if len(tokenize(part)) >= 3
        ]
        clause_coverages = []
        for clause in clauses:
            clause_terms = {
                self._stem(t) for t in tokenize(clause) if t in vocabulary
            }
            if clause_terms:
                clause_coverages.append(round(
                    len(clause_terms & evidence_terms) / len(clause_terms), 4
                ))
        return {
            "clause_coverages": clause_coverages,
            "question_entities": sorted(question_entities),
            "covered_entities": sorted(question_entities & evidence_entities),
            "entity_coverage": round(entity_coverage, 4),
            "goal_coverage": round(goal_coverage, 4),
            "complete": bool(
                usable and entity_coverage >= 1.0
                and goal_coverage >= GOAL_COVERAGE_COMPLETE
                and all(c >= 0.5 for c in clause_coverages)
            ),
        }

    def answer(self, question: str, top_k: int = 3) -> dict[str, object]:
        visited: set[str] = set()
        used_bridges: set[str] = set()
        bridges_used: list[dict[str, object]] = []
        all_graded: list[dict[str, object]] = []
        hop_evidence: list[list[dict[str, object]]] = []
        trace_hops: list[dict[str, object]] = []
        queries: list[str] = []
        query = question
        bridge: dict[str, object] | None = None
        stop_reason = "max_hops"
        coverage: dict[str, object] = {"complete": False}

        for hop in range(1, self.max_hops + 1):
            queries.append(query)
            hits = self._retrieve(query, visited, top_k)
            if hop == 1:
                graded = self.grader.evaluate_chunks(
                    question, hits, source="primary"
                )
            else:
                graded = [
                    self.grader.evaluate_chunk(
                        query, hit, source="primary",
                        grading_terms=set(tokenize(query)),
                    )
                    for hit in hits
                ]
            for item in graded:
                # Only usable chunks are visited for good. A chunk
                # graded Incorrect under one hop's query may be the
                # right evidence under the next hop's bridge query,
                # so it stays retrievable and is re-graded there.
                if item["verdict"] != "Incorrect":
                    visited.add(str(item["chunk_id"]))
            all_graded.extend(graded)
            usable = self._usable(all_graded)
            hop_evidence.append(self._usable(graded))
            coverage = self._coverage(question, usable)
            evidence_docs = {str(g["doc_id"]) for g in usable}
            hop_record: dict[str, object] = {
                "hop": hop,
                "query": query,
                "bridge_used": bridge,
                "retrieved": [
                    {"chunk_id": g["chunk_id"], "doc_id": g["doc_id"],
                     "verdict": g["verdict"],
                     "confidence": g["confidence"],
                     "overlap_terms": g["overlap_terms"]}
                    for g in graded
                ],
                "coverage_after_hop": coverage,
            }
            trace_hops.append(hop_record)

            if not usable:
                stop_reason = "chain_broken_no_evidence"
                hop_record["decision"] = "[Refuse] no usable evidence"
                break
            if coverage["complete"]:
                stop_reason = "chain_complete"
                hop_record["decision"] = "[Complete] coverage reached"
                break
            if hop == self.max_hops:
                stop_reason = "max_hops"
                hop_record["decision"] = "[Partial] hop budget reached"
                break
            if not self._usable(graded):
                stop_reason = "weak_evidence"
                hop_record["decision"] = (
                    "[Partial] hop returned no usable new evidence"
                )
                break
            bridges = extract_bridges(
                question, self._usable(graded), evidence_docs,
                used_bridges, self.entity_docs,
            )
            hop_record["bridge_candidates"] = bridges[:3]
            if not bridges:
                stop_reason = "no_new_bridge"
                hop_record["decision"] = (
                    "[Partial] no bridge leads to a new document"
                )
                break
            bridge = bridges[0]
            used_bridges.add(str(bridge["entity"]))
            bridges_used.append(bridge)
            query = hop_query(question, bridge)
            hop_record["decision"] = (
                f"[Hop] bridge '{bridge['entity']}' from "
                f"{bridge['source_chunk_id']} -> {bridge['leads_to_docs']}"
            )

        usable_all = self._usable(all_graded)
        ranked = sorted(
            all_graded,
            key=lambda g: (
                -corrective.VERDICT_ORDER[str(g["verdict"])],
                -float(g["confidence"]), str(g["chunk_id"]),
            ),
        )[:MAX_EVIDENCE_CHUNKS]
        retrieved_final = [
            {k: v for k, v in item.items()
             if k not in ("verdict", "confidence", "evaluator_score",
                          "overlap_terms", "unknown_terms", "source")}
            for item in ranked
        ]
        trace: dict[str, object] = {
            "method": "fixed retrieve -> bridge -> retrieve chain; "
                      "no planner, no tool choice, no prebuilt graph",
            "hops": trace_hops,
            "max_hops": self.max_hops,
            "hops_used": len(trace_hops),
            "bridges_used": bridges_used,
            "visited_chunks": sorted(visited),
            "stop_reason": stop_reason,
            "chain_complete": bool(coverage["complete"]),
        }
        base = {
            "question": question,
            "retrieved": retrieved_final,
            "query_variants": queries,
            "hop_trace": trace,
            "hops_used": len(trace_hops),
            "bridges": [str(b["entity"]) for b in bridges_used],
            "chain_complete": bool(coverage["complete"]),
            "stop_reason": stop_reason,
        }
        if not usable_all:
            trace["synthesis"] = {
                "decision": "[Refuse]",
                "reason": "chain broke: no usable evidence at hop 1",
            }
            return {**base, "answer": REFUSAL, "refused": True,
                    "citations": [], "partial": False}

        # Synthesis: up to two cited sentences per hop, in hop order,
        # so the answer reads as the chain that produced it.
        goal_terms = set(tokenize(question))
        chosen: list[tuple[int, str, str]] = []
        seen_sentences: set[str] = set()
        for hop_index, evidence in enumerate(hop_evidence, start=1):
            focus = set(goal_terms)
            if hop_index > 1 and hop_index - 2 < len(bridges_used):
                bridge_entity = str(bridges_used[hop_index - 2]["entity"])
                focus.update(tokenize(bridge_entity))
                for alias in ENTITY_LEXICON[bridge_entity]:
                    focus.update(tokenize(alias))
            # Later hops exist to explain the bridge, so their
            # sentences come from the documents the bridge led to
            # when those were retrieved; generic overlap elsewhere
            # in the hop is not chain evidence.
            if hop_index > 1 and hop_index - 2 < len(bridges_used):
                leads = set(bridges_used[hop_index - 2]["leads_to_docs"])  # type: ignore[arg-type]
                led = [e for e in evidence if str(e["doc_id"]) in leads]
                if led:
                    evidence = led
            candidates: list[tuple[int, int, int, str, str]] = []
            for rank, item in enumerate(evidence):
                for order, sentence in enumerate(
                    split_sentences(str(item["text"]))
                ):
                    overlap = len(
                        {self._stem(t) for t in focus}
                        & {self._stem(t) for t in tokenize(sentence)}
                    )
                    if overlap >= 2 or (
                        overlap >= 1 and (
                            item["verdict"] == "Correct"
                            or extract_entities(sentence)
                        )
                    ):
                        candidates.append((
                            -overlap,
                            -corrective.VERDICT_ORDER[str(item["verdict"])],
                            rank * 10 + order,
                            sentence, str(item["chunk_id"]),
                        ))
            candidates.sort()
            picked, picked_docs = 0, set()
            for pass_number in (1, 2):
                for _neg, _verdict, _order, sentence, chunk_id in candidates:
                    if picked >= 2 or len(chosen) >= 6:
                        break
                    doc_id = chunk_id.split("#")[0]
                    if sentence in seen_sentences:
                        continue
                    if pass_number == 1 and doc_id in picked_docs:
                        continue
                    chosen.append((hop_index, sentence, chunk_id))
                    seen_sentences.add(sentence)
                    picked_docs.add(doc_id)
                    picked += 1
        if not chosen:
            trace["synthesis"] = {
                "decision": "[Refuse]",
                "reason": "usable chunks produced no supported sentence",
            }
            return {**base, "answer": REFUSAL, "refused": True,
                    "citations": [], "partial": False}

        answer_text = " ".join(
            f"{sentence} [{chunk_id}]"
            for _hop, sentence, chunk_id in chosen
        )
        evidence_terms: set[str] = set()
        for _hop, sentence, _chunk_id in chosen:
            evidence_terms.update(tokenize(sentence))
        uncovered_markers = (goal_terms & UNSUPPORTED_MARKERS) - evidence_terms
        partial = bool(uncovered_markers) or not coverage["complete"]
        if partial:
            answer_text += " " + PARTIAL_NOTE
        trace["synthesis"] = {
            "decision": "[PartialAnswer]" if partial else "[Answer]",
            "sentences_per_hop": dict(sorted(Counter(
                hop for hop, _s, _c in chosen
            ).items())),
            "stop_reason": stop_reason,
        }
        return {
            **base,
            "answer": answer_text,
            "refused": False,
            "citations": sorted({c for _h, _s, c in chosen}),
            "partial": partial,
        }


# ---------------------------------------------------------------------------
# Evaluation: all eight systems, same sets, chain cost reported
# ---------------------------------------------------------------------------
def _score_system(answer_fn, questions, grader: CorrectiveRAG, top_k: int = 3):
    """Same scoring shape as Projects 5-7, plus chain metrics.

    Recall is over the returned evidence list: Corrective, Agentic and
    Multi-Hop may return up to six chunks, so average evidence size is
    reported with it. Chain success is outcome-based for every system
    (answered, recall >= 0.75, citations covering at least two
    relevant documents, or one for single-document questions; expected
    calculation result for Project 7's calculation questions).
    Average hops and chain-completion rate are reported only for the
    multi-hop system, which is the only one with hops to count.
    Unsupported sentences use Project 5's evaluator for every system.
    """
    in_scope = [q for q in questions if q["relevant"]]
    out_scope = [q for q in questions if not q["relevant"]]
    recalls, hits, answered, rows = [], [], 0, []
    unsupported_total = sentence_total = 0
    successes = 0
    hops_total = complete_hits = hop_rows = 0
    evidence_total = 0
    stop_distribution: Counter[str] = Counter()
    for item in questions:
        question = str(item["question"])
        relevant = set(item["relevant"])  # type: ignore[arg-type]
        result = answer_fn(question, top_k=top_k)
        retrieved_docs = {str(h["doc_id"]) for h in result["retrieved"]}
        variants = list(result.get("query_variants", []))  # type: ignore[arg-type]
        for step in result.get("reflection_trace", []):  # type: ignore[union-attr]
            if isinstance(step, dict) and step.get("step") == "revise_retrieve_expanded":
                variants = list(step.get("query_variants", []))
        grading_terms = set(tokenize(" ".join(variants))) if variants else None
        unsupported, sentences = corrective.unsupported_sentence_rate(
            grader, question, str(result["answer"]), bool(result["refused"]),
            retrieved=result["retrieved"],  # type: ignore[arg-type]
            grading_terms=grading_terms,
        )
        unsupported_total += unsupported
        sentence_total += sentences
        cited_docs = {
            cid.split("#")[0] for cid in result.get("citations", [])  # type: ignore[union-attr]
        }
        if "hops_used" in result:
            hop_rows += 1
            hops_total += int(result["hops_used"])
            complete_hits += 1 if result["chain_complete"] else 0
            stop_distribution.update([str(result["stop_reason"])])
        evidence_total += len(result["retrieved"])
        expected_calculation = item.get("expected_calculation")
        calculation_correct = bool(
            expected_calculation is not None
            and f"{float(expected_calculation):g}" in str(result["answer"])
        )
        row = {
            "question": question,
            "relevant_docs": sorted(relevant),
            "retrieved_docs": sorted(retrieved_docs),
            "cited_docs": sorted(cited_docs),
            "refused": result["refused"],
            "partial": bool(result.get("partial", False)),
            "unsupported_sentences": unsupported,
            "answer_sentences": sentences,
            "evidence_chunks": len(result["retrieved"]),
            "hops_used": result.get("hops_used"),
            "bridges": result.get("bridges"),
            "chain_complete": result.get("chain_complete"),
            "stop_reason": result.get("stop_reason"),
            "expected_hops": item.get("expected_hops"),
        }
        if relevant:
            recall = len(relevant & retrieved_docs) / len(relevant)
            hit = 1.0 if relevant & retrieved_docs else 0.0
            recalls.append(recall)
            hits.append(hit)
            answered += 0 if result["refused"] else 1
            if expected_calculation is not None:
                success = bool(
                    not result["refused"] and recall >= 0.75
                    and calculation_correct
                )
            else:
                success = bool(
                    not result["refused"] and recall >= 0.75
                    and len(relevant & cited_docs) >= min(2, len(relevant))
                )
            successes += 1 if success else 0
            row[f"recall_at_{top_k}"] = round(recall, 4)
            row["hit"] = bool(hit)
            row["chain_success"] = success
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
        "chain_success_rate": (
            round(successes / len(in_scope), 4) if in_scope else None
        ),
        "avg_evidence_chunks": round(evidence_total / len(questions), 4),
        "avg_hops": round(hops_total / hop_rows, 4) if hop_rows else None,
        "chain_complete_rate": (
            round(complete_hits / hop_rows, 4) if hop_rows else None
        ),
        "stop_reason_distribution": dict(sorted(stop_distribution.items())),
        "rows": rows,
    }


def evaluate(top_k: int = 3) -> dict[str, object]:
    grader = CorrectiveRAG()
    multi_hop = MultiHopRAG()
    systems = {
        "naive": NaiveRAG().answer,
        "multi_query": MultiQueryRAG().answer,
        "hybrid": HybridSearchRAG().answer,
        "self_rag": SelfRAG().answer,
        "corrective": grader.answer,
        "graphrag": GraphRAG().answer,
        "agentic": AgenticRAG().answer,
        "multi_hop": multi_hop.answer,
    }
    sets = {
        "combined_set": HARDER_QUESTIONS + EXACT_TERM_QUESTIONS,
        "reflection_set": REFLECTION_QUESTIONS,
        "fallback_set": FALLBACK_QUESTIONS,
        "relationship_set": RELATIONSHIP_QUESTIONS,
        "agentic_set": AGENTIC_QUESTIONS,
        "multi_hop_set": MULTI_HOP_QUESTIONS,
        "grand_total_set": (
            HARDER_QUESTIONS + EXACT_TERM_QUESTIONS + REFLECTION_QUESTIONS
            + FALLBACK_QUESTIONS + RELATIONSHIP_QUESTIONS + AGENTIC_QUESTIONS
            + MULTI_HOP_QUESTIONS
        ),
    }
    result: dict[str, object] = {
        "corpus_documents": len(CORPUS),
        "chunks": len(multi_hop.chunks),
        "fallback_corpus_documents": len(corrective.FALLBACK_CORPUS),
        "top_k": top_k,
        "multi_hop": {
            "type": "deterministic fixed retrieve -> bridge -> retrieve "
                    "chain; no planner, no tool choice, no prebuilt "
                    "graph; zero paid APIs or keys",
            "max_hops": multi_hop.max_hops,
            "max_evidence_chunks": MAX_EVIDENCE_CHUNKS,
            "search_space": "primary corpus only (15 documents); "
                            "Project 5 fallback corpus not searched",
            "goal_coverage_complete": GOAL_COVERAGE_COMPLETE,
            "recall_note": "recall_at_3 is over the returned evidence "
                           "list (Corrective, Agentic and Multi-Hop "
                           "up to six chunks); average evidence size "
                           "and average hops are reported with it",
            "chain_success_definition": "answered, recall >= 0.75, and "
                                        "citations covering at least "
                                        "two relevant documents (one "
                                        "for single-document "
                                        "questions), or the expected "
                                        "calculation result for "
                                        "calculation questions; "
                                        "outcome-based for all systems",
            "unsupported_note": "unsupported-sentence rate uses Project "
                                "5's deterministic evaluator for every "
                                "system",
        },
        "question_sets": {
            name: {
                "in_scope_questions": sum(1 for q in qs if q["relevant"]),
                "out_of_scope_questions": sum(1 for q in qs if not q["relevant"]),
            }
            for name, qs in sets.items()
        },
        "final_series_comparison": FINAL_SERIES_COMPARISON,
    }
    for set_name, questions in sets.items():
        result[set_name] = {
            name: _score_system(fn, questions, grader, top_k)
            for name, fn in systems.items()
        }
    return result


def main() -> None:
    system = MultiHopRAG()
    metrics = evaluate(top_k=3)
    examples = [
        system.answer(
            "The generator sounds fluent but its answer is unsupported. "
            "How is the search step measured, and what must each "
            "passage preserve so it can be inspected?"
        ),
        system.answer(
            "My model memorises noise. What control should I use, and "
            "which variant of that control sets some weights to "
            "exactly zero?"
        ),
        system.answer("What does probability calibration mean?"),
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

    print("Multi-Hop RAG demo (fixed chain, no planner, no API keys)")
    print(f"Max hops: {system.max_hops} | primary corpus only")
    for example in examples:
        trace = example["hop_trace"]  # type: ignore[assignment]
        print(f"\nQ: {example['question']}")
        for hop in trace["hops"]:
            verdicts = [
                f"{o['chunk_id']}:{o['verdict']}"
                for o in hop["retrieved"]
            ]
            print(f"  hop {hop['hop']}: query={hop['query']!r}")
            print(f"    retrieved {verdicts} | coverage "
                  f"entity {hop['coverage_after_hop']['entity_coverage']} "
                  f"goal {hop['coverage_after_hop']['goal_coverage']}")
            print(f"    {hop['decision']}")
        print(f"  stop: {trace['stop_reason']} | hops "
              f"{trace['hops_used']} | bridges {example['bridges']} | "
              f"complete {trace['chain_complete']}")
        print(f"A: {example['answer']}")
        print(f"Refused: {example['refused']} | partial: "
              f"{example['partial']} | citations: {example['citations']}")
    print("\nEvaluation (same corpora, documented sets, top-k=3 per hop/tool)")
    for set_name in ("combined_set", "reflection_set", "fallback_set",
                     "relationship_set", "agentic_set", "multi_hop_set",
                     "grand_total_set"):
        print(f"[{set_name}]")
        for name in ("naive", "multi_query", "hybrid", "self_rag",
                     "corrective", "graphrag", "agentic", "multi_hop"):
            s = metrics[set_name][name]  # type: ignore[index]
            cost = (
                f", avg hops {s['avg_hops']}, chain-complete "
                f"{s['chain_complete_rate']}, stops "
                f"{s['stop_reason_distribution']}"
                if s["avg_hops"] is not None else ""
            )
            print(
                f"- {name}: recall@3 {s['recall_at_3']}, hit "
                f"{s['hit_rate']}, answered {s['in_scope_answered_rate']}, "
                f"refusal {s['out_of_scope_refusal_rate']}, unsupported "
                f"{s['unsupported_sentence_rate']}, chain-success "
                f"{s['chain_success_rate']}, avg evidence "
                f"{s['avg_evidence_chunks']}{cost}"
            )
    print("\nFinal series comparison (all 8 architectures)")
    for row in FINAL_SERIES_COMPARISON:
        print(f"- {row['architecture']}: best at {row['best_at']} | "
              f"weakness {row['weakness']} | cost {row['cost']} | "
              f"use when {row['when_to_use']}")
    print(f"\nWrote {outputs / 'metrics.json'}")
    print(f"Wrote {outputs / 'examples.json'}")


if __name__ == "__main__":
    main()
