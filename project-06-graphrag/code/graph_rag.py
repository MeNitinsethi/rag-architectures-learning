"""GraphRAG teaching version, Python standard library only.

Idea: some questions are not about one passage. They ask how concepts
connect across documents, or what themes run through a whole corpus.
GraphRAG makes those connections explicit before retrieval:

    corpus chunks -> entities/concepts -> relationships with provenance
    -> communities -> community summaries
    -> local search (entity neighbourhood) or global search (communities)
    -> grounded extractive cited answer, partial answer, or refusal

Honest scope: real GraphRAG systems usually use an LLM to extract
entities/relationships and write community summaries. This project has
no LLM, no paid APIs and no API keys. Extraction is a documented
deterministic lexicon plus sentence co-occurrence rules, community
detection is deterministic label propagation, and summaries are
extractive sentences with citations. That makes every node, edge and
routing decision inspectable, which is the point of the learning project.

The primary corpus and earlier evaluation sets are imported unchanged
from Projects 1-5. GraphRAG here searches only the primary corpus; it
does not use Project 5's fallback corpus, so fallback-set failure is
expected and reported rather than hidden.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from collections import Counter, defaultdict, deque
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
corrective = _load_module(
    "corrective_rag_p5",
    _ROOT / "project-05-corrective-rag" / "code" / "corrective_rag.py",
)

CORPUS = naive.CORPUS
REFUSAL = naive.REFUSAL
tokenize = naive.tokenize
split_sentences = naive.split_sentences
NaiveRAG = naive.NaiveRAG
MultiQueryRAG = multi.MultiQueryRAG
HybridSearchRAG = hybrid.HybridSearchRAG
SelfRAG = selfrag.SelfRAG
CorrectiveRAG = corrective.CorrectiveRAG
HARDER_QUESTIONS = multi.HARDER_QUESTIONS
EXACT_TERM_QUESTIONS = hybrid.EXACT_TERM_QUESTIONS
REFLECTION_QUESTIONS = selfrag.REFLECTION_QUESTIONS
FALLBACK_QUESTIONS = corrective.FALLBACK_QUESTIONS
PARTIAL_NOTE = selfrag.PARTIAL_NOTE

# ---------------------------------------------------------------------------
# Entity / concept lexicon
# ---------------------------------------------------------------------------
# Canonical concept -> aliases that count as a mention. This hand-written
# lexicon is the deterministic stand-in for LLM entity extraction. Generic
# words such as "model", "data" and "training" are deliberately excluded:
# they occur almost everywhere and would turn the graph into one hub with
# meaningless communities. Every alias is inspectable and testable.
ENTITY_LEXICON: dict[str, list[str]] = {
    "bias": ["bias", "high-bias", "underfits", "underfitting", "too simple"],
    "variance": ["variance", "high-variance", "too flexible"],
    "overfitting": ["overfitting", "memorise", "memorising", "memorizing"],
    "noise": ["noise", "accidental patterns"],
    "generalisation": ["generalisation", "generalise", "generalises", "unseen data", "new data"],
    "regularisation": ["regularisation", "regularization", "penalises complexity", "penalise complexity"],
    "l1 penalty": ["l1"],
    "l2 penalty": ["l2"],
    "coefficients": ["coefficients", "coefficient"],
    "feature selection": ["feature selection", "feature selectors"],
    "early stopping": ["early stopping"],
    "validation": ["validation", "held-out", "held out"],
    "cross-validation": ["cross-validation", "cross validation", "folds", "fold"],
    "stratified folds": ["stratified"],
    "grouped folds": ["grouped folds", "repeated entities"],
    "time-based splits": ["time-based splits", "time based", "future must not leak"],
    "data leakage": ["data leakage", "leakage", "leak", "cheating", "future answers"],
    "target encoders": ["target encoders", "target encoder"],
    "imputers": ["imputers", "imputer"],
    "scalers": ["scalers", "scaler"],
    "feature scaling": ["feature scaling", "scaling", "large-unit", "big numbers dominate", "units dominate"],
    "distance models": ["distance-based", "distance models", "distance calculation", "distance"],
    "gradient models": ["gradient-based", "gradient updates"],
    "tree models": ["tree models", "splits depend on order"],
    "precision": ["precision", "false alarm", "false alarms"],
    "recall": ["recall", "missed case", "missed cases", "never finds"],
    "threshold": ["threshold", "thresholds", "operating threshold"],
    "roc auc": ["roc auc", "auc", "ranking quality", "ranking"],
    "pr auc": ["pr auc"],
    "confusion matrix": ["confusion matrix"],
    "class imbalance": ["class imbalance", "rare positive", "rare class", "rare disease", "rare cases", "imbalanced"],
    "accuracy": ["accuracy", "headline score"],
    "calibration": ["calibration", "calibrated", "reliability plots", "reliability", "probability is lying", "trust the probability"],
    "probabilities": ["probabilities", "probability", "eighty percent"],
    "embeddings": ["embedding", "embeddings", "semantic search", "search by meaning", "similar meaning"],
    "vectors": ["vector", "vectors", "nearby vectors"],
    "chunking": ["chunking", "chunks", "chunk", "splitting documents", "pieces of text"],
    "passages": ["passage", "passages"],
    "retrieval": ["retrieval", "retrieved", "retrieves", "search part", "measure retrieval", "test the search"],
    "rag": ["retrieval-augmented generation", "rag", "chatbot"],
    "generator": ["generator", "fluent but wrong", "made up answer"],
    "citations": ["citation", "citations", "cited"],
    "unsupported answers": ["unsupported", "unsupported answer"],
    "recall at k": ["recall at k"],
    "hit rate": ["hit rate"],
    "model drift": ["model drift", "drift", "data changed", "got worse over time"],
    "monitoring": ["monitor", "monitoring", "watch"],
    "retraining": ["retraining", "retrain"],
    "production": ["production", "deployment", "after launch", "launch"],
    "representative data": ["representative data"],
    "model capacity": ["model capacity", "capacity", "complexity"],
}

# Relationship labels assigned from cue words in the sentence where two
# entities co-occur. The default is plain co-occurrence; typed labels are
# only claimed when a cue is present in the same sentence.
RELATION_CUES: list[tuple[str, set[str]]] = [
    ("controls_or_supports", {"controls", "control", "include", "includes", "useful", "helps", "stabilises", "shrinks", "shrink"}),
    ("measures_or_estimates", {"measures", "measure", "asks", "estimates", "estimate", "probability"}),
    ("affects_or_depends_on", {"matters", "depends", "dominate", "dominates", "influences", "changes", "changed"}),
    ("risk_or_protection", {"leakage", "leak", "audit", "protect", "suspiciously", "wrong", "unsupported", "worse", "degradation"}),
    ("decision_tradeoff", {"choose", "cost", "threshold", "trade-off", "versus", "decision", "decisions"}),
    ("monitors_or_triggers", {"monitor", "monitoring", "trigger", "retraining", "watch"}),
]

GLOBAL_CUES = {
    "overall", "across", "themes", "theme", "summarise", "summarize",
    "summary", "corpus", "knowledge base", "connected", "connection",
    "connections", "relationship", "relationships", "relate", "related",
    "connect", "connects", "together", "whole", "main ideas",
}

UNSUPPORTED_MARKERS = corrective.UNSUPPORTED_MARKERS

# Documented relationship/global set, added in Project 6. In-scope
# questions require connecting concepts across at least two documents, or
# summarising themes across the corpus. Relevant documents are the ones a
# complete answer should draw evidence from. All six systems are measured
# on this set; earlier systems were not designed for it, which is exactly
# the comparison.
RELATIONSHIP_QUESTIONS: list[dict[str, object]] = [
    {"question": "How do bias, variance, overfitting and regularisation connect?",
     "relevant": ["bias-variance", "overfitting", "regularisation"]},
    {"question": "How do precision, recall, class imbalance and calibration affect threshold decisions?",
     "relevant": ["precision-recall", "class-imbalance", "calibration"]},
    {"question": "How do chunking, embeddings and RAG evaluation connect in a retrieval system?",
     "relevant": ["chunking", "embeddings", "rag-evaluation"]},
    {"question": "How do data leakage, cross-validation and feature scaling protect validation?",
     "relevant": ["data-leakage", "cross-validation", "feature-scaling"]},
    {"question": "Across the corpus, what are the main themes connecting model quality, evaluation and deployment?",
     "relevant": ["bias-variance", "precision-recall", "rag-basics", "model-drift"]},
    {"question": "How does model drift relate to calibration and threshold decisions after deployment?",
     "relevant": ["model-drift", "calibration", "precision-recall"]},
    {"question": "How do ROC AUC, PR AUC and calibration differ when positives are rare?",
     "relevant": ["roc-auc", "class-imbalance", "calibration"]},
    {"question": "How do embeddings, chunking and citations affect unsupported RAG answers?",
     "relevant": ["embeddings", "chunking", "rag-basics"]},
    {"question": "How do regularisation, feature selection and validation control variance and overfitting?",
     "relevant": ["regularisation", "overfitting", "bias-variance"]},
    {"question": "What connects data leakage, grouped and time-based splits, and model drift?",
     "relevant": ["data-leakage", "cross-validation", "model-drift"]},
    {"question": "What is the capital of France?", "relevant": []},
    {"question": "Which GPU is cheapest for training a 70B model?", "relevant": []},
]


def _alias_pattern(alias: str) -> re.Pattern[str]:
    return re.compile(r"(?<![a-z0-9])" + re.escape(alias.lower()) + r"(?![a-z0-9])")


_ALIAS_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    (concept, alias, _alias_pattern(alias))
    for concept, aliases in ENTITY_LEXICON.items()
    for alias in aliases
]


def extract_entities(text: str) -> list[str]:
    """Canonical concepts mentioned in text, in lexicon order."""
    lowered = text.lower()
    found: list[str] = []
    for concept, _alias, pattern in _ALIAS_PATTERNS:
        if concept not in found and pattern.search(lowered):
            found.append(concept)
    return found


def _relation_label(sentence: str) -> str:
    terms = set(tokenize(sentence)) | set(sentence.lower().split())
    for label, cues in RELATION_CUES:
        if terms & cues:
            return label
    return "co_occurs_with"


class GraphRAG:
    """Entity graph + communities + local/global cited search."""

    def __init__(self, corpus=None) -> None:
        self.baseline = NaiveRAG(corpus=corpus)
        self.evidence_grader = CorrectiveRAG(corpus=corpus)
        self.index = self.baseline.index
        self.chunks = self.baseline.chunks
        self.chunk_by_id = {c.chunk_id: c for c in self.chunks}
        self.vocabulary: set[str] = set()
        for chunk in self.chunks:
            self.vocabulary.update(tokenize(f"{chunk.title}. {chunk.text}"))

        # --- extraction: mentions and sentence-level relationships ------
        self.chunk_entities: dict[str, list[str]] = {}
        self.entity_chunks: dict[str, set[str]] = defaultdict(set)
        self.entity_docs: dict[str, set[str]] = defaultdict(set)
        edge_map: dict[tuple[str, str], dict[str, object]] = {}
        for chunk in self.chunks:
            entities = extract_entities(f"{chunk.title}. {chunk.text}")
            self.chunk_entities[chunk.chunk_id] = entities
            for entity in entities:
                self.entity_chunks[entity].add(chunk.chunk_id)
                self.entity_docs[entity].add(chunk.doc_id)
            for sentence in split_sentences(chunk.text):
                sentence_entities = extract_entities(sentence)
                label = _relation_label(sentence)
                for i, source in enumerate(sentence_entities):
                    for target in sentence_entities[i + 1:]:
                        key = tuple(sorted((source, target)))
                        edge = edge_map.setdefault(key, {
                            "source": key[0], "target": key[1],
                            "weight": 0, "relation_types": set(),
                            "chunk_ids": set(), "doc_ids": set(),
                            "sentences": [],
                        })
                        edge["weight"] = int(edge["weight"]) + 1
                        edge["relation_types"].add(label)  # type: ignore[union-attr]
                        edge["chunk_ids"].add(chunk.chunk_id)  # type: ignore[union-attr]
                        edge["doc_ids"].add(chunk.doc_id)  # type: ignore[union-attr]
                        if sentence not in edge["sentences"]:  # type: ignore[operator]
                            edge["sentences"].append(sentence)  # type: ignore[union-attr]

        self.entities = sorted(self.entity_chunks)
        self.edges: list[dict[str, object]] = []
        self.adjacency: dict[str, dict[str, dict[str, object]]] = {
            entity: {} for entity in self.entities
        }
        for key in sorted(edge_map):
            raw = edge_map[key]
            edge = {
                "source": raw["source"], "target": raw["target"],
                "weight": raw["weight"],
                "relation_types": sorted(raw["relation_types"]),  # type: ignore[arg-type]
                "chunk_ids": sorted(raw["chunk_ids"]),  # type: ignore[arg-type]
                "doc_ids": sorted(raw["doc_ids"]),  # type: ignore[arg-type]
                "sentences": list(raw["sentences"]),  # type: ignore[arg-type]
            }
            self.edges.append(edge)
            self.adjacency[str(edge["source"])][str(edge["target"])] = edge
            self.adjacency[str(edge["target"])][str(edge["source"])] = edge

        self.communities = self._detect_communities()
        self.entity_community: dict[str, int] = {}
        for community in self.communities:
            for entity in community["entities"]:  # type: ignore[union-attr]
                self.entity_community[str(entity)] = int(community["id"])
        self.community_summaries = [
            self._summarise_community(community)
            for community in self.communities
        ]

    # -- community detection: deterministic label propagation -------------
    def _detect_communities(self, max_iterations: int = 30) -> list[dict[str, object]]:
        """Weighted label propagation, asynchronous in sorted node order.

        Each entity starts with its own label. Repeatedly, an entity adopts
        the neighbour label with the greatest total edge weight; ties go to
        the smallest label, so the result is fully deterministic. Isolated
        entities (no sentence-level relationship) form singleton
        communities rather than being dropped.
        """
        labels = {entity: entity for entity in self.entities}
        for _ in range(max_iterations):
            changed = False
            for entity in self.entities:
                neighbours = self.adjacency[entity]
                if not neighbours:
                    continue
                weight_by_label: Counter[str] = Counter()
                for neighbour, edge in neighbours.items():
                    weight_by_label[labels[neighbour]] += int(edge["weight"])
                best_weight = max(weight_by_label.values())
                best_label = min(
                    label for label, weight in weight_by_label.items()
                    if weight == best_weight
                )
                if best_label != labels[entity]:
                    labels[entity] = best_label
                    changed = True
            if not changed:
                break
        groups: dict[str, list[str]] = defaultdict(list)
        for entity in self.entities:
            groups[labels[entity]].append(entity)
        communities = []
        for index, label in enumerate(sorted(groups, key=lambda l: (-len(groups[l]), l))):
            entities = sorted(groups[label])
            communities.append({
                "id": index,
                "label": label,
                "entities": entities,
                "doc_ids": sorted({
                    doc for entity in entities for doc in self.entity_docs[entity]
                }),
                "chunk_ids": sorted({
                    chunk for entity in entities
                    for chunk in self.entity_chunks[entity]
                }),
            })
        return communities

    def _entity_degree(self, entity: str) -> tuple[int, int]:
        neighbours = self.adjacency[entity]
        return len(neighbours), sum(int(e["weight"]) for e in neighbours.values())

    def _summarise_community(self, community: dict[str, object]) -> dict[str, object]:
        """Extractive summary: top entities + cited representative sentences."""
        entities = [str(e) for e in community["entities"]]  # type: ignore[union-attr]
        entity_set = set(entities)
        ranked_entities = sorted(
            entities,
            key=lambda e: (-self._entity_degree(e)[1], -self._entity_degree(e)[0], e),
        )
        candidates: list[tuple[int, int, str, str]] = []
        for chunk_id in community["chunk_ids"]:  # type: ignore[union-attr]
            chunk = self.chunk_by_id[str(chunk_id)]
            for order, sentence in enumerate(split_sentences(chunk.text)):
                mentioned = entity_set & set(extract_entities(sentence))
                if mentioned:
                    score = sum(self._entity_degree(e)[1] for e in mentioned)
                    candidates.append((-len(mentioned), -score, chunk.chunk_id, sentence))
                    # Keep sentence order implicit via chunk/sentence sort.
                    _ = order
        candidates.sort()
        summary_sentences: list[dict[str, object]] = []
        seen_sentences: set[str] = set()
        seen_chunks: Counter[str] = Counter()
        for _neg_count, _neg_score, chunk_id, sentence in candidates:
            if sentence in seen_sentences or seen_chunks[chunk_id] >= 1:
                continue
            seen_sentences.add(sentence)
            seen_chunks[chunk_id] += 1
            summary_sentences.append({
                "sentence": sentence,
                "citation": chunk_id,
                "doc_id": self.chunk_by_id[chunk_id].doc_id,
                "entities": sorted(entity_set & set(extract_entities(sentence))),
            })
            if len(summary_sentences) == 3:
                break
        return {
            "community_id": community["id"],
            "label": community["label"],
            "top_entities": ranked_entities[:8],
            "entities": entities,
            "doc_ids": community["doc_ids"],
            "chunk_ids": community["chunk_ids"],
            "summary_sentences": summary_sentences,
            "summary": " ".join(
                f"{s['sentence']} [{s['citation']}]" for s in summary_sentences
            ),
        }

    # -- graph export -------------------------------------------------------
    def graph_dict(self) -> dict[str, object]:
        nodes = []
        for entity in self.entities:
            degree, weighted = self._entity_degree(entity)
            nodes.append({
                "id": entity,
                "type": "entity",
                "aliases": ENTITY_LEXICON[entity],
                "degree": degree,
                "weighted_degree": weighted,
                "community_id": self.entity_community[entity],
                "chunk_ids": sorted(self.entity_chunks[entity]),
                "doc_ids": sorted(self.entity_docs[entity]),
            })
        for chunk in self.chunks:
            nodes.append({
                "id": chunk.chunk_id,
                "type": "chunk",
                "doc_id": chunk.doc_id,
                "title": chunk.title,
                "entities": self.chunk_entities[chunk.chunk_id],
            })
        mention_edges = [
            {"source": chunk_id, "target": entity, "relation_types": ["mentions"]}
            for chunk_id in sorted(self.chunk_entities)
            for entity in self.chunk_entities[chunk_id]
        ]
        return {
            "method": {
                "extraction": "documented entity lexicon + sentence co-occurrence; "
                              "no LLM extraction",
                "relationship_labels": "cue-word rules per sentence, default co_occurs_with",
                "community_detection": "deterministic weighted label propagation, "
                                       "sorted asynchronous updates, smallest-label tie-break",
                "summaries": "extractive representative sentences with chunk citations",
            },
            "stats": self.graph_stats(),
            "nodes": nodes,
            "edges": self.edges,
            "mention_edges": mention_edges,
            "communities": self.communities,
            "community_summaries": self.community_summaries,
        }

    def graph_stats(self) -> dict[str, object]:
        degrees = [self._entity_degree(e)[0] for e in self.entities]
        return {
            "entity_nodes": len(self.entities),
            "chunk_nodes": len(self.chunks),
            "relationship_edges": len(self.edges),
            "mention_edges": sum(len(v) for v in self.chunk_entities.values()),
            "communities": len(self.communities),
            "community_sizes": [len(c["entities"]) for c in self.communities],  # type: ignore[arg-type]
            "isolated_entities": [
                e for e in self.entities if not self.adjacency[e]
            ],
            "max_degree": max(degrees) if degrees else 0,
            "top_entities_by_weighted_degree": [
                {"entity": e, "weighted_degree": self._entity_degree(e)[1],
                 "degree": self._entity_degree(e)[0]}
                for e in sorted(
                    self.entities,
                    key=lambda x: (-self._entity_degree(x)[1], x),
                )[:10]
            ],
        }

    # -- routing ------------------------------------------------------------
    def route(self, question: str, matched: list[str]) -> str:
        lowered = question.lower()
        if any(cue in lowered for cue in GLOBAL_CUES):
            return "global"
        if len(matched) >= 3:
            return "global"
        return "local"

    def _neighbours(self, matched: list[str], hops: int) -> tuple[set[str], list[dict[str, object]]]:
        """Breadth-first neighbourhood traversal with edge provenance."""
        seen = set(matched)
        frontier = set(matched)
        traversed: list[dict[str, object]] = []
        traversed_keys: set[tuple[str, str]] = set()
        for hop in range(1, hops + 1):
            next_frontier: set[str] = set()
            for entity in sorted(frontier):
                for neighbour in sorted(self.adjacency.get(entity, {})):
                    edge = self.adjacency[entity][neighbour]
                    key = tuple(sorted((entity, neighbour)))
                    if key not in traversed_keys:
                        traversed_keys.add(key)
                        traversed.append({
                            "hop": hop,
                            "source": entity,
                            "target": neighbour,
                            "weight": edge["weight"],
                            "relation_types": edge["relation_types"],
                            "chunk_ids": edge["chunk_ids"],
                        })
                    if neighbour not in seen:
                        seen.add(neighbour)
                        next_frontier.add(neighbour)
            frontier = next_frontier
            if not frontier:
                break
        return seen - set(matched), traversed

    def _rank_chunks(
        self, question: str, matched: list[str], neighbours: set[str],
        community_ids: set[int], top_k: int,
    ) -> list[dict[str, object]]:
        tfidf_scores = {
            str(item["chunk_id"]): float(item["score"])
            for item in self.index.search(question, top_k=len(self.chunks))
        }
        ranked = []
        for chunk in self.chunks:
            entities = set(self.chunk_entities[chunk.chunk_id])
            matched_here = entities & set(matched)
            neighbours_here = entities & neighbours
            community_here = {
                self.entity_community[e] for e in entities
            } & community_ids
            score = (
                tfidf_scores.get(chunk.chunk_id, 0.0)
                + 0.30 * min(len(matched_here), 2)
                + 0.04 * min(len(neighbours_here), 3)
                + 0.04 * len(community_here)
            )
            ranked.append({
                "chunk_id": chunk.chunk_id,
                "doc_id": chunk.doc_id,
                "title": chunk.title,
                "text": chunk.text,
                "score": round(score, 4),
                "tfidf_score": round(tfidf_scores.get(chunk.chunk_id, 0.0), 4),
                "matched_entities": sorted(matched_here),
                "neighbour_entities": sorted(neighbours_here),
                "community_ids": sorted({
                    self.entity_community[e] for e in entities
                }),
            })
        ranked.sort(key=lambda item: (-float(item["score"]), str(item["chunk_id"])))
        # Document diversification: relationship questions need evidence
        # from several documents, so select at most one chunk per document
        # first; duplicates only fill remaining slots if needed.
        selected: list[dict[str, object]] = []
        selected_docs: set[str] = set()
        for item in ranked:
            if str(item["doc_id"]) in selected_docs:
                continue
            selected.append(item)
            selected_docs.add(str(item["doc_id"]))
            if len(selected) == top_k:
                return selected
        for item in ranked:
            if item not in selected:
                selected.append(item)
            if len(selected) == top_k:
                break
        return selected

    def _rank_communities(
        self, question: str, matched: list[str]
    ) -> list[dict[str, object]]:
        query_terms = set(tokenize(question))
        ranked = []
        for summary in self.community_summaries:
            entities = set(summary["entities"])  # type: ignore[arg-type]
            summary_terms = set(tokenize(str(summary["summary"])))
            theme_question = any(
                cue in question.lower()
                for cue in ("themes", "theme", "overall", "across the corpus",
                            "main ideas", "summarise", "summarize")
            )
            if theme_question:
                # Corpus-wide questions should surface broad, well-connected
                # communities, not only the one containing a matched word.
                score = (
                    0.35 * len(query_terms & summary_terms)
                    + 0.12 * len(entities)
                    + 0.02 * sum(self._entity_degree(e)[1] for e in entities)
                )
            else:
                score = (
                    3.0 * len(entities & set(matched))
                    + 0.25 * len(query_terms & summary_terms)
                    + 0.05 * len(entities)
                )
            ranked.append({**summary, "community_score": round(score, 4)})
        ranked.sort(key=lambda s: (-float(s["community_score"]), int(s["community_id"])))
        return ranked

    def answer(self, question: str, top_k: int = 3) -> dict[str, object]:
        matched = extract_entities(question)
        route = self.route(question, matched)
        hops = 2 if route == "global" or len(matched) < 2 else 1
        neighbours, traversed = self._neighbours(matched, hops=hops)
        ranked_communities = self._rank_communities(question, matched)
        if route == "global":
            # Global search reads community summaries first. Communities
            # containing matched entities rank highest; a corpus-wide
            # question with no matched entity falls back to the largest,
            # most-connected communities.
            used_communities = ranked_communities[:3]
        else:
            used_ids = {self.entity_community[e] for e in matched}
            used_communities = [
                s for s in ranked_communities
                if int(s["community_id"]) in used_ids
            ][:3]
        community_ids = {int(s["community_id"]) for s in used_communities}
        retrieved = self._rank_chunks(
            question, matched, neighbours, community_ids, top_k=top_k
        )

        trace: dict[str, object] = {
            "route": route,
            "matched_entities": matched,
            "neighbour_entities": sorted(neighbours),
            "traversed_edges": traversed,
            "communities_used": [
                {
                    "community_id": s["community_id"],
                    "label": s["label"],
                    "top_entities": s["top_entities"],
                    "community_score": s["community_score"],
                }
                for s in used_communities
            ],
            "hops": hops,
        }
        expansion = " ".join(
            [question]
            + matched
            + [alias for entity in matched for alias in ENTITY_LEXICON[entity]]
            + sorted(neighbours)
        )
        base = {
            "question": question,
            "retrieved": retrieved,
            "graph_trace": trace,
            "route": route,
            "matched_entities": matched,
            "query_variants": [question, expansion],
        }

        query_terms = set(tokenize(question))
        evidence_terms: set[str] = set()
        for item in retrieved:
            evidence_terms.update(tokenize(str(item["text"])))
        coverage = (
            len(query_terms & evidence_terms) / len(query_terms)
            if query_terms else 0.0
        )
        top_tfidf = max(
            (float(item["tfidf_score"]) for item in retrieved), default=0.0
        )
        # Refusal gate: graph evidence must be anchored in matched entities
        # or strong TF-IDF evidence. A global theme question is allowed to
        # answer from communities even with no single matched entity, but
        # only when its wording actually asks for corpus themes.
        theme_question = any(
            cue in question.lower()
            for cue in ("themes", "theme", "overall", "across the corpus",
                        "main ideas", "summarise", "summarize")
        )
        anchored = bool(matched) or theme_question
        if not anchored or (top_tfidf < 0.12 and not matched):
            return {**base, "answer": REFUSAL, "refused": True,
                    "citations": [], "partial": False,
                    "term_coverage": round(coverage, 4)}

        # Sentence selection: prefer one strong sentence per retrieved
        # chunk first (document diversity matters for relationship
        # questions), then fill from community summaries on global route.
        focus_terms = set(query_terms)
        for entity in matched:
            focus_terms.update(tokenize(entity))
            for alias in ENTITY_LEXICON[entity]:
                focus_terms.update(tokenize(alias))
        grading_terms = set(tokenize(expansion))
        graded = [
            self.evidence_grader.evaluate_chunk(
                question, item, source="primary", grading_terms=grading_terms
            )
            for item in retrieved
        ]
        verdict_by_chunk = {
            str(g["chunk_id"]): str(g["verdict"]) for g in graded
        }
        trace["evidence_verdicts"] = [
            {"chunk_id": g["chunk_id"], "verdict": g["verdict"],
             "confidence": g["confidence"]}
            for g in graded
        ]
        candidates: list[tuple[int, int, int, str, str]] = []
        for rank, item in enumerate(retrieved):
            if verdict_by_chunk.get(str(item["chunk_id"])) == "Incorrect":
                continue
            for order, sentence in enumerate(split_sentences(str(item["text"]))):
                sentence_entities = set(extract_entities(sentence))
                overlap = len(focus_terms & set(tokenize(sentence)))
                entity_hits = len(sentence_entities & (set(matched) | neighbours))
                score = overlap + 2 * entity_hits
                if score:
                    candidates.append(
                        (rank, -score, order, sentence, str(item["chunk_id"]))
                    )
        candidates.sort(key=lambda c: (c[0], c[1], c[2]))
        chosen: list[tuple[str, str]] = []
        seen_sentences: set[str] = set()
        used_chunks: set[str] = set()
        used_docs: set[str] = set()
        # First pass: best sentence from each retrieved chunk.
        for rank, _neg, _order, sentence, chunk_id in candidates:
            doc_id = self.chunk_by_id[chunk_id].doc_id
            if chunk_id in used_chunks or doc_id in used_docs \
                    or sentence in seen_sentences:
                continue
            # Only take a chunk's sentence if it mentions a matched or
            # neighbouring entity, or overlaps the question strongly.
            sentence_entities = set(extract_entities(sentence))
            if not theme_question and not (sentence_entities & set(matched)) \
                    and -_neg < 5:
                continue
            chosen.append((sentence, chunk_id))
            seen_sentences.add(sentence)
            used_chunks.add(chunk_id)
            used_docs.add(doc_id)
            if len(chosen) == 3:
                break
        # Global route: add community-summary sentences for breadth.
        if route == "global" and len(chosen) < 3:
            for summary in used_communities:
                for entry in summary["summary_sentences"]:  # type: ignore[union-attr]
                    sentence = str(entry["sentence"])
                    entry_doc = str(entry["doc_id"])
                    graded_entry = self.evidence_grader.evaluate_chunk(
                        question,
                        {"chunk_id": entry["citation"], "doc_id": entry_doc,
                         "title": self.chunk_by_id[str(entry["citation"])].title,
                         "text": self.chunk_by_id[str(entry["citation"])].text,
                         "score": 0.25},
                        source="primary", grading_terms=grading_terms,
                    )
                    if sentence in seen_sentences or entry_doc in used_docs:
                        continue
                    if not theme_question and graded_entry["verdict"] == "Incorrect":
                        continue
                    chosen.append((sentence, str(entry["citation"])))
                    seen_sentences.add(sentence)
                    used_docs.add(entry_doc)
                    if len(chosen) == 3:
                        break
                if len(chosen) == 3:
                    break
        if not chosen:
            return {**base, "answer": REFUSAL, "refused": True,
                    "citations": [], "partial": False,
                    "term_coverage": round(coverage, 4)}

        answer_terms: set[str] = set()
        for sentence, _cid in chosen:
            answer_terms.update(tokenize(sentence))
        uncovered_markers = (query_terms & UNSUPPORTED_MARKERS) - answer_terms
        # Exact/guaranteed/version-style requests are partial unless the
        # evidence itself covers the marker wording.
        partial = bool(uncovered_markers)
        answer_text = " ".join(f"{s} [{c}]" for s, c in chosen)
        if partial:
            answer_text += " " + PARTIAL_NOTE
        return {
            **base,
            "answer": answer_text,
            "refused": False,
            "citations": sorted({c for _s, c in chosen}),
            "partial": partial,
            "term_coverage": round(coverage, 4),
        }


def _score_system(answer_fn, questions, grader: CorrectiveRAG, top_k: int = 3):
    """Same scoring shape as Project 5, plus relationship success.

    Unsupported sentences use Project 5's deterministic evaluator for
    every system. Relationship success (relationship set only) means:
    answered, at least three quarters of relevant documents retrieved in top-k, and citations
    covering at least two relevant documents.
    """
    in_scope = [q for q in questions if q["relevant"]]
    out_scope = [q for q in questions if not q["relevant"]]
    recalls, hits, answered, rows = [], [], 0, []
    unsupported_total = sentence_total = 0
    relationship_successes = 0
    route_counts: Counter[str] = Counter()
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
        if result.get("route"):
            route_counts[str(result["route"])] += 1
        cited_docs = {
            cid.split("#")[0] for cid in result.get("citations", [])  # type: ignore[union-attr]
        }
        row = {
            "question": question,
            "relevant_docs": sorted(relevant),
            "retrieved_docs": sorted(retrieved_docs),
            "cited_docs": sorted(cited_docs),
            "refused": result["refused"],
            "partial": bool(result.get("partial", False)),
            "unsupported_sentences": unsupported,
            "answer_sentences": sentences,
            "route": result.get("route"),
        }
        if relevant:
            recall = len(relevant & retrieved_docs) / len(relevant)
            hit = 1.0 if relevant & retrieved_docs else 0.0
            recalls.append(recall)
            hits.append(hit)
            answered += 0 if result["refused"] else 1
            success = bool(
                not result["refused"]
                and recall >= 0.75
                and len(relevant & cited_docs) >= 2
            )
            relationship_successes += 1 if success else 0
            row[f"recall_at_{top_k}"] = round(recall, 4)
            row["hit"] = bool(hit)
            row["relationship_success"] = success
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
        "relationship_success_rate": (
            round(relationship_successes / len(in_scope), 4) if in_scope else None
        ),
        "route_distribution": dict(sorted(route_counts.items())),
        "rows": rows,
    }


def evaluate(top_k: int = 3) -> dict[str, object]:
    grader = CorrectiveRAG()
    graph = GraphRAG()
    systems = {
        "naive": NaiveRAG().answer,
        "multi_query": MultiQueryRAG().answer,
        "hybrid": HybridSearchRAG().answer,
        "self_rag": SelfRAG().answer,
        "corrective": grader.answer,
        "graphrag": graph.answer,
    }
    sets = {
        "combined_set": HARDER_QUESTIONS + EXACT_TERM_QUESTIONS,
        "reflection_set": REFLECTION_QUESTIONS,
        "fallback_set": FALLBACK_QUESTIONS,
        "relationship_set": RELATIONSHIP_QUESTIONS,
        "grand_total_set": (
            HARDER_QUESTIONS + EXACT_TERM_QUESTIONS + REFLECTION_QUESTIONS
            + FALLBACK_QUESTIONS + RELATIONSHIP_QUESTIONS
        ),
    }
    result: dict[str, object] = {
        "corpus_documents": len(CORPUS),
        "chunks": len(graph.chunks),
        "top_k": top_k,
        "graph": {
            "type": "deterministic lexicon extraction + sentence co-occurrence; "
                    "label-propagation communities; extractive summaries; "
                    "no LLM extraction, primary corpus only",
            "stats": graph.graph_stats(),
            "routing": "global cues or >=3 matched entities -> global "
                       "(community summaries + neighbourhood); otherwise local",
            "relationship_success_definition": "answered, recall@3 >= 0.75, and "
                                               "citations covering >=2 relevant documents",
            "unsupported_note": "unsupported-sentence rate uses Project 5's "
                                "deterministic evaluator for every system",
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
    system = GraphRAG()
    metrics = evaluate(top_k=3)
    examples = [
        system.answer(
            "How do bias, variance, overfitting and regularisation connect?"
        ),
        system.answer(
            "Across the corpus, what are the main themes connecting model "
            "quality, evaluation and deployment?"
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
    (outputs / "graph.json").write_text(
        json.dumps(system.graph_dict(), indent=2) + "\n", encoding="utf-8"
    )

    stats = system.graph_stats()
    print("GraphRAG demo (deterministic graph, no API keys)")
    print(
        f"Graph: {stats['entity_nodes']} entities, "
        f"{stats['relationship_edges']} relationship edges, "
        f"{stats['mention_edges']} mention edges, "
        f"{stats['communities']} communities {stats['community_sizes']}"
    )
    for example in examples:
        trace = example["graph_trace"]  # type: ignore[assignment]
        print(f"\nQ: {example['question']}")
        print(f"  route: {trace['route']} | matched: {trace['matched_entities']}")
        print(f"  neighbours: {trace['neighbour_entities'][:10]}")
        print(f"  communities: {trace['communities_used']}")
        print(f"A: {example['answer']}")
        print(f"Refused: {example['refused']} | partial: {example['partial']} | "
              f"citations: {example['citations']}")
    print("\nEvaluation (same primary corpus, documented sets, top-k=3)")
    for set_name in ("combined_set", "reflection_set", "fallback_set",
                     "relationship_set", "grand_total_set"):
        print(f"[{set_name}]")
        for name in ("naive", "multi_query", "hybrid", "self_rag",
                     "corrective", "graphrag"):
            s = metrics[set_name][name]  # type: ignore[index]
            print(
                f"- {name}: recall@3 {s['recall_at_3']}, hit {s['hit_rate']}, "
                f"answered {s['in_scope_answered_rate']}, "
                f"refusal {s['out_of_scope_refusal_rate']}, "
                f"unsupported {s['unsupported_sentence_rate']}, "
                f"relationship-success {s['relationship_success_rate']}"
            )
    print(f"\nWrote {outputs / 'metrics.json'}")
    print(f"Wrote {outputs / 'examples.json'}")
    print(f"Wrote {outputs / 'graph.json'}")


if __name__ == "__main__":
    main()
