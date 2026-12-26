"""Hybrid Search RAG from scratch, Python standard library only.

Idea: TF-IDF cosine (Project 1's vector-style retrieval) and BM25 keyword
retrieval fail differently. TF-IDF normalises every chunk to unit length,
so a short chunk mentioning a term once can outrank a longer chunk that
discusses it in depth. BM25 saturates term frequency and normalises by
chunk length relative to the average, which makes exact terms, acronyms
and code-like tokens (L1, L2, AUC, PR) behave more predictably.

This project runs both retrievers over the same chunks and fuses the two
ranked lists with Reciprocal Rank Fusion (RRF), the same fusion Project 2
used across query variants. No LLM, no paid APIs, no API keys.

Honesty note: Project 1's "vector" retrieval is TF-IDF, not a learned
embedding model, so both retrievers here are lexical. The comparison
therefore isolates ranking-function behaviour (cosine vs BM25), not
semantic search. A real hybrid system usually pairs BM25 with dense
embeddings; the fusion and evaluation machinery would stay the same.
"""

from __future__ import annotations

import importlib.util
import json
import math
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

CORPUS = naive.CORPUS
REFUSAL = naive.REFUSAL
tokenize = naive.tokenize
split_sentences = naive.split_sentences
NaiveRAG = naive.NaiveRAG
MultiQueryRAG = multi.MultiQueryRAG
HARDER_QUESTIONS = multi.HARDER_QUESTIONS

# Exact-term / acronym / code-like questions. These use the precise tokens
# a practitioner would type (L1, L2, PR AUC, target encoders, stratified),
# sometimes surrounded by words that pull TF-IDF toward the wrong chunk.
# Documented in README; all three systems are measured on them.
EXACT_TERM_QUESTIONS: list[dict[str, object]] = [
    {"question": "L1 coefficients exactly zero: which penalty does that?", "relevant": ["regularisation"]},
    {"question": "L2 correlated features stabilises coefficients smoothly: true?", "relevant": ["regularisation"]},
    {"question": "PR AUC confusion matrix rare positive class: what should I inspect?", "relevant": ["class-imbalance"]},
    {"question": "Reliability plots calibration error held-out scores probabilities", "relevant": ["calibration"]},
    {"question": "Target encoders imputers scalers inside each training fold: why?", "relevant": ["data-leakage"]},
    {"question": "Stratified grouped time-based folds: which split when?", "relevant": ["cross-validation"]},
    {"question": "Early stopping feature selection representative data controls", "relevant": ["overfitting"]},
    {"question": "ROC AUC random positive higher score random negative probability", "relevant": ["roc-auc"]},
    {"question": "Recall at k hit rate top k passages retrieved evidence", "relevant": ["rag-evaluation"]},
    {"question": "Large-unit feature dominate distance gradient updates scaler", "relevant": ["feature-scaling"]},
    {"question": "AUC ranking thresholds calibrated probabilities rare positives", "relevant": ["roc-auc", "calibration"]},
    {"question": "Chunk identifiers cited inspected passages dilute context", "relevant": ["chunking"]},
    {"question": "What is the capital of France?", "relevant": []},
    {"question": "How do I bake sourdough bread at home?", "relevant": []},
]

# Fusion parameters, documented rather than tuned on the test set:
# equal weights because neither retriever is trusted more a priori;
# RRF k=60 is the standard constant also used in Project 2.
RRF_K = 60
BM25_WEIGHT = 1.0
TFIDF_WEIGHT = 1.0
PER_RETRIEVER_K = 10


class BM25Index:
    """Okapi BM25 over the same chunks and tokens as Project 1's TF-IDF.

    score(q, d) = sum over query terms of
        idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b*|d|/avgdl))

    k1 controls term-frequency saturation (repeated terms help less and
    less); b controls how strongly long chunks are penalised.
    """

    def __init__(self, chunks, k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.doc_tokens = [
            tokenize(f"{chunk.title}. {chunk.text}") for chunk in chunks
        ]
        self.doc_lengths = [len(tokens) for tokens in self.doc_tokens]
        self.avgdl = (
            sum(self.doc_lengths) / len(self.doc_lengths)
            if self.doc_lengths
            else 0.0
        )
        document_frequency: Counter[str] = Counter()
        for tokens in self.doc_tokens:
            document_frequency.update(set(tokens))
        total = len(chunks)
        # Robertson IDF with +0.5 smoothing, floored at a small positive
        # value so very common terms never subtract from the score.
        self.idf = {
            term: max(
                math.log(1.0 + (total - df + 0.5) / (df + 0.5)), 0.01
            )
            for term, df in document_frequency.items()
        }
        self.term_freqs = [Counter(tokens) for tokens in self.doc_tokens]

    def search(self, query: str, top_k: int = 3) -> list[dict[str, object]]:
        query_terms = tokenize(query)
        scored: list[tuple[float, object]] = []
        for chunk, freqs, length in zip(
            self.chunks, self.term_freqs, self.doc_lengths
        ):
            score = 0.0
            for term in query_terms:
                tf = freqs.get(term, 0)
                if tf == 0 or term not in self.idf:
                    continue
                denominator = tf + self.k1 * (
                    1.0 - self.b + self.b * (length / self.avgdl if self.avgdl else 1.0)
                )
                score += self.idf[term] * (tf * (self.k1 + 1.0)) / denominator
            scored.append((score, chunk))
        scored.sort(key=lambda item: (-item[0], item[1].chunk_id))
        return [
            {
                "chunk_id": chunk.chunk_id,
                "doc_id": chunk.doc_id,
                "title": chunk.title,
                "text": chunk.text,
                "score": round(score, 4),
            }
            for score, chunk in scored[:top_k]
        ]


def fuse_rankings(
    bm25_ranked: list[dict[str, object]],
    tfidf_ranked: list[dict[str, object]],
    rrf_k: int = RRF_K,
    bm25_weight: float = BM25_WEIGHT,
    tfidf_weight: float = TFIDF_WEIGHT,
) -> list[dict[str, object]]:
    """Weighted Reciprocal Rank Fusion of the two retrievers' lists.

    RRF uses ranks, not raw scores, so BM25's unbounded scores and
    TF-IDF's 0-1 cosines never need calibrating against each other.
    Zero-score entries are ignored: a retriever that found no matching
    term must not vote.
    """
    fused: dict[str, dict[str, object]] = {}
    for source, ranked, weight in (
        ("bm25", bm25_ranked, bm25_weight),
        ("tfidf", tfidf_ranked, tfidf_weight),
    ):
        for rank, item in enumerate(ranked, start=1):
            if float(item["score"]) <= 0.0:
                continue
            chunk_id = str(item["chunk_id"])
            entry = fused.setdefault(
                chunk_id,
                {
                    **item,
                    "rrf_score": 0.0,
                    "bm25_rank": None,
                    "tfidf_rank": None,
                    "bm25_score": 0.0,
                    "tfidf_score": 0.0,
                },
            )
            entry["rrf_score"] = float(entry["rrf_score"]) + weight / (
                rrf_k + rank
            )
            entry[f"{source}_rank"] = rank
            entry[f"{source}_score"] = float(item["score"])
    results = sorted(
        fused.values(),
        key=lambda e: (-float(e["rrf_score"]), str(e["chunk_id"])),
    )
    for entry in results:
        entry["rrf_score"] = round(float(entry["rrf_score"]), 6)
        entry["score"] = entry["rrf_score"]
    return results


class HybridSearchRAG:
    """BM25 + TF-IDF retrieval, RRF fusion, cited extractive answer."""

    def __init__(
        self,
        corpus=None,
        min_tfidf_score: float = 0.12,
        min_term_coverage: float = 0.34,
        min_bm25_score: float = 2.0,
    ) -> None:
        self.baseline = NaiveRAG(corpus=corpus)
        self.chunks = self.baseline.chunks
        self.tfidf_index = self.baseline.index
        self.bm25_index = BM25Index(self.chunks)
        self.min_tfidf_score = min_tfidf_score
        self.min_term_coverage = min_term_coverage
        self.min_bm25_score = min_bm25_score

    def retrieve(
        self, question: str, top_k: int = 3, per_retriever_k: int = PER_RETRIEVER_K
    ) -> dict[str, object]:
        bm25_ranked = self.bm25_index.search(question, top_k=per_retriever_k)
        tfidf_ranked = self.tfidf_index.search(question, top_k=per_retriever_k)
        fused = fuse_rankings(bm25_ranked, tfidf_ranked)
        return {
            "bm25": bm25_ranked,
            "tfidf": tfidf_ranked,
            "fused": fused[:top_k],
        }

    def answer(self, question: str, top_k: int = 3) -> dict[str, object]:
        ranking = self.retrieve(question, top_k=top_k)
        retrieved = ranking["fused"]  # type: ignore[assignment]
        query_terms = set(tokenize(question))
        evidence_terms: set[str] = set()
        for item in retrieved:  # type: ignore[union-attr]
            evidence_terms.update(tokenize(str(item["text"])))
        coverage = (
            len(query_terms & evidence_terms) / len(query_terms)
            if query_terms
            else 0.0
        )
        top_tfidf = max(
            (float(i["tfidf_score"]) for i in retrieved), default=0.0  # type: ignore[union-attr]
        )
        top_bm25 = max(
            (float(i["bm25_score"]) for i in retrieved), default=0.0  # type: ignore[union-attr]
        )
        # Refusal gate: answer only if at least one retriever is confident.
        # TF-IDF confidence reuses Project 1's gates; BM25 confidence needs
        # a strong absolute score (roughly one rare exact term, or several
        # matching terms) plus the same coverage floor.
        tfidf_confident = (
            top_tfidf >= self.min_tfidf_score
            and coverage >= self.min_term_coverage
        )
        bm25_confident = (
            top_bm25 >= self.min_bm25_score
            and coverage >= self.min_term_coverage
        )
        base = {
            "question": question,
            "retrieved": retrieved,
            "bm25_top": ranking["bm25"][:3],  # type: ignore[index]
            "tfidf_top": ranking["tfidf"][:3],  # type: ignore[index]
            "top_tfidf_score": round(top_tfidf, 4),
            "top_bm25_score": round(top_bm25, 4),
            "term_coverage": round(coverage, 4),
        }
        if not retrieved or not (tfidf_confident or bm25_confident):
            return {**base, "answer": REFUSAL, "refused": True, "citations": []}

        candidates: list[tuple[int, int, int, str, str]] = []
        for rank, item in enumerate(retrieved):  # type: ignore[union-attr]
            for order, sentence in enumerate(split_sentences(str(item["text"]))):
                overlap = len(query_terms & set(tokenize(sentence)))
                if overlap:
                    candidates.append(
                        (rank, -overlap, order, sentence, str(item["chunk_id"]))
                    )
        candidates.sort(key=lambda c: (c[0], c[1], c[2]))
        chosen: list[tuple[str, str]] = []
        seen: set[str] = set()
        for _, _, _, sentence, chunk_id in candidates:
            if sentence not in seen:
                chosen.append((sentence, chunk_id))
                seen.add(sentence)
            if len(chosen) == 3:
                break
        if not chosen:
            return {**base, "answer": REFUSAL, "refused": True, "citations": []}
        return {
            **base,
            "answer": " ".join(f"{s} [{c}]" for s, c in chosen),
            "refused": False,
            "citations": sorted({c for _, c in chosen}),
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
        recalls.append(recall)
        hits.append(hit)
        answered += 0 if result["refused"] else 1
        rows.append(
            {
                "question": item["question"],
                "relevant_docs": sorted(relevant),
                "retrieved_docs": sorted(retrieved_docs),
                f"recall_at_{top_k}": round(recall, 4),
                "hit": bool(hit),
                "refused": result["refused"],
            }
        )
    correct_refusals = 0
    for item in out_scope:
        result = answer_fn(str(item["question"]), top_k=top_k)
        correct_refusals += 1 if result["refused"] else 0
        rows.append(
            {
                "question": item["question"],
                "relevant_docs": [],
                "retrieved_docs": [str(h["doc_id"]) for h in result["retrieved"]],
                "refused": result["refused"],
            }
        )
    return {
        f"recall_at_{top_k}": round(sum(recalls) / len(recalls), 4),
        "hit_rate": round(sum(hits) / len(hits), 4),
        "in_scope_answered_rate": round(answered / len(in_scope), 4),
        "out_of_scope_refusal_rate": round(
            correct_refusals / len(out_scope), 4
        ),
        "rows": rows,
    }


def evaluate(top_k: int = 3) -> dict[str, object]:
    """Naive vs Multi-Query vs Hybrid on documented question sets."""
    systems = {
        "naive": NaiveRAG().answer,
        "multi_query": MultiQueryRAG().answer,
        "hybrid": HybridSearchRAG().answer,
    }
    sets = {
        "harder_paraphrase_set": HARDER_QUESTIONS,
        "exact_term_set": EXACT_TERM_QUESTIONS,
        "combined_set": HARDER_QUESTIONS + EXACT_TERM_QUESTIONS,
    }
    result: dict[str, object] = {
        "corpus_documents": len(CORPUS),
        "chunks": len(NaiveRAG().chunks),
        "top_k": top_k,
        "fusion": {
            "method": "weighted Reciprocal Rank Fusion",
            "rrf_k": RRF_K,
            "bm25_weight": BM25_WEIGHT,
            "tfidf_weight": TFIDF_WEIGHT,
            "per_retriever_k": PER_RETRIEVER_K,
            "bm25_k1": 1.5,
            "bm25_b": 0.75,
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
            system_name: _score_system(answer_fn, questions, top_k)
            for system_name, answer_fn in systems.items()
        }
    return result


def main() -> None:
    hybrid = HybridSearchRAG()
    metrics = evaluate(top_k=3)
    examples = [
        hybrid.answer("L1 coefficients exactly zero: which penalty does that?"),
        hybrid.answer("AUC ranking thresholds calibrated probabilities rare positives"),
        hybrid.answer(
            "For rare disease screening, should we fear false alarms or missed cases more?"
        ),
        hybrid.answer("What is the capital of France?"),
    ]
    outputs = Path(__file__).resolve().parent.parent / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)
    (outputs / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    (outputs / "examples.json").write_text(
        json.dumps(examples, indent=2) + "\n", encoding="utf-8"
    )

    print("Hybrid Search RAG demo (Python standard library only, no API keys)")
    for example in examples:
        print(f"\nQ: {example['question']}")
        print("BM25 top-3:  " + ", ".join(
            f"{h['chunk_id']} ({h['score']})" for h in example["bm25_top"]  # type: ignore[union-attr]
        ))
        print("TF-IDF top-3:" + ", ".join(
            f" {h['chunk_id']} ({h['score']})" for h in example["tfidf_top"]  # type: ignore[union-attr]
        ))
        print("Fused top-3: " + ", ".join(
            f"{h['chunk_id']} (bm25#{h['bm25_rank']}, tfidf#{h['tfidf_rank']})"
            for h in example["retrieved"]  # type: ignore[union-attr]
        ))
        print(f"A: {example['answer']}")
        print(f"Refused: {example['refused']} | citations: {example['citations']}")
    print("\nEvaluation (same corpus, documented sets, top-k=3)")
    for set_name in ("harder_paraphrase_set", "exact_term_set", "combined_set"):
        print(f"[{set_name}]")
        for system_name in ("naive", "multi_query", "hybrid"):
            s = metrics[set_name][system_name]  # type: ignore[index]
            print(
                f"- {system_name}: recall@3 {s['recall_at_3']}, hit {s['hit_rate']}, "
                f"answered {s['in_scope_answered_rate']}, "
                f"refusal {s['out_of_scope_refusal_rate']}"
            )
    print(f"\nWrote {outputs / 'metrics.json'}")
    print(f"Wrote {outputs / 'examples.json'}")


if __name__ == "__main__":
    main()
