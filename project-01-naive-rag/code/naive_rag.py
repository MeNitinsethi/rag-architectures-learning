"""Naive RAG from scratch, using only the Python standard library.

Pipeline: original corpus -> chunks -> TF-IDF vectors -> cosine top-k
retrieval -> extractive, cited answer (or an honest refusal).

This is a learning project. There is no LLM and no external API: the
"answer" is assembled only from retrieved sentences, so every claim can
be traced to a chunk ID.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "between", "by", "do", "does", "for",
    "from", "how", "i", "in", "is", "it", "of", "on", "or", "should",
    "the", "to", "what", "when", "why", "with", "you", "your",
}

# Original Unwrapping AI / ML-interview teaching notes, written for this
# project. Short documents are deliberate: retrieval quality is easier to
# inspect when every chunk can be read by a human.
CORPUS: list[dict[str, str]] = [
    {
        "id": "bias-variance",
        "title": "Bias and variance",
        "text": (
            "Bias is error from overly simple assumptions, so a high-bias model "
            "underfits both training and unseen data. Variance is error from "
            "sensitivity to the particular training sample, so a high-variance "
            "model can memorise noise and generalise poorly. In an interview, "
            "connect the diagnosis to evidence: similar train and validation "
            "error suggests bias, while a large gap suggests variance."
        ),
    },
    {
        "id": "overfitting",
        "title": "Overfitting controls",
        "text": (
            "Overfitting means the model learns noise or accidental patterns "
            "that do not repeat in new data. Useful controls include more "
            "representative data, simpler models, regularisation, early "
            "stopping, feature selection, and honest validation. Adding model "
            "capacity without better validation usually makes the problem worse."
        ),
    },
    {
        "id": "precision-recall",
        "title": "Precision and recall",
        "text": (
            "Precision asks: of the cases the model flagged positive, how many "
            "were truly positive? Recall asks: of all truly positive cases, "
            "how many did the model find? Choose the operating threshold from "
            "the cost of a false alarm versus the cost of a missed case, not "
            "from accuracy alone."
        ),
    },
    {
        "id": "roc-auc",
        "title": "ROC AUC",
        "text": (
            "ROC AUC measures ranking quality across thresholds: it estimates "
            "the probability that a random positive case receives a higher "
            "score than a random negative case. AUC does not tell you whether "
            "predicted probabilities are calibrated, and it can look optimistic "
            "when positives are extremely rare. Report a threshold-based metric "
            "for the actual decision as well."
        ),
    },
    {
        "id": "data-leakage",
        "title": "Data leakage",
        "text": (
            "Data leakage happens when training uses information that would not "
            "be available at prediction time, or when test data influences any "
            "fitting decision. Fit imputers, scalers, feature selectors, and "
            "target encoders inside each training fold. Suspiciously perfect "
            "validation scores are a reason to audit leakage before celebrating."
        ),
    },
    {
        "id": "cross-validation",
        "title": "Cross-validation",
        "text": (
            "Cross-validation estimates generalisation by repeatedly training "
            "on some folds and evaluating on held-out folds. Use stratified "
            "folds for imbalanced classification, grouped folds when repeated "
            "entities exist, and time-based splits when the future must not "
            "leak into training. The split design should imitate production."
        ),
    },
    {
        "id": "regularisation",
        "title": "Regularisation",
        "text": (
            "Regularisation penalises complexity so the model prefers simpler "
            "explanations unless the data strongly supports extra detail. L1 "
            "can shrink some coefficients exactly to zero, which helps feature "
            "selection. L2 shrinks coefficients smoothly and often stabilises "
            "correlated features. Tune the penalty strength with validation."
        ),
    },
    {
        "id": "feature-scaling",
        "title": "Feature scaling",
        "text": (
            "Feature scaling matters for distance-based and gradient-based "
            "models because a large-unit feature can dominate distance or "
            "updates. Tree models usually do not need scaling because splits "
            "depend on order rather than magnitude. Fit the scaler on training "
            "data only, then apply the same transform to validation and serving."
        ),
    },
    {
        "id": "embeddings",
        "title": "Embeddings",
        "text": (
            "An embedding maps text or another object to a numeric vector so "
            "that related items can be compared geometrically. Similar meaning "
            "should produce nearby vectors, which enables semantic search. "
            "Embedding quality must be tested on the target questions because a "
            "model that works for web text may fail on domain abbreviations."
        ),
    },
    {
        "id": "rag-basics",
        "title": "RAG basics",
        "text": (
            "Retrieval-augmented generation first retrieves relevant passages "
            "from a knowledge source, then asks a generator to answer using "
            "that evidence. The retrieval step grounds the answer and makes "
            "citations possible. If retrieval returns the wrong passages, even "
            "a strong generator can produce a fluent but unsupported answer."
        ),
    },
    {
        "id": "chunking",
        "title": "Chunking for retrieval",
        "text": (
            "Chunking splits documents into retrievable passages. Chunks that "
            "are too large dilute the matching signal and waste context, while "
            "chunks that are too small can lose the sentence that explains a "
            "term. Preserve document and chunk identifiers so every retrieved "
            "passage can be cited and inspected."
        ),
    },
    {
        "id": "rag-evaluation",
        "title": "Evaluating RAG",
        "text": (
            "Evaluate retrieval separately from generation. Recall at k asks "
            "whether the needed evidence appears in the top k retrieved "
            "passages, while hit rate asks whether at least one relevant "
            "passage was found. Then check whether the final answer is "
            "supported by the cited evidence and whether weak-evidence "
            "questions are refused."
        ),
    },
    {
        "id": "class-imbalance",
        "title": "Class imbalance",
        "text": (
            "With severe class imbalance, accuracy can be high even when the "
            "model never finds the rare positive class. Use precision, recall, "
            "PR AUC, and cost-sensitive thresholds, and inspect the confusion "
            "matrix. Resampling or class weights can help training, but the "
            "test set should keep a realistic class distribution."
        ),
    },
    {
        "id": "calibration",
        "title": "Probability calibration",
        "text": (
            "A calibrated model that predicts 0.8 should be correct about "
            "eighty percent of the time among similar cases. Ranking metrics "
            "such as AUC do not guarantee calibration. Check reliability plots "
            "or calibration error on held-out data before using scores as "
            "probabilities for business decisions."
        ),
    },
    {
        "id": "model-drift",
        "title": "Model drift",
        "text": (
            "Model drift occurs when production data or the relationship "
            "between inputs and outcomes changes after deployment. Monitor "
            "input distributions, prediction distributions, delayed labels, "
            "and business outcomes. A retraining trigger should be based on "
            "measured degradation, not only on a calendar."
        ),
    },
]

EVALUATION_QUESTIONS: list[dict[str, object]] = [
    {"question": "What is the difference between bias and variance?", "relevant": ["bias-variance"]},
    {"question": "How can I control overfitting?", "relevant": ["overfitting"]},
    {"question": "When should I choose precision over recall?", "relevant": ["precision-recall"]},
    {"question": "What does ROC AUC measure and what does it miss?", "relevant": ["roc-auc"]},
    {"question": "How does data leakage inflate validation scores?", "relevant": ["data-leakage"]},
    {"question": "Which cross-validation split should imitate production?", "relevant": ["cross-validation"]},
    {"question": "How do L1 and L2 regularisation differ?", "relevant": ["regularisation"]},
    {"question": "Why does feature scaling matter for distance models?", "relevant": ["feature-scaling"]},
    {"question": "What is an embedding used for in semantic search?", "relevant": ["embeddings"]},
    {"question": "Why can RAG still give an unsupported answer?", "relevant": ["rag-basics"]},
    {"question": "What goes wrong when retrieval chunks are too large or too small?", "relevant": ["chunking"]},
    {"question": "How do I evaluate retrieval with recall at k and hit rate?", "relevant": ["rag-evaluation"]},
    {"question": "Why is accuracy misleading with class imbalance?", "relevant": ["class-imbalance"]},
    {"question": "What does probability calibration mean?", "relevant": ["calibration"]},
    {"question": "How should model drift be monitored after deployment?", "relevant": ["model-drift"]},
    # Harder paraphrases: fewer shared words with the source document, so
    # later architectures have headroom to improve on this baseline.
    {"question": "My model memorises noise and fails on new examples. What is happening?", "relevant": ["overfitting", "bias-variance"]},
    {"question": "The score says eighty percent but events happen half the time. What should I check?", "relevant": ["calibration"]},
    {"question": "Production behaviour changed months after launch. What should I monitor?", "relevant": ["model-drift"]},
    {"question": "The rare class is never found but the headline score looks great. Why?", "relevant": ["class-imbalance"]},
    {"question": "Passages are huge and the matching signal gets diluted. What should change?", "relevant": ["chunking"]},
    # Out-of-scope questions: the correct behaviour is refusal.
    {"question": "What is the capital of France?", "relevant": []},
    {"question": "How do I bake sourdough bread at home?", "relevant": []},
    {"question": "Who won the football match yesterday?", "relevant": []},
]

REFUSAL = (
    "I do not have enough evidence in the knowledge base to answer that. "
    "Try asking about the ML interview topics covered in the corpus."
)


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens with a small stopword list removed."""
    return [
        token
        for token in re.findall(r"[a-z0-9]+", text.lower())
        if token not in STOPWORDS and len(token) > 1
    ]


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str


def chunk_corpus(corpus: list[dict[str, str]], max_words: int = 45) -> list[Chunk]:
    """Group sentences into chunks of at most ``max_words`` words."""
    chunks: list[Chunk] = []
    for doc in corpus:
        groups: list[list[str]] = []
        current: list[str] = []
        current_words = 0
        for sentence in split_sentences(doc["text"]):
            words = len(sentence.split())
            if current and current_words + words > max_words:
                groups.append(current)
                current, current_words = [], 0
            current.append(sentence)
            current_words += words
        if current:
            groups.append(current)
        for index, group in enumerate(groups):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc['id']}#c{index}",
                    doc_id=doc["id"],
                    title=doc["title"],
                    text=" ".join(group),
                )
            )
    return chunks


class TfidfIndex:
    """A tiny TF-IDF index with cosine similarity, built from scratch."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        doc_tokens = [tokenize(f"{chunk.title}. {chunk.text}") for chunk in chunks]
        document_frequency: Counter[str] = Counter()
        for tokens in doc_tokens:
            document_frequency.update(set(tokens))
        total = len(chunks)
        # Smoothed IDF: rare terms get more weight, common terms less.
        self.idf = {
            term: math.log((1 + total) / (1 + df)) + 1.0
            for term, df in document_frequency.items()
        }
        self.vectors = [self._vectorize(tokens) for tokens in doc_tokens]

    def _vectorize(self, tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}
        counts = Counter(tokens)
        vector = {
            term: (1.0 + math.log(count)) * self.idf.get(term, 0.0)
            for term, count in counts.items()
            if term in self.idf
        }
        norm = math.sqrt(sum(value * value for value in vector.values()))
        if norm == 0:
            return {}
        return {term: value / norm for term, value in vector.items()}

    def search(self, query: str, top_k: int = 3) -> list[dict[str, object]]:
        query_vector = self._vectorize(tokenize(query))
        scored: list[tuple[float, Chunk]] = []
        for chunk, vector in zip(self.chunks, self.vectors):
            # Both vectors are unit-normalised, so the dot product is cosine.
            score = sum(
                weight * vector.get(term, 0.0)
                for term, weight in query_vector.items()
            )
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


class NaiveRAG:
    """Retrieve top-k chunks, then answer extractively with citations."""

    def __init__(
        self,
        corpus: list[dict[str, str]] | None = None,
        min_score: float = 0.12,
        min_term_coverage: float = 0.34,
    ) -> None:
        self.chunks = chunk_corpus(corpus or CORPUS)
        self.index = TfidfIndex(self.chunks)
        self.min_score = min_score
        self.min_term_coverage = min_term_coverage

    def answer(self, question: str, top_k: int = 3) -> dict[str, object]:
        retrieved = self.index.search(question, top_k=top_k)
        query_terms = set(tokenize(question))
        evidence_terms: set[str] = set()
        for item in retrieved:
            evidence_terms.update(tokenize(str(item["text"])))
        coverage = (
            len(query_terms & evidence_terms) / len(query_terms)
            if query_terms
            else 0.0
        )
        top_score = float(retrieved[0]["score"]) if retrieved else 0.0

        if top_score < self.min_score or coverage < self.min_term_coverage:
            return {
                "question": question,
                "answer": REFUSAL,
                "refused": True,
                "citations": [],
                "retrieved": retrieved,
                "top_score": top_score,
                "term_coverage": round(coverage, 4),
            }

        # Extractive generation: pick the retrieved sentences that share the
        # most question terms. Nothing is written that is not in a chunk.
        # Only chunks scoring at least half the top score may contribute
        # sentences; this keeps weak third-place matches out of the answer.
        candidates: list[tuple[int, int, int, str, str]] = []
        for rank, item in enumerate(retrieved):
            if float(item["score"]) < 0.5 * top_score:
                continue
            for order, sentence in enumerate(split_sentences(str(item["text"]))):
                overlap = len(query_terms & set(tokenize(sentence)))
                if overlap:
                    candidates.append(
                        (rank, -overlap, order, sentence, str(item["chunk_id"]))
                    )
        candidates.sort(key=lambda item: (item[0], item[1], item[2]))
        chosen: list[tuple[str, str]] = []
        seen: set[str] = set()
        for _, _, _, sentence, chunk_id in candidates:
            if sentence not in seen:
                chosen.append((sentence, chunk_id))
                seen.add(sentence)
            if len(chosen) == 3:
                break
        if not chosen:  # Defensive: evidence passed gates but no sentence hit.
            return {
                "question": question,
                "answer": REFUSAL,
                "refused": True,
                "citations": [],
                "retrieved": retrieved,
                "top_score": top_score,
                "term_coverage": round(coverage, 4),
            }

        answer_text = " ".join(
            f"{sentence} [{chunk_id}]" for sentence, chunk_id in chosen
        )
        return {
            "question": question,
            "answer": answer_text,
            "refused": False,
            "citations": sorted({chunk_id for _, chunk_id in chosen}),
            "retrieved": retrieved,
            "top_score": top_score,
            "term_coverage": round(coverage, 4),
        }


def evaluate(rag: NaiveRAG, top_k: int = 3) -> dict[str, object]:
    """Measure retrieval and refusal behaviour on the labelled questions."""
    in_scope = [q for q in EVALUATION_QUESTIONS if q["relevant"]]
    out_scope = [q for q in EVALUATION_QUESTIONS if not q["relevant"]]
    recalls: list[float] = []
    hits: list[float] = []
    answered = 0
    rows: list[dict[str, object]] = []

    for item in in_scope:
        question = str(item["question"])
        relevant = set(item["relevant"])  # type: ignore[arg-type]
        result = rag.answer(question, top_k=top_k)
        retrieved_docs = {
            str(hit["doc_id"]) for hit in result["retrieved"]  # type: ignore[union-attr]
        }
        recall = len(relevant & retrieved_docs) / len(relevant)
        hit = 1.0 if relevant & retrieved_docs else 0.0
        recalls.append(recall)
        hits.append(hit)
        answered += 0 if result["refused"] else 1
        rows.append(
            {
                "question": question,
                "relevant_docs": sorted(relevant),
                "retrieved_docs": sorted(retrieved_docs),
                f"recall_at_{top_k}": round(recall, 4),
                "hit": bool(hit),
                "refused": result["refused"],
                "top_score": result["top_score"],
            }
        )

    correct_refusals = 0
    for item in out_scope:
        result = rag.answer(str(item["question"]), top_k=top_k)
        correct_refusals += 1 if result["refused"] else 0
        rows.append(
            {
                "question": item["question"],
                "relevant_docs": [],
                "retrieved_docs": [
                    str(hit["doc_id"])
                    for hit in result["retrieved"]  # type: ignore[union-attr]
                ],
                "refused": result["refused"],
                "top_score": result["top_score"],
            }
        )

    return {
        "corpus_documents": len(CORPUS),
        "chunks": len(rag.chunks),
        "top_k": top_k,
        "in_scope_questions": len(in_scope),
        "out_of_scope_questions": len(out_scope),
        f"recall_at_{top_k}": round(sum(recalls) / len(recalls), 4),
        "hit_rate": round(sum(hits) / len(hits), 4),
        "in_scope_answered_rate": round(answered / len(in_scope), 4),
        "out_of_scope_refusal_rate": round(
            correct_refusals / len(out_scope), 4
        ),
        "rows": rows,
    }


def main() -> None:
    rag = NaiveRAG()
    metrics = evaluate(rag, top_k=3)
    examples = [
        rag.answer("What is the difference between bias and variance?"),
        rag.answer("Why can RAG still give an unsupported answer?"),
        rag.answer("What is the capital of France?"),
    ]

    outputs = Path(__file__).resolve().parent.parent / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)
    (outputs / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    (outputs / "examples.json").write_text(
        json.dumps(examples, indent=2) + "\n", encoding="utf-8"
    )

    print("Naive RAG demo (standard library only, no API keys)")
    print(f"Corpus: {metrics['corpus_documents']} documents, "
          f"{metrics['chunks']} chunks")
    for example in examples:
        print(f"\nQ: {example['question']}")
        print(f"A: {example['answer']}")
        print(f"Refused: {example['refused']} | "
              f"top score: {example['top_score']} | "
              f"citations: {example['citations']}")
    print("\nEvaluation")
    for key in (
        "recall_at_3",
        "hit_rate",
        "in_scope_answered_rate",
        "out_of_scope_refusal_rate",
    ):
        print(f"- {key}: {metrics[key]}")
    print(f"\nWrote {outputs / 'metrics.json'}")
    print(f"Wrote {outputs / 'examples.json'}")


if __name__ == "__main__":
    main()
