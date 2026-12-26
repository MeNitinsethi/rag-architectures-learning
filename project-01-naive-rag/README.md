# Project 1 — Naive RAG

The first of eight RAG architectures in this learning series, built from
scratch with the Python standard library only. No paid APIs, no API keys,
no external packages, and no LLM: the answer is assembled extractively
from retrieved sentences, so every sentence carries a citation.

## Learning objectives

After this project you should be able to explain, without hand-waving:

1. Why documents are chunked before retrieval, and what chunk size trades off.
2. How TF-IDF turns text into vectors and why cosine similarity ranks them.
3. Why retrieval quality and answer quality must be evaluated separately.
4. How citations and refusal turn a demo into something inspectable.
5. Where Naive RAG breaks: synonyms, paraphrases, and multi-step questions.

## Architecture

```text
Original corpus (15 ML-interview notes)
        |
        v
Chunking  -> 25 chunks, stable IDs like bias-variance#c0
        |
        v
TF-IDF index (built from scratch: term frequency x inverse document frequency)
        |
Question -> tokenise -> TF-IDF vector -> cosine similarity -> top-3 chunks
        |
        v
Evidence gates: top score >= 0.12 and query-term coverage >= 0.34
        |                                    |
     pass                                 fail
        |                                    |
        v                                    v
Extractive answer: up to 3 retrieved    Honest refusal:
sentences, each with [chunk-id]         "not enough evidence"
```

Input → retrieval → output, concretely: a question goes in; the top-3
chunks come back with cosine scores; only chunks scoring at least half
the top score may contribute sentences; the output is those sentences
with citations, or a refusal when the evidence is weak.

## How to run

```bash
python3 code/naive_rag.py
python3 -m unittest discover -s code -v
```

The demo prints three examples (two answered, one refused), the
evaluation summary, and writes `outputs/metrics.json` and
`outputs/examples.json`.

## Example

**Q:** What is the difference between bias and variance?

**A:** In an interview, connect the diagnosis to evidence: similar train
and validation error suggests bias, while a large gap suggests variance.
[bias-variance#c1] Bias is error from overly simple assumptions, so a
high-bias model underfits both training and unseen data.
[bias-variance#c0] Variance is error from sensitivity to the particular
training sample, so a high-variance model can memorise noise and
generalise poorly. [bias-variance#c0]

**Q:** What is the capital of France?

**A:** I do not have enough evidence in the knowledge base to answer
that. (Refused — the corpus covers ML interview topics only.)

## Evaluation

20 labelled in-scope questions (including 5 harder paraphrases) and 3
out-of-scope questions, top-k = 3:

| Metric | Result |
|---|---|
| Recall@3 | 1.000 |
| Hit rate | 1.000 |
| In-scope answered rate | 1.000 |
| Out-of-scope refusal rate | 1.000 |

Full per-question rows are in `outputs/metrics.json`.

## Honest limits

- **The test is saturated.** 15 short documents with distinct vocabulary
  are easy for keyword matching. Perfect scores here prove the pipeline
  works; they do not prove production retrieval quality. Later projects
  need a harder, documented question set before claiming improvement.
- **No semantics.** TF-IDF matches words, not meaning. "Car" will not
  find "automobile", and abbreviations or synonyms can miss entirely.
  That weakness is exactly what Multi-Query and Hybrid Search address next.
- **Extractive, not generative.** Answers quote the corpus. That makes
  grounding perfect by construction but cannot synthesise across
  documents or answer multi-hop questions.
- **Thresholds are hand-set.** The score and coverage gates were chosen
  for this corpus; a real system would tune them on validation questions
  and monitor refusal rates in production.
- **Tiny scale.** The index is rebuilt in memory on every run. A real
  system needs persistent storage, incremental updates, and access control.

## Interview questions this project prepares you for

1. Walk me through a RAG pipeline end to end. Where can it fail?
2. How do you choose chunk size, and how would you prove the choice?
3. TF-IDF vs embeddings: when is keyword retrieval actually better?
4. How do you evaluate retrieval separately from generation?
5. How do you stop a RAG system from answering when evidence is weak?
6. What would you change first if users report fluent but wrong answers?

## Files

- `code/naive_rag.py` — corpus, chunking, TF-IDF index, answerer, evaluation, demo.
- `code/test_naive_rag.py` — 6 unit tests.
- `outputs/metrics.json` — measured evaluation with per-question rows.
- `outputs/examples.json` — full example outputs with retrieved chunks and scores.
- `LEARNING-NOTES.md` — what to understand before Project 2.
