# Project 2 — Multi-Query RAG

The second of eight RAG architectures in this learning series, in pure
Python (standard library only, no paid APIs, no API keys, no LLM).

Project 1 retrieved with the question exactly as asked. That breaks when
the user phrases a concept in lay words the corpus does not use
("memorising training examples" instead of "overfitting"). Multi-Query
RAG asks the question several ways, retrieves for each variant, and fuses
the ranked lists so evidence found by more than one phrasing wins.

## Learning objectives

1. Why query phrasing is a retrieval failure mode, separate from indexing.
2. How deterministic query expansion stands in for an LLM query rewriter,
   and what you gain/lose by making it inspectable.
3. How Reciprocal Rank Fusion merges ranked lists without comparing raw
   scores from different queries.
4. Why a harder evaluation set must be documented and the baseline
   re-measured before claiming improvement.

## Architecture

```text
Question
   |
   v
Deterministic expansion (concept lexicon: lay phrase -> corpus terms)
   |-- variant 1: original question
   |-- variant 2: original + expansion terms
   |-- variant 3: expansion terms only (concept-focused)
   |
   v
TF-IDF retrieval per variant (Project 1 index, unchanged), top-10 each
   |
   v
Reciprocal Rank Fusion (k=60) + chunk deduplication -> top-3
   |
   v
Evidence gate -> extractive cited answer, or honest refusal
```

If no expansion fires, behaviour falls back to Project 1 exactly,
including its refusal gates.

## Harder evaluation set (documented change)

Project 1 saturated its first set (perfect scores on a tiny corpus), so
this project introduces a harder set: 16 in-scope questions written in
lay/paraphrase wording, several with relevant evidence spanning two
documents, plus 4 out-of-scope questions. The Naive baseline from
Project 1 is re-measured on this same set, same corpus, top-k = 3.

| Metric | Naive baseline | Multi-Query |
|---|---|---|
| Recall@3 | 0.9375 | 0.9688 |
| Hit rate | 1.0000 | 1.0000 |
| In-scope answered rate | 0.8125 | 1.0000 |
| Out-of-scope refusal rate | 1.0000 | 1.0000 |

Measured, not claimed: the gain is mostly answering paraphrase questions
the baseline refused (answered rate 0.8125 → 1.0000), with a small
recall@3 gain. Per-question rows for both systems are in
`outputs/metrics.json`.

## Example

**Q:** The model is too flexible and keeps memorising training examples.
How do I stop it?

Query variants generated:

1. `The model is too flexible and keeps memorising training examples. How do I stop it?`
2. `... variance memorise noise overfitting` (original + expansion)
3. `variance memorise noise overfitting` (concept-focused)

**A:** Variance is error from sensitivity to the particular training
sample, so a high-variance model can memorise noise and generalise
poorly. [bias-variance#c0] Overfitting means the model learns noise or
accidental patterns that do not repeat in new data. [overfitting#c0] ...

**Q:** What is the capital of France? → refused, no citations.

## How to run

```bash
python3 code/multi_query_rag.py
python3 -m unittest discover -s code -v
```

The demo prints expanded variants, cited answers, one refusal, the
baseline-vs-multi-query table, and writes `outputs/metrics.json` and
`outputs/examples.json`.

## Honest limits

- **The lexicon is hand-written.** A real system uses an LLM to rewrite
  queries, which generalises to unseen phrasing but costs money, adds
  latency, and can drift off-topic. Here, an unlisted paraphrase gets no
  expansion and behaves like Project 1.
- **Expansion can add noise.** Variant 3 (terms only) can pull in chunks
  that match expansion words but not the user's intent; RRF and the
  evidence gate limit, not eliminate, that risk.
- **Still a tiny corpus.** 15 documents; the harder set creates headroom
  but does not prove production quality.
- **Extractive answers.** Sentences are quoted from chunks with citations;
  no synthesis across documents yet. That is what later projects address.
- **More retrieval calls.** Three variants = roughly three searches.
  At scale that is a latency/cost trade-off to measure, not assume away.

## Interview questions this project prepares you for

1. Users phrase questions differently from your documents. What do you do?
2. How do you merge results from several queries without score calibration?
3. When does query expansion hurt retrieval instead of helping?
4. How do you prove a retrieval change helped, rather than assert it?
5. LLM query rewriting vs deterministic expansion: trade-offs?

## Files

- `code/multi_query_rag.py` — lexicon, expansion, RRF fusion, answerer,
  harder-set evaluation, demo. Imports Project 1 corpus/index/baseline
  unchanged.
- `code/test_multi_query_rag.py` — 7 unit tests.
- `outputs/metrics.json` — baseline vs multi-query, per-question rows.
- `outputs/examples.json` — full example outputs with query variants.
- `LEARNING-NOTES.md` — what to understand before Project 3.
