# Project 3 — Hybrid Search RAG

The third of eight RAG architectures in this learning series, in pure
Python (standard library only, no paid APIs, no API keys, no LLM).

Project 1 retrieved with TF-IDF cosine only. Project 2 changed the query
side. This project changes the ranking side: it runs two retrievers over
the same chunks — BM25 keyword retrieval, implemented from scratch, and
Project 1's TF-IDF — and fuses their ranked lists with Reciprocal Rank
Fusion (RRF).

## Learning objectives

1. How BM25 scores a chunk: term-frequency saturation (`k1`), length
   normalisation (`b`), and inverse document frequency.
2. Why exact terms, acronyms and code-like tokens (`L1`, `L2`, `AUC`,
   `PR AUC`, `target encoders`) are a keyword-retrieval strength.
3. How RRF fuses ranked lists whose raw scores are not comparable
   (BM25 scores are unbounded; TF-IDF cosines sit in 0–1).
4. Why a hybrid can improve retrieval recall without improving the
   answered rate — those are different failure modes.

## Architecture

```text
Question
   |------------------------------|
   v                              v
BM25 keyword retrieval      TF-IDF cosine retrieval
(k1=1.5, b=0.75,            (Project 1 index,
 from scratch)               unchanged)
   |  top-10                      |  top-10
   |--------------  --------------|
                  v
   Weighted Reciprocal Rank Fusion
   (k=60, equal weights 1.0 / 1.0, zero-score entries do not vote)
                  v
   Deduplicated top-3 chunks, each with bm25_rank / tfidf_rank kept
                  v
   Evidence gate (either retriever confident + term coverage)
                  v
   Extractive cited answer, or honest refusal
```

Fusion parameters are documented defaults, not tuned on the evaluation
set: equal weights because neither retriever is trusted more a priori,
and RRF `k=60` is the standard constant also used in Project 2.

## Evaluation (documented sets, no cherry-picking)

Same corpus as Projects 1–2 (15 documents, 25 chunks), top-k = 3.
Two documented question sets, and their combination:

- **Harder paraphrase set** — Project 2's set, reused unchanged
  (16 in-scope lay-wording questions, 4 out-of-scope).
- **Exact-term set** — new in this project: 12 in-scope questions built
  from precise practitioner tokens (`L1`, `PR AUC`, `target encoders`,
  `stratified grouped time-based`, `recall at k`, …), plus
  2 out-of-scope questions.
- **Combined set** — both sets together (28 in-scope, 6 out-of-scope).

All three systems are measured on every set:

| Set | System | Recall@3 | Hit rate | Answered | Refusal |
|---|---|---|---|---|---|
| Harder paraphrase | Naive | 0.9375 | 1.0000 | 0.8125 | 1.0000 |
| Harder paraphrase | Multi-Query | 0.9688 | 1.0000 | 1.0000 | 1.0000 |
| Harder paraphrase | Hybrid | 0.9688 | 1.0000 | 0.8125 | 1.0000 |
| Exact-term | Naive | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Exact-term | Multi-Query | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Exact-term | Hybrid | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Combined | Naive | 0.9643 | 1.0000 | 0.8929 | 1.0000 |
| Combined | Multi-Query | 0.9821 | 1.0000 | 1.0000 | 1.0000 |
| Combined | Hybrid | 0.9821 | 1.0000 | 0.8929 | 1.0000 |

Per-question rows for every system and set are in `outputs/metrics.json`.

### Honest read of these numbers

- **Hybrid matches Multi-Query on recall@3** (0.9688 harder set,
  0.9821 combined) and beats Naive — but by a different mechanism:
  BM25 recovers a relevant chunk TF-IDF ranked too low (see example).
- **Hybrid does not improve the answered rate.** It stays at Naive's
  0.8125 on the paraphrase set, because refusal there is a vocabulary
  gap (the user's words are not in the corpus), and a second lexical
  retriever cannot invent the missing words. Query expansion
  (Project 2) is what fixes that failure mode.
- **The exact-term set saturates for every system.** TF-IDF is already
  a lexical method, so exact tokens were never its weakness on this
  tiny corpus. The set documents that ceiling instead of hiding it.
- Conclusion a practitioner should draw: hybrid search and multi-query
  expansion solve different problems, and on this evidence the natural
  next step would be combining them — measured, not assumed.

## Example: where the retrievers disagree

**Q:** For rare disease screening, should we fear false alarms or missed
cases more? (Relevant: `precision-recall`, `class-imbalance`.)

| Rank | BM25 | TF-IDF | Fused (RRF) |
|---|---|---|---|
| 1 | precision-recall#c1 (6.8596) | precision-recall#c1 (0.2580) | precision-recall#c1 |
| 2 | precision-recall#c0 (3.4358) | precision-recall#c0 (0.1323) | precision-recall#c0 |
| 3 | **class-imbalance#c0 (2.2554)** | overfitting#c0 (0.0796) | **class-imbalance#c0** |

TF-IDF's top-3 misses `class-imbalance` entirely (it ranks it 4th);
BM25 includes it, and fusion keeps it. That single recovery is the
recall@3 gain over Naive on the harder set.

**Q:** L1 coefficients exactly zero: which penalty does that?
Both retrievers rank `regularisation#c0` first (BM25 14.312,
TF-IDF 0.4449); the answer cites it directly.

**Q:** What is the capital of France? → both retrievers score 0,
fusion is empty, refused with no citations.

## How to run

```bash
python3 code/hybrid_search_rag.py
python3 -m unittest discover -s code -v
```

The demo prints BM25, TF-IDF and fused top-3 lists per example, cited
answers, one refusal, the three-system evaluation table, and writes
`outputs/metrics.json` and `outputs/examples.json`.

## Honest limits

- **Both retrievers are lexical.** Project 1's "vector" retrieval is
  TF-IDF, not a learned embedding model, so this project isolates
  ranking-function behaviour (cosine vs BM25), not semantic search.
  A production hybrid usually pairs BM25 with dense embeddings; the
  fusion and evaluation machinery would stay the same.
- **Tiny corpus, saturated sets.** 15 documents; the exact-term set
  cannot separate the systems, and hit rate is 1.0000 everywhere.
  These numbers teach mechanism, not production quality.
- **Equal fusion weights are a choice, not a finding.** On a larger
  corpus the BM25/TF-IDF weight ratio should be validated, and the
  per-retriever depth (`per_retriever_k=10`) matters more.
- **Refusal gate thresholds are hand-set** (TF-IDF ≥ 0.12 or
  BM25 ≥ 2.0, plus term coverage ≥ 0.34). They are documented in code
  and were not tuned per question.
- **Extractive answers.** Sentences are quoted from chunks with
  citations; no synthesis across documents yet.

## Interview questions this project prepares you for

1. How does BM25 differ from TF-IDF cosine, term by term?
2. Why do exact terms and acronyms favour keyword retrieval?
3. How do you fuse two ranked lists with incomparable scores?
4. Your hybrid improved recall but not answered rate. Why, and what
   would you add next?
5. When would you weight one retriever above the other, and how would
   you prove the weight is right?

## Files

- `code/hybrid_search_rag.py` — BM25 index from scratch, weighted RRF
  fusion, evidence gate, exact-term question set, three-system
  evaluation, demo. Imports Project 1 corpus/index and Project 2
  harder set unchanged.
- `code/test_hybrid_search_rag.py` — 8 unit tests.
- `outputs/metrics.json` — Naive vs Multi-Query vs Hybrid on the
  harder, exact-term and combined sets, per-question rows.
- `outputs/examples.json` — full example outputs with BM25, TF-IDF and
  fused rankings.
- `LEARNING-NOTES.md` — what to understand before Project 4.
