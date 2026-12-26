# Project 5 — Corrective RAG (CRAG)

The fifth of eight RAG architectures in this learning series, in pure
Python (standard library only, no paid APIs, no API keys, no LLM).

Projects 1–3 changed how evidence is found; Project 4 judged the draft.
This project judges the retrieval itself, before answering: a retrieval
evaluator grades every chunk **Correct**, **Ambiguous** or **Incorrect**,
and the grade decides whether to refine the evidence, fall back to a
second source, or discard the evidence entirely.

## Honest scope: local fallback, not live web

Real CRAG falls back to web search when retrieval is weak. **This project
has no live web.** The fallback is a clearly labelled local secondary
corpus written by us (9 short documents on gradient boosting, random
forests, SVMs, k-means, PCA, backpropagation, attention, vector
databases and LoRA), searched with Project 2's query expansion. It
simulates external search results so the correction mechanism can be
measured; it proves nothing about web-scale retrieval quality, freshness
or source trust.

## Learning objectives

1. Why a retrieval evaluator is a separate component from the retriever
   and from the generator — and how its errors cap the whole system.
2. The three CRAG actions: refine Correct evidence, refine + fall back on
   Ambiguous evidence, discard + fall back on Incorrect evidence.
3. Knowledge refinement: sentence strips keep the relevant part of a
   chunk and drop the rest, instead of feeding whole chunks onward.
4. How fallback changes refusal behaviour: some refusals become grounded
   answers, and that is correct only if the fallback evidence is graded
   as strictly as the primary evidence.

## Architecture

```text
Question
   |
   v
TF-IDF retrieval over primary corpus (Project 1 index), top-3
   |
   v
Retrieval evaluator grades each chunk: Correct / Ambiguous / Incorrect
(confidence = TF-IDF score + overlap bonus - unknown-concept penalty)
   |
   +-- best = Correct ----> knowledge refinement only
   |                        (sentence strips from Correct/Ambiguous chunks)
   +-- best = Ambiguous --> refine primary strips
   |                        + fallback retrieval (secondary corpus,
   |                          Project 2 expansion, RRF fusion, re-graded)
   +-- best = Incorrect --> discard primary evidence
                            + fallback retrieval (as above)
   |
   v
Merge kept strips (within one overlap of the best strip), max 3,
extractive cited answer / [PartialAnswer] with the gap stated / [Refuse]
```

Every verdict, action and kept strip is appended to `corrective_trace`.

## Evaluator rules (documented, not tuned per question)

- **Confidence** = TF-IDF score + 0.03 per overlapping
  question/expansion term (capped at 4) − 0.02 per question concept the
  searched corpus does not know (capped at 4).
- **Correct:** confidence ≥ 0.30, at least two overlapping terms, and at
  most two unknown concepts. The unknown cap matters: "How does HNSW
  search a vector database quickly?" matches an embeddings chunk strongly
  on generic words, but *HNSW / database / quickly* are unknown to the
  primary corpus, so it grades Ambiguous and the fallback still runs.
- **Ambiguous:** confidence ≥ 0.15 with at least one overlapping term.
- **Incorrect:** below that, no overlap, or the lure gate — three or more
  unknown concepts, at most two overlapping terms, no query expansion,
  and a weak score (< 0.25). A strong topical score overrides the lure
  gate, because partial questions ("drift … exact date") also carry
  unknown concepts while their evidence chunk is genuinely on topic.
- **Action** follows the best primary verdict, as in CRAG: one Correct
  chunk is enough to answer from the primary corpus.
- **Refinement:** Correct/Ambiguous chunks are split into sentence
  strips; strips overlapping the question/expansion terms are kept when
  their overlap is within one of the best strip. Incorrect chunks
  contribute nothing.
- **Fallback:** Project 2 expansion variants over the secondary corpus,
  fused with Reciprocal Rank Fusion, then graded by the same evaluator
  against the combined vocabulary. Fallback strips merge with primary
  strips under the same within-one-of-best rule.
- **Partial:** an unsupported-request marker (*exact, guaranteed,
  capital, version, library, date, legal, hospital, cheapest, salary*)
  that the kept strips do not cover makes the answer partial, with the
  gap stated. No kept strips means refusal — fallback failure is still
  a refusal, never a guess.

## Evaluation

Same primary corpus (15 documents, 25 chunks), top-k = 3 per source.
Four documented sets:

- **Combined set** — Project 2 harder paraphrases + Project 3 exact
  terms (28 in-scope, 6 out-of-scope), unchanged.
- **Reflection set** — Project 4 partial/lure questions (6 + 6),
  unchanged. Note: two lure questions (XGBoost learning rate,
  random-forest tree count) are answerable from the fallback corpus, so
  for Corrective RAG the correct behaviour changes from refusal to a
  partial grounded answer.
- **Fallback set** — new in Project 5 (8 in-scope, 2 out-of-scope). The
  in-scope answers exist only in the secondary corpus; earlier systems
  cannot retrieve the relevant documents at all.
- **Grand total** — all sets together (42 in-scope, 14 out-of-scope).

Recall@3 is over the returned evidence list: primary top-3, plus fallback
top-3 when the fallback triggers. Unsupported-sentence rate uses this
project's evaluator for every system (a cited sentence is unsupported
when its chunk grades Incorrect; Ambiguous counts as supported), so the
numbers differ from Project 4's stricter grader and are not directly
comparable with it.

| Set | System | Recall@3 | Hit | Answered | Refusal | Unsupported | Fallback trigger |
|---|---|---|---|---|---|---|---|
| Combined | Naive | 0.9643 | 1.0000 | 0.8929 | 1.0000 | 0.0364 | — |
| Combined | Multi-Query | 0.9821 | 1.0000 | 1.0000 | 1.0000 | 0.0462 | — |
| Combined | Hybrid | 0.9821 | 1.0000 | 0.8929 | 1.0000 | 0.0822 | — |
| Combined | Self-RAG | 0.9821 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | — |
| Combined | Corrective | 0.9643 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.2647 |
| Reflection | Naive | 1.0000 | 1.0000 | 0.3333 | 0.5000 | 0.7857 | — |
| Reflection | Multi-Query | 1.0000 | 1.0000 | 0.5000 | 0.5000 | 0.6875 | — |
| Reflection | Hybrid | 1.0000 | 1.0000 | 0.3333 | 0.6667 | 0.7500 | — |
| Reflection | Self-RAG | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | — |
| Reflection | Corrective | 1.0000 | 1.0000 | 1.0000 | 0.6667 | 0.0000 | 1.0000 |
| Fallback | Naive | 0.0000 | 0.0000 | 0.1250 | 1.0000 | 0.0000 | — |
| Fallback | Multi-Query | 0.0000 | 0.0000 | 0.1250 | 1.0000 | 0.0000 | — |
| Fallback | Hybrid | 0.0000 | 0.0000 | 0.1250 | 1.0000 | 0.0000 | — |
| Fallback | Self-RAG | 0.0000 | 0.0000 | 0.3750 | 1.0000 | 0.0000 | — |
| Fallback | Corrective | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 |
| Grand total | Naive | 0.7857 | 0.8095 | 0.6667 | 0.7857 | 0.1831 | — |
| Grand total | Multi-Query | 0.7976 | 0.8095 | 0.7619 | 0.7857 | 0.1687 | — |
| Grand total | Hybrid | 0.7976 | 0.8095 | 0.6667 | 0.8571 | 0.1724 | — |
| Grand total | Self-RAG | 0.7976 | 0.8095 | 0.8810 | 1.0000 | 0.0000 | — |
| Grand total | Corrective | 0.9762 | 1.0000 | 1.0000 | 0.8571 | 0.0000 | 0.5536 |

Corrective primary-verdict distribution (grand total, 168 chunks):
Correct 29 (0.1726), Ambiguous 44 (0.2619), Incorrect 95 (0.5655).
The fallback triggers on 0.5536 of all questions — every reflection and
fallback question, and 0.2647 of combined questions.

Honest reading: correction buys coverage, not primary-corpus recall.
On combined questions Corrective recall@3 (0.9643) only matches Naive
and trails Multi-Query/Self-RAG (0.9821), because a Correct verdict
skips both expansion and fallback. What it adds is the fallback set:
recall 0.0000 → 1.0000 and answered 0.1250–0.3750 → 1.0000, with
out-of-scope refusal still 1.0000 there. On the reflection set its
refusal rate (0.6667) is lower than Self-RAG's (1.0000) for the right
reason: two former lures now have graded fallback evidence and are
answered partially with the gap stated, while GPU price, salary, code
and database-vendor questions still refuse. The cost is a second
retrieval on over half the questions and an evaluator whose thresholds
decide everything — a false Correct verdict silently skips correction,
which is why Correct also requires the corpus to know the question's
concepts.

## Run it

```bash
cd project-05-corrective-rag
python3 code/corrective_rag.py
python3 -m unittest discover -s code -v
```

The demo prints five questions (Correct/refine-only,
Ambiguous/refine+fallback, Incorrect/discard+fallback, exact-request
partial from fallback, fallback-failure refusal), the five-system
evaluation, and writes `outputs/metrics.json` and `outputs/examples.json`.

## Interview questions this project prepares you for

1. What does a CRAG retrieval evaluator decide, and what are its three
   actions?
2. Why is a false Correct verdict more dangerous than a false Incorrect?
3. What is knowledge refinement, and why strips instead of whole chunks?
4. When should fallback be web search, a second corpus, or a refusal?
5. How do you measure whether correction helped, separately from recall?

## Limits

- Fallback is a local secondary corpus simulating external search; no
  live web, no freshness, no source-trust judgement.
- The evaluator is deterministic rules (score + overlap − unknown
  concepts), not a trained relevance model; thresholds are hand-written
  for these corpora.
- Answers are extractive strips; generated answers would need support
  checking on top of correction (Project 4's loop).
- Tiny corpora, small question sets: rates move in large steps and prove
  mechanism, not production quality.
