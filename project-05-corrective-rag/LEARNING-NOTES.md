# Learning Notes — Project 5, Corrective RAG

## The one-sentence idea

Do not answer from retrieval you have not graded: Correct evidence gets
refined, Ambiguous evidence gets refined and backed up by a fallback
source, Incorrect evidence gets discarded before it can contaminate the
answer.

## What the evaluator actually decides

Three verdicts, three different costs:

1. **Correct → refine only.** Cheapest path, and the most dangerous when
   wrong: a false Correct silently skips every correction. That is why
   Correct requires confidence, overlap, *and* a corpus that knows the
   question's concepts — the HNSW question matched an embeddings chunk
   strongly on generic words while its real concepts were unknown.
2. **Ambiguous → refine + fallback.** Pay for a second retrieval, keep
   both evidence pools, let strip overlap arbitrate. Paraphrase questions
   live here: the primary evidence is probably right but not provably so.
3. **Incorrect → discard + fallback.** The primary chunks contribute
   nothing, not even strips. Discarding is the point: weak evidence kept
   "just in case" is how fluent wrong answers get citations.

## Numbers worth remembering

- Fallback set: earlier systems recall@3 0.0000, answered 0.1250–0.3750;
  Corrective recall 1.0000, answered 1.0000, refusal still 1.0000.
  Coverage is what correction buys.
- Combined set: Corrective recall 0.9643 only matches Naive and trails
  Multi-Query/Self-RAG at 0.9821. A Correct verdict skips expansion, so
  CRAG alone does not fix primary-corpus ranking.
- Grand total verdicts: Correct 29, Ambiguous 44, Incorrect 95 of 168
  primary chunks; fallback triggers on 0.5536 of questions. Correction
  is not a rare path — budget for it.
- Reflection refusal drops 1.0000 (Self-RAG) → 0.6667 (Corrective)
  because two lures (XGBoost rate, random-forest trees) become partial
  grounded answers from fallback evidence. Lower refusal is not worse
  when the evidence is graded.

## Traps this project exposes

- **The evaluator is the ceiling.** Every downstream action trusts its
  verdicts; threshold choices are product decisions, not details.
- **Fallback evidence needs the same grading.** Ungraded fallback strips
  would reintroduce exactly the unsupported answers correction exists to
  prevent; here fallback chunks pass the same evaluator.
- **Refinement is selection, not summarisation.** Strips keep verbatim
  sentences with citations; the within-one-of-best overlap rule drops
  generic-word strips from wrong chunks without hand-tuning per question.
- **Local fallback ≠ web search.** A curated secondary corpus always
  contains the answer by construction. Real web fallback adds freshness,
  duplication, SEO spam and source-trust problems this project does not
  measure.

## What production CRAG would change

A trained relevance evaluator replaces hand-written confidence rules;
fallback becomes real web search with source filtering and deduplication;
refinement feeds a generator instead of extractive strips, so Project 4's
support checking is still needed after correction; and the trigger rate
becomes a latency/cost budget, not just an accuracy number. The
evaluation stays separable: verdict distribution, fallback trigger rate,
recall, answered rate, refusal, unsupported-sentence rate.
