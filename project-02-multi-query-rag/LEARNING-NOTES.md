# Learning Notes — Project 2, Multi-Query RAG

## The one idea

Retrieval fails on phrasing before it fails on knowledge. If the corpus
says "overfitting" and the user says "memorising training examples", a
single keyword query may rank the right chunk low or refuse. Asking the
question several ways gives the evidence several chances to surface.

## What to be able to explain

- **Expansion:** lay phrase → corpus vocabulary via a deterministic
  lexicon. Inspectable and free, but only covers phrasing you anticipated.
  An LLM rewriter generalises further at cost/latency/drift risk.
- **Variants:** original (user intent), original+terms (recall boost),
  terms-only (concept focus). Each retrieves independently.
- **Reciprocal Rank Fusion:** score = sum over lists of 1/(60 + rank).
  It uses ranks, not raw cosine scores, so lists from different queries
  combine without calibration. Chunks found by several variants rise.
- **Deduplication:** the same chunk from three variants is one piece of
  evidence, counted once in the final top-3.
- **Refusal still applies:** expansion is not permission to answer.
  Weak evidence or no expansion → Project 1 gates decide.

## Measured lesson

On the harder paraphrase set, Naive answered 0.8125 of in-scope
questions; Multi-Query answered 1.0000, recall@3 0.9375 → 0.9688,
refusal stayed 1.0000. The win is fewer false refusals on rephrased
questions, not magic: hit rate was already 1.0 for both.

## Failure modes to remember

- Unlisted paraphrase → no expansion → baseline behaviour.
- Over-expansion → off-topic chunks; watch precision, not only recall.
- Ambiguous questions spanning two documents need both chunks in top-3;
  fusion helps but cannot create evidence the corpus lacks.

## Before Project 3 (Hybrid Search)

Project 2 fixed the query side. Project 3 fixes the retrieval side:
BM25-style keyword scoring and TF-IDF vectors have different blind spots
(exact terms/abbreviations vs term importance). Same corpus, same harder
set, baseline re-measured again.
