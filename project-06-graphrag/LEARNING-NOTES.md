# Learning Notes — Project 6: GraphRAG

## The one-sentence idea

GraphRAG precomputes how concepts connect, so a question spanning
several documents can traverse relationships and communities instead of
hoping one chunk contains the whole answer.

## What to be able to explain

- **Entity extraction is the foundation and the risk.** Here it is a
  documented lexicon with aliases. In production it is usually an LLM
  or NER model, and its errors become graph errors: missing entities
  break traversal, wrong entities create false connections. Evaluate
  extraction precision/recall separately.
- **Provenance is non-negotiable.** Every relationship edge stores the
  chunk IDs, document IDs and sentences it came from. An edge you cannot
  trace to evidence is a claim, not knowledge.
- **Generic hubs destroy communities.** Words like "model" and "data"
  connect to everything. Excluding them is why label propagation finds
  recognisable topics (validation/leakage, metrics/thresholds,
  retrieval/chunking, bias/variance) instead of one giant blob.
- **Local vs global search.** Local: matched entities, neighbourhood
  traversal, specific evidence. Global: community summaries, corpus-wide
  themes. Routing rules must be documented and logged; wrong routing is
  a silent failure mode.
- **Document diversity is a retrieval requirement.** Relationship
  questions label several relevant documents. Selecting three chunks
  from one document caps recall no matter how good the ranking is, so
  evidence selection takes one chunk per document first.
- **Community summaries can invent themes.** Extractive summaries with
  citations cannot state what no sentence states. LLM-written summaries
  read better and need grounding checks.

## Numbers worth remembering

- Graph: 51 entities, 111 relationship edges, 105 mention edges,
  11 communities (sizes 9, 9, 9, 7, 5, 4, 2, 2, 2, 1, 1).
- Relationship set: GraphRAG recall@3 0.7917 and relationship success
  0.5000, versus 0.6583–0.6917 recall and 0.1000–0.2000 success for
  Projects 1–5. Answered and refusal both 1.0000.
- Combined set: recall@3 1.0000, answered 1.0000, refusal 1.0000,
  unsupported 0.0139. Tiny-corpus ceiling; do not over-claim.
- Fallback set: recall 0.0000. The graph connects the primary corpus;
  it does not add coverage. Corrective RAG remains the coverage fix.
- Grand total unsupported rate 0.0165, versus 0.0000 for Self-RAG and
  Corrective. Broader answering trades a little discipline for
  connection; measure both.

## Traps this project exposes

- **Co-occurrence is not causation or even a typed relation.** Cue-word
  labels help, but an edge often only means "mentioned in one sentence".
  Say so in the README and the interview.
- **Label propagation is deterministic here, unstable in general.**
  Sorted updates and smallest-label tie-breaks make runs reproducible;
  they do not make communities true.
- **The themes question exposes evaluation design.** Four relevant
  documents cannot fit in top-3, and breadth is not the same as the
  labelled documents. Global search needs metrics for coverage and
  citation breadth, not only recall@k.
- **Graph expansion can pull in neighbours that dilute the answer.**
  Evidence grading (Project 5's evaluator) and matched-entity sentence
  requirements keep unsupported sentences low, but not zero.
- **A graph over the wrong corpus is still wrong.** Missing topics,
  stale documents and bad sources need correction/fallback, not more
  traversal.

## What production GraphRAG would change

LLM or model-based entity/relationship extraction with evaluated
precision/recall, entity resolution and deduplication, incremental
graph updates as documents change, hierarchical communities, generated
community summaries with grounding checks, hybrid local search combining
graph traversal with dense retrieval, and routing learned or evaluated
per question type. The evaluation stays separable: extraction quality,
community quality, local recall, global coverage, answered rate,
refusal, unsupported-sentence rate and relationship success.

## Bridge to Project 7 (Agentic RAG)

GraphRAG chooses local or global search with fixed rules. An agentic
system would plan per question: which retriever, which graph traversal,
when to correct, when to stop. The planner needs the same discipline
measured here — every step logged, every answer cited, refusal still
allowed.
