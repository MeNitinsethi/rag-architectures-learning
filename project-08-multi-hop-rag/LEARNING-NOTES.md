# Learning Notes — Project 8: Multi-Hop RAG

## The one-sentence idea

Multi-hop RAG chains retrieval: hop 1 finds a fact that names a
bridge concept, hop 2 retrieves with a query built from that bridge
plus the original goal, and the chain stops on coverage, weakness,
no new bridge, or a 3-hop budget — with citations per hop.

## What to be able to explain

- **The bridge is the architecture.** Everything depends on
  extracting the right entity from hop 1 evidence. Here bridges must
  lead to a document not yet in evidence, topic-naming bridges
  (regularisation, calibration) are preferred, and generic bridges
  (validation, production) are penalised because they lead
  everywhere and therefore nowhere. A wrong bridge does not just
  waste a hop; it retrieves confident evidence for the wrong chain.
- **Multi-hop vs agentic vs graph.** Agentic (Project 7) plans and
  chooses tools per sub-goal; multi-hop runs one fixed loop with one
  retriever. GraphRAG (Project 6) pays offline to build entity
  relationships and sees them all at query time; multi-hop pays per
  query and only sees bridges its own retrieval surfaced. Measured:
  GraphRAG multi-hop-set recall 0.9667 vs Multi-Hop 0.8500, chain
  success tied at 0.7000.
- **Stopping is a decision, not a default.** Completeness here is
  entity coverage + goal-term coverage + per-clause coverage.
  Per-clause coverage matters: overall coverage can look fine while
  the second half of a compound question has no evidence, which is
  exactly when another hop is needed. Direct questions stop at one
  hop; out-of-scope questions break at hop 1 and refuse.
- **Incorrect is query-relative.** A chunk graded Incorrect under
  hop 1's query can be the right evidence under hop 2's bridge
  query (`overfitting#c0` in the memorising-noise example). Only
  usable chunks are visited for good; incorrect chunks stay
  retrievable and are re-graded.
- **Chain cost is part of the result.** Recall over up to six
  evidence chunks after several hops must be reported with average
  hops (1.1667 on the chain set, 1.2391 grand total) and stop-reason
  distribution, or the comparison is rigged.
- **Partial is an honest outcome.** Weak hop, no new bridge and
  max-hops stops answer with the evidence gathered and the gap
  stated, instead of forcing the chain to look complete.

## Numbers worth remembering

- Multi-hop set: chain success 0.7000 (ties GraphRAG, beats
  single-retrieval systems at 0.2000–0.4000), recall@3 0.8500,
  answered 1.0000, refusal 1.0000, average 1.1667 hops.
- Combined set: recall@3 0.9821, chain success 0.9643, unsupported
  0.0000 — chaining does not hurt direct questions because coverage
  stops it at hop 1.
- Relationship set success 0.3000 and agentic set 0.2000: chaining
  is not a substitute for graph structure or tool choice.
- Fallback recall 0.0000 by design: primary corpus only, coverage
  was Project 5's lesson.
- Grand total (72 in-scope + 20 out-of-scope): recall@3 0.7812,
  chain success 0.6111, unsupported 0.0494, refusal 1.0000.
  Agentic remains the grand-total leader (0.9479 / 0.8472) because
  it can route to every earlier project, including this one's
  failure modes.

## Traps this project exposes

- **Hop 1 saturation hides the mechanism.** On 15 documents, one
  retrieval often returns both chain documents, so average hops
  stay near 1. Do not claim chaining works until questions are
  written so the bridge is genuinely needed — second document's
  vocabulary absent from the question.
- **Goal terms dilute the bridge.** The hop query carries the
  original goal so retrieval stays on-task, but too many goal terms
  drown the bridge signal and hop 2 re-retrieves hop 1's documents.
- **Coverage is not correctness.** Entity/term/clause coverage can
  complete on the wrong documents or stop partial on the right
  ones. It is a documented proxy for an LLM judge, not a proof.
- **Later-hop evidence looks unsupported.** Graded against the
  original question, bridge evidence can score Incorrect, which is
  why grand-total unsupported is 0.0494 while Self-RAG/Corrective
  sit at 0.0000–0.0127. Report it; do not tune it away silently.

## What production Multi-Hop RAG would change

- LLM-written hop queries and bridge extraction over open entities,
  not a hand-written lexicon.
- Dense/hybrid retrieval per hop, with reranking before bridging.
- A learned or LLM completeness judge, plus chain-level evaluation
  on real multi-hop QA data (bridge recall per hop, not just final
  recall).
- Composition with the earlier projects: corrective fallback when a
  hop is weak, self-reflection before synthesis, graph bridges when
  extraction misses, agent routing when sub-goals need tools.

## Series verdict

Eight architectures, eight failure modes: paraphrase, exact terms,
answer discipline, coverage, relationships, tool choice, chaining —
and the naive baseline that made each failure measurable. There is
no best architecture, only a best match to the failure your users
actually hit. Measure first, then pay for the machinery that fixes
that failure, and keep the honest limits in the README.
