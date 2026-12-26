# Roadmap — 8 RAG Architectures, One Repository

One GitHub project/repository for the whole series. Each architecture gets
its own folder, built and approved one by one.

| Order | Folder (planned) | Architecture | Core question it answers |
|---|---|---|---|
| 1 | `project-01-naive-rag/` | Naive RAG | Can we retrieve evidence and answer only from it, with citations? |
| 2 | `project-02-multi-query-rag/` | Multi-Query RAG | Does asking the question several ways find evidence one phrasing misses? **Built** — harder paraphrase set added, Naive baseline re-measured (recall@3 0.9375 → 0.9688, answered 0.8125 → 1.0000). |
| 3 | `project-03-hybrid-search-rag/` | Hybrid Search RAG | Do keyword and vector retrieval cover each other's blind spots? **Built** — BM25 from scratch + TF-IDF, RRF fusion; exact-term set added, all three systems measured (hybrid recall@3 0.9821 combined, answered rate unchanged vs Naive). |
| 4 | `project-04-self-rag/` | Self-RAG | Can the system judge whether its own evidence and answer are good enough? **Built** — deterministic reflection simulation; reflection set added, all four systems measured (unsupported-sentence rate 0.0000, partial/lure behaviour 1.0000). |
| 5 | `project-05-corrective-rag/` | Corrective RAG | What happens when retrieval is weak — can the system detect and fix it? **Built** — deterministic Correct/Ambiguous/Incorrect evaluator, strip refinement, local fallback corpus (no live web); fallback set added, all five systems measured (fallback recall 0.0000 → 1.0000, combined recall unchanged vs Naive). |
| 6 | `project-06-graphrag/` | GraphRAG | Do entity relationships help questions that connect several documents? **Built** — deterministic lexicon extraction, sentence-level relationships with provenance, label-propagation communities, local/global routing; relationship set added, all six systems measured (relationship recall@3 0.7917, success 0.5000, fallback recall still 0.0000). |
| 7 | `project-07-agentic-rag/` | Agentic RAG | Can a planner choose retrieval steps and tools per question? **Built** — deterministic rule-based planner simulation (not an LLM agent), decomposition + tool routing over Projects 1–6 plus calculator/lookup, observation grading, re-planning, 6-call budget, loop prevention; agentic set added, all seven systems measured (agentic recall@3 1.0000, multi-step success 1.0000 at 2.0000 avg tool calls, grand-total recall 0.9583, unsupported 0.0000). |
| 8 | `project-08-multi-hop-rag/` | Multi-Hop RAG | Can evidence be chained across documents for multi-step reasoning? **Built** — fixed retrieve → bridge → retrieve chain (no planner, no prebuilt graph), bridge extraction from evidence, coverage-based stopping, 3-hop budget; multi-hop set added, all eight systems measured (chain success 0.7000 ties GraphRAG, avg 1.1667 hops, fallback recall 0.0000 by design). Final series comparison table in the root README. |

## Honest comparison rules

1. **Same corpus first.** Every project starts from the same original
   Unwrapping AI / ML-interview corpus used in Project 1.
2. **Same evaluation principle.** Labelled questions with known relevant
   documents; report recall@k and hit rate for retrieval, citation
   grounding for answers, and refusal behaviour on out-of-scope questions.
3. **No silent test changes.** If a harder question set is introduced
   (Project 1 already saturates the first set), the change is documented
   and earlier baselines are re-measured on the new set before any
   improvement is claimed.
4. **Zero paid APIs by default.** Any project that needs a model or API
   must say so up front, with a free/local route preferred.
5. **Approval gate.** Each project is approved before GitHub posting,
   LinkedIn posting, or reel creation. Nothing is published automatically.
6. **Original work.** Topic inspiration may come from public posts; code,
   corpus text, diagrams, and explanations are written by us.
