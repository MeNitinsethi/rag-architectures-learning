# RAG Architectures — A Learning Series

Eight retrieval-augmented generation (RAG) architectures, built one by one
in a single repository by Nitin Sethi / Unwrapping AI. The purpose is
learning: each project is small enough to read end to end, uses original
code, and is measured before the next architecture is added.

No paid APIs or API keys are required for Projects 1–8; the whole series
is Python end to end, standard library only.

## Roadmap

| # | Project | What it teaches | Status |
|---|---|---|---|
| 1 | [Naive RAG](project-01-naive-rag/) | Chunking, TF-IDF retrieval from scratch, grounded cited answers, refusal, recall@k evaluation | Built |
| 2 | [Multi-Query RAG](project-02-multi-query-rag/) | Deterministic query expansion, per-variant retrieval, Reciprocal Rank Fusion | Built |
| 3 | [Hybrid Search RAG](project-03-hybrid-search-rag/) | BM25 keyword retrieval from scratch + TF-IDF, fused with Reciprocal Rank Fusion | Built |
| 4 | [Self-RAG](project-04-self-rag/) | Deterministic reflection loop: retrieve decision, chunk grading, support and usefulness checks, one revision, partial answers | Built |
| 5 | [Corrective RAG](project-05-corrective-rag/) | Retrieval evaluator (Correct/Ambiguous/Incorrect), knowledge refinement, local fallback corpus | Built |
| 6 | [GraphRAG](project-06-graphrag/) | Entity/relationship graph, label-propagation communities, local vs global search | Built |
| 7 | [Agentic RAG](project-07-agentic-rag/) | Rule-based planner simulation: decomposition, tool routing, observation grading, re-planning, step budget | Built |
| 8 | [Multi-Hop RAG](project-08-multi-hop-rag/) | Fixed retrieve → bridge → retrieve chain, coverage-based stopping, cited evidence per hop | Built |

See [ROADMAP.md](ROADMAP.md) for the comparison rules that keep the series
honest.

## Comparison principle

Every architecture is evaluated on the same original ML-interview corpus
and the same labelled evaluation questions wherever the architecture allows
it, so improvements are measured rather than claimed. Retrieval quality
(recall@k, hit rate), grounded answering with citations, and refusal on
weak evidence are reported separately. If a later architecture needs a
harder question set, that change will be documented and the earlier
baseline re-measured on the same set.

Honest note: the starting corpus is deliberately tiny (15 short documents),
so Project 1 already saturates the first evaluation set. That is a ceiling
of the test, not proof of production quality, and the project README says
so plainly.

## Run Project 1

```bash
cd project-01-naive-rag
python3 code/naive_rag.py
python3 -m unittest discover -s code -v
```

Python 3 standard library only. The demo prints example questions,
cited answers, one refusal, and the evaluation metrics, and writes
`outputs/metrics.json` and `outputs/examples.json` inside the project.

## Run Project 2

```bash
cd project-02-multi-query-rag
python3 code/multi_query_rag.py
python3 -m unittest discover -s code -v
```

Project 2 introduces a documented harder paraphrase question set and
re-measures the Naive baseline on it: recall@3 0.9375 → 0.9688 and
in-scope answered rate 0.8125 → 1.0000, refusal rate unchanged at 1.0000.

## Run Project 3

```bash
cd project-03-hybrid-search-rag
python3 code/hybrid_search_rag.py
python3 -m unittest discover -s code -v
```

Project 3 adds a documented exact-term/acronym question set and measures
Naive, Multi-Query and Hybrid on the harder paraphrase set, the
exact-term set, and both combined. Hybrid matches Multi-Query on
recall@3 (0.9688 harder set, 0.9821 combined) but not on answered rate
(0.8125 vs 1.0000 on paraphrases): hybrid ranking and query expansion
fix different failure modes. The exact-term set saturates at 1.0000 for
every system, because TF-IDF is already lexical.

## Run Project 4

```bash
cd project-04-self-rag
python3 code/self_rag.py
python3 -m unittest discover -s code -v
```

Project 4 adds a documented reflection set (partial-evidence and
unsupported lure questions) and measures all four systems on the combined
set, the reflection set, and both together. Self-RAG matches the best
recall@3 (0.9821 combined) and answered rate (1.0000), answers all six
partial questions with the gap stated, refuses all six lure questions, and
drops the unsupported-sentence rate to 0.0000 (Naive 0.3623, Multi-Query
0.2099, Hybrid 0.4353 grand total). Reflection here is a deterministic
teaching simulation of Self-RAG's reflection tokens, not a trained model.

## Run Project 5

```bash
cd project-05-corrective-rag
python3 code/corrective_rag.py
python3 -m unittest discover -s code -v
```

Project 5 adds a documented fallback-needed question set whose answers
exist only in a local secondary corpus (simulating external search; no
live web), and measures all five systems on the combined, reflection,
fallback and grand-total sets. Corrective recall@3 reaches 1.0000 on the
fallback set (earlier systems 0.0000) with answered rate 1.0000 and
refusal 1.0000, while combined-set recall (0.9643) only matches Naive:
correction buys coverage, not primary-corpus ranking. The fallback
triggers on 0.5536 of grand-total questions.

## Run Project 6

```bash
cd project-06-graphrag
python3 code/graph_rag.py
python3 -m unittest discover -s code -v
```

Project 6 adds a documented relationship/global question set and measures
all six systems on the combined, reflection, fallback, relationship and
grand-total sets. GraphRAG builds 51 entities, 111 relationship edges and
11 communities from the primary corpus. On relationship questions it
reaches recall@3 0.7917 and relationship success 0.5000 (earlier systems
0.6583–0.6917 and 0.1000–0.2000), while fallback recall stays 0.0000:
graph structure buys connection, not coverage. Extraction is a documented
lexicon and summaries are extractive; no LLM is used.

## Run Project 7

```bash
cd project-07-agentic-rag
python3 code/agentic_rag.py
python3 -m unittest discover -s code -v
```

Project 7 adds a documented multi-step/tool-choice question set and
measures all seven systems on the combined, reflection, fallback,
relationship, agentic and grand-total sets. The agent decomposes
compound questions, routes sub-goals to the earlier projects as tools
(plus a safe calculator and structured lookup), grades observations,
re-plans on weak evidence, and stops on satisfaction, loop prevention
or a 6-call step budget. On the agentic set it reaches recall@3 1.0000
and multi-step success 1.0000 (best earlier system 0.8583 / 0.4000) at
2.0000 average tool calls; grand-total recall is 0.9583 with
unsupported sentences 0.0000. The planner is a deterministic rule-based
simulation, not an LLM agent, and GraphRAG alone still beats it on the
combined set (recall 1.0000 vs 0.9821).

## Run Project 8

```bash
cd project-08-multi-hop-rag
python3 code/multi_hop_rag.py
python3 -m unittest discover -s code -v
```

Project 8 adds a documented bridge-question set and measures all
eight systems on the combined, reflection, fallback, relationship,
agentic, multi-hop and grand-total sets (72 in-scope + 20
out-of-scope). The fixed chain extracts bridge entities from hop 1
evidence and retrieves again from the bridge plus the original goal,
stopping on coverage, weak evidence, no new bridge or 3 hops. On the
multi-hop set it reaches chain success 0.7000 (ties GraphRAG, beats
single-retrieval systems at 0.2000–0.4000) at 1.1667 average hops,
while fallback recall stays 0.0000 by design: chaining buys bridge
success, not coverage. No planner and no prebuilt graph — that is
what separates it from Projects 7 and 6.

## Final series comparison — all 8 architectures

| Architecture | Best at | Weakness | Cost | When to use |
|---|---|---|---|---|
| 1 Naive RAG | Simple direct questions; the baseline | Paraphrases; answers from irrelevant chunks | 1 retrieval | Start here; small clean corpus, exact wording |
| 2 Multi-Query RAG | Lay paraphrases (recall 0.9375 → 0.9688) | Expansion noise; answers lure questions | 3 retrievals + fusion | Users phrase questions differently from documents |
| 3 Hybrid Search RAG | Exact terms, codes, acronyms | Both retrievers lexical; paraphrase answered rate unchanged | 2 retrievers + fusion | IDs, codes, names, exact phrases matter |
| 4 Self-RAG | Answer discipline (unsupported 0.0000, partial + gap) | No recall gain; thresholds hand-written here | Grading + ≤1 revision | Fluent-but-wrong answers are the main risk |
| 5 Corrective RAG | Coverage (fallback recall 0.0000 → 1.0000) | Primary recall unchanged; needs a trusted fallback | Evaluator + fallback on 0.5536 of questions | Knowledge base has gaps; second source exists |
| 6 GraphRAG | Relationship/global questions (success 0.5000) | No coverage gain; graph must be maintained | Offline extraction + communities | Questions connect entities across documents |
| 7 Agentic RAG | Compound multi-step questions (success 1.0000 on its set) | Most moving parts; planner can route wrongly | Avg 2.0000 tool calls, budget 6 | Sub-goals need different tools |
| 8 Multi-Hop RAG | Bridge questions (chain success 0.7000, ties GraphRAG) | Chain breaks on wrong bridge; no coverage gain | ≤3 sequential retrievals, avg 1.2391 hops | Answer requires following facts across documents |

Series verdict: there is no best architecture, only a best match to
a failure mode. Each project fixed one measured failure and left the
others visible. In production these compose — hybrid retrieval
inside a corrective, self-checking, multi-hop agent over a graph —
and the engineering work is measuring which failure your users
actually hit before paying for the machinery that fixes it.

## Rules for this series

- Original code and original corpus text; external posts are inspiration
  for the topic list only, never copied.
- One architecture at a time, understood and measured before moving on.
- Each project is approved before it is posted to GitHub, LinkedIn, or
  turned into a reel.
- Honest limits in every README: what the project does not prove matters
  as much as the headline metric.
