# Project 8 — Multi-Hop RAG

Final project in the series. Some questions cannot be answered from
the first retrieved passages alone, because the second fact you need
is only named inside the first fact. Multi-hop RAG chains retrieval:
hop 1 retrieves with the original question, bridge entities are
extracted from the usable evidence, hop 2 retrieves with a query
built from a bridge plus the original goal, and hop 3 repeats once
more if the chain is still incomplete. The answer is extractive and
cited per hop, with a partial answer or refusal if the chain breaks.

Python end to end, standard library only, zero paid APIs or API keys.

## Honest scope: fixed chain, no planner, no prebuilt graph

Real multi-hop systems usually use an LLM to write each hop's query
and judge when the chain is complete. This project has no LLM.
Bridge extraction reuses Project 6's documented entity lexicon, hop
queries are built by a documented template, and completeness is a
documented coverage rule, so every hop is inspectable in the hop
trace.

Two distinctions matter in this series:

- **vs Agentic RAG (Project 7):** no planner, no decomposition into
  sub-goals, no tool choice. The loop is fixed — retrieve, bridge,
  retrieve — and every hop uses the same TF-IDF retriever.
- **vs GraphRAG (Project 6):** no prebuilt entity graph, no edges,
  no communities. Bridges are extracted at query time from whatever
  the previous hop actually retrieved, so the chain can only follow
  evidence it has already seen.

The search space is the same 15-document primary corpus as Projects
1, 2, 3, 4 and 6. Project 5's fallback corpus is deliberately not
searched: correction already taught the coverage lesson, and this
project isolates the chaining lesson. Fallback-set recall therefore
stays at 0.0000, and that is reported, not hidden.

## Learning objectives

- Extract bridge entities/facts from retrieved evidence and turn
  them into the next hop's query.
- Decide when a chain is complete, weak, or broken — and stop
  instead of wandering.
- Chain evidence across documents with citations per hop.
- Measure chain success and average hops as cost, not just recall.
- Explain multi-hop vs agentic vs graph retrieval in an interview,
  and when each one is the wrong tool.

## Architecture

```text
question
  -> hop 1: TF-IDF retrieve (top-3), grade Correct/Ambiguous/Incorrect
  -> coverage check: question entities + goal terms + per-clause
       complete -> synthesise cited answer, stop
       incomplete -> extract bridge entities from usable evidence
  -> hop 2: query = bridge + aliases + original goal terms
            retrieve excluding usable visited chunks, re-grade
  -> hop 3: repeat once if still incomplete and a new bridge exists
  -> synthesis: up to two cited sentences per hop, in hop order
       chain broken at hop 1 -> refusal
       incomplete after budget/weak hop/no bridge -> partial answer
```

## Bridge extraction

A bridge candidate must appear in a chunk graded Correct or
Ambiguous (Project 5's evaluator), must not already be named in the
question or used in an earlier hop, and must lead to at least one
document not yet in evidence — otherwise the next hop cannot add
anything. Ranking prefers bridges from confident chunks whose bridge
sentence overlaps the original goal, bridges that name a document
topic (regularisation, calibration, chunking), and specific bridges
over generic ones: entities mentioned in many documents (validation,
production) are penalised because they lead everywhere and therefore
nowhere. The bridge fact — the sentence that mentions the bridge —
is logged in the trace.

Only usable chunks are visited for good. A chunk graded Incorrect
under one hop's query may be the right evidence under the next hop's
bridge query, so it stays retrievable and is re-graded there. This
matters in practice: in the memorising-noise example below,
`overfitting#c0` is graded Incorrect at hop 1 and Ambiguous at hop 2.

## Completeness and stop conditions

The chain is complete when every entity named in the question is
covered by usable evidence, at least 0.75 of the question's
corpus-known goal terms appear in that evidence, and every clause of
a compound question is at least half covered. Overall coverage alone
can look fine while the second half of a question has no evidence;
per-clause coverage is what triggers the next hop.

Stop reasons, all logged: `chain_complete`,
`chain_broken_no_evidence` (refusal), `weak_evidence` (a hop
returned no usable new evidence), `no_new_bridge`, and `max_hops`
(3). Incomplete chains that produced usable evidence answer
partially, with the gap stated.

## Multi-hop evaluation set (documented change)

Project 8 adds 10 in-scope chain questions plus 2 out-of-scope.
In-scope questions need a bridge fact: the first document names the
concept (regularisation, calibration, retrieval, ...) that the
second document explains, and the question deliberately avoids
naming that bridge directly where possible. `expected_hops` records
the designed chain length as a diagnostic for this system only; it
is not part of the outcome score, because earlier systems have no
hops to count. All eight systems are measured on this set, and the
grand total now covers every documented set (72 in-scope + 20
out-of-scope questions).

Chain success is outcome-based for every system: answered,
recall >= 0.75, and citations covering at least two relevant
documents (one for single-document questions), or the expected
calculation result for Project 7's calculation questions. Recall is
over the returned evidence list; Corrective, Agentic and Multi-Hop
may return up to six chunks, so average evidence size and average
hops are reported as cost. Unsupported sentences use Project 5's
deterministic evaluator for every system.

## Evaluation

### Multi-hop set (new in Project 8)

| System | Recall@3 | Answered | Refusal | Unsupported | Chain success | Avg evidence |
|---|---:|---:|---:|---:|---:|---:|
| Naive | 0.8167 | 1.0000 | 1.0000 | 0.0714 | 0.3000 | 3.0000 |
| Multi-Query | 0.8000 | 1.0000 | 1.0000 | 0.0714 | 0.2000 | 3.0000 |
| Hybrid | 0.8167 | 1.0000 | 1.0000 | 0.1000 | 0.4000 | 2.5000 |
| Self-RAG | 0.7667 | 1.0000 | 1.0000 | 0.0000 | 0.2000 | 2.5000 |
| Corrective | 0.8167 | 1.0000 | 1.0000 | 0.0000 | 0.4000 | 5.2500 |
| GraphRAG | 0.9667 | 1.0000 | 1.0000 | 0.0000 | 0.7000 | 3.0000 |
| Agentic | 0.8833 | 1.0000 | 1.0000 | 0.0323 | 0.6000 | 4.5000 |
| **Multi-Hop** | **0.8500** | **1.0000** | **1.0000** | 0.0870 | **0.7000** | 3.5000 |

Multi-Hop averages 1.1667 hops on this set and completes the chain
on 0.7500 of questions. The low average is itself a finding: on a
15-document corpus, hop 1 often retrieves both documents at once,
so chaining is only needed when coverage says so.

### Other documented sets (Multi-Hop row; full tables in metrics.json)

| Set | Recall@3 | Answered | Refusal | Unsupported | Chain success | Avg hops |
|---|---:|---:|---:|---:|---:|---:|
| Combined | 0.9821 | 1.0000 | 1.0000 | 0.0000 | 0.9643 | 1.1471 |
| Reflection | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.8333 | 1.2500 |
| Fallback | 0.0000 | 0.3750 | 1.0000 | 0.0000 | 0.0000 | 1.0000 |
| Relationship | 0.7250 | 0.9000 | 1.0000 | 0.1818 | 0.3000 | 1.6667 |
| Agentic | 0.7000 | 0.8000 | 1.0000 | 0.0000 | 0.2000 | 1.3333 |

### Grand total (all sets, 72 in-scope + 20 out-of-scope)

| System | Recall@3 | Answered | Refusal | Unsupported | Chain success | Avg evidence |
|---|---:|---:|---:|---:|---:|---:|
| Naive | 0.7535 | 0.7639 | 0.8000 | 0.1678 | 0.4028 | 3.0000 |
| Multi-Query | 0.7627 | 0.8333 | 0.8000 | 0.1576 | 0.4583 | 3.0000 |
| Hybrid | 0.7650 | 0.7639 | 0.8500 | 0.1754 | 0.4583 | 2.2500 |
| Self-RAG | 0.7581 | 0.8750 | 1.0000 | 0.0127 | 0.5139 | 2.4783 |
| Corrective | 0.8935 | 0.9861 | 0.9000 | 0.0000 | 0.6250 | 4.7935 |
| GraphRAG | 0.8218 | 0.9167 | 1.0000 | 0.0116 | 0.6944 | 3.0000 |
| Agentic | 0.9479 | 0.9861 | 0.9000 | 0.0052 | 0.8472 | 3.4130 |
| Multi-Hop | 0.7812 | 0.8889 | 1.0000 | 0.0494 | 0.6111 | 3.4565 |

Multi-Hop grand-total cost: 1.2391 average hops, chain complete on
0.5870 of questions; stop reasons are chain_complete 54,
chain_broken_no_evidence 28, max_hops 8, no_new_bridge 2.

### Honest read of these numbers

Chaining buys bridge-question success, not general quality. On the
multi-hop set, Multi-Hop ties GraphRAG on chain success (0.7000)
and beats every single-retrieval system (0.2000–0.4000), at 1.1667
average hops — but GraphRAG's recall is higher (0.9667 vs 0.8500)
because its prebuilt graph sees relationships the chain only finds
if hop 1 surfaces them. That is the core trade-off: graph structure
is paid for offline and sees everything; chaining is paid per query
and sees only what it retrieved.

Elsewhere the chain is not the best tool and the numbers say so:
relationship success 0.3000 vs GraphRAG/Agentic 0.5000, agentic-set
success 0.2000 vs Agentic 1.0000, fallback recall 0.0000 by design,
and unsupported sentences 0.0494 grand total vs Self-RAG/Corrective
0.0000–0.0127 — later-hop sentences are graded against the original
question, and bridge evidence can look irrelevant to it. A chain
also breaks in ways a single retrieval cannot: wrong bridge, weak
hop, or no bridge to a new document each end the chain early, and
the trace shows which.

## Examples

Two-hop chain — hop 1 finds the control, the bridge names where to
look next, hop 2 retrieves the document hop 1 graded Incorrect:

```text
Q: My model memorises noise. What control should I use, and which
   variant of that control sets some weights to exactly zero?
  hop 1: regularisation#c0:Ambiguous, overfitting#c0:Incorrect
         coverage entity 0.0 goal 0.5556
         [Hop] bridge 'regularisation' -> ['overfitting']
  hop 2: overfitting#c0:Ambiguous (re-graded under the bridge query)
         coverage entity 1.0 goal 0.7778
         [Complete] coverage reached
A: L1 can shrink some coefficients exactly to zero ... [regularisation#c0]
   Overfitting means the model learns noise ... [overfitting#c0]
```

Bridge to the evaluation document:

```text
Q: The generator sounds fluent but its answer is unsupported. How is
   the search step measured, and what must each passage preserve so
   it can be inspected?
  hop 1: rag-basics#c1:Correct, chunking#c1:Correct
         [Hop] bridge 'retrieval' -> ['rag-evaluation']
  hop 2: rag-evaluation#c0:Ambiguous -> [Complete]
A: ... fluent but unsupported answer [rag-basics#c1]
   Preserve document and chunk identifiers ... [chunking#c1]
   Recall at k asks whether the needed evidence appears ... [rag-evaluation#c0]
```

Direct questions stop at one hop; out-of-scope questions break the
chain at hop 1 and refuse. Full traces are in `outputs/examples.json`.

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

The series verdict: there is no best architecture, only a best match
to a failure mode. Each project fixed one measured failure and left
the others visible — paraphrase, exact terms, answer discipline,
coverage, relationships, tool choice, and finally chaining. In
production these compose (hybrid retrieval inside a corrective,
self-checking, multi-hop agent over a graph), and the engineering
work is measuring which failure your users actually hit before
paying for the machinery that fixes it.

## How to run

```bash
cd project-08-multi-hop-rag
python3 code/multi_hop_rag.py
python3 -m unittest discover -s code -v
```

The demo prints hop traces for four examples, the full eight-system
evaluation, and the final series comparison, and writes
`outputs/metrics.json` and `outputs/examples.json`.

## Honest limits

- Bridge extraction is a hand-written entity lexicon, not LLM
  extraction; bridges outside the lexicon are invisible.
- Hop queries are a template (bridge + aliases + goal terms), not
  LLM-written follow-ups; goal terms can dilute the bridge signal.
- Completeness is coverage of entities/terms/clauses, not semantic
  judgement; a chain can complete with the wrong documents or stop
  partial with the right ones.
- The corpus is tiny (15 documents), so hop 1 often retrieves both
  chain documents at once and average hops stay low. On a large
  corpus, chaining matters more and breaks more often.
- Primary corpus only by design: no coverage gain, fallback recall
  0.0000. Chaining over a fallback source is Corrective/Agentic
  territory in this series.
- Extractive answers only; no generation, so answer fluency and
  synthesis quality are not measured here.

## Interview questions this project prepares you for

- What is multi-hop RAG, and how does it differ from agentic RAG
  and GraphRAG?
- How do you formulate the next hop's query, and what goes wrong
  when the bridge entity is wrong?
- When do you stop hopping? What are your completeness, budget and
  loop-prevention rules?
- How do you evaluate a chain: recall per hop, chain success,
  average hops, partial-answer rate?
- Why can a chunk graded irrelevant at hop 1 be the right evidence
  at hop 2?
- When is multi-hop the wrong tool despite multi-step questions?

## Files

- `code/multi_hop_rag.py` — chain, bridge extraction, evaluation
- `code/test_multi_hop_rag.py` — 10 tests
- `outputs/metrics.json` — all eight systems, all documented sets,
  final series comparison
- `outputs/examples.json` — four traced examples
- `LEARNING-NOTES.md` — what to be able to explain
