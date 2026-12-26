# Project 7 — Agentic RAG

Agentic RAG for questions that need more than one retrieval strategy:
compound questions, calculation plus explanation, relationship plus
fallback topics, and structured lookups. Python end to end, standard
library only, zero paid APIs or API keys, original code and corpus text.

## Honest scope: rule-based planner simulation, not an LLM agent

Real agentic RAG usually uses an LLM planner that writes a plan, picks
tools, reads observations and decides when to stop. This teaching
version does not. The planner, router and observation grader are
documented deterministic rules, so every sub-goal, tool choice,
observation grade and re-planning decision can be inspected in each
answer's `agent_trace`. The loop being taught is real — plan, act,
observe, re-plan, stop — but the judgement inside it is rules, not a
model. An LLM planner would generalise to unseen phrasings and tool
combinations; it would also need its own evaluation for plan quality,
tool-choice errors, loops and cost, which is exactly what the trace and
metrics here are designed to measure.

The tools are the earlier projects reused unchanged, plus two small
original tools. The agent may spend several tool calls and return up to
six evidence chunks, so its recall is reported together with average
steps, tool calls and evidence size. The gain is bought with cost, and
the cost is measured rather than hidden.

## Learning objectives

1. How a planner decomposes a compound question into sub-goals, and why
   short follow-up clauses ("What do we watch?") must merge back into
   the clause they refer to instead of becoming empty sub-goals.
2. How a router chooses tools by sub-goal type — calculation, lookup,
   relationship, fallback topic, exact term, paraphrase, direct — and
   how routing order creates false positives that must be measured.
3. How observation grading turns retrieval into a decision: satisfied,
   re-plan with a different tool, or stop.
4. Why agents need a step budget, visited-evidence memory and loop
   prevention, and how to measure budget exhaustion and prevented
   loops instead of assuming they never happen.
5. How to score multi-step success and tool cost separately from
   recall, answered rate, refusal and unsupported sentences.

## Architecture

```text
Question
   |
Planner: decompose into sub-goals (compound split, follow-up merge,
         numeric context attached to the clause that uses it)
   |
Router per sub-goal (documented rules, in order):
   calculation cue + numbers      -> calculator
   "which documents mention X"    -> structured_lookup
   global/connection cue          -> graph_global
   fallback topic phrase          -> corrective_fallback
   exact code/acronym             -> hybrid_search
   >= 3 matched entities          -> graph_global
   2 entities + connection cue    -> graph_local
   lay paraphrase phrase          -> multi_query_search
   otherwise                      -> naive_search
   |
Executor loop, step budget = 6 tool calls:
   run tool -> grade observation (Project 5 evaluator)
            -> satisfied? next sub-goal
            -> weak? re-plan with the next tool in the chain
            -> no new evidence? stop (loop prevention)
            -> budget spent? stop (budget exhaustion)
   visited-chunk memory across all steps; no tool repeats per sub-goal
   |
Extractive cited synthesis per sub-goal (document-diverse,
Incorrect chunks dropped), partial answer with gap stated, or refusal
```

## Tools

| Tool | Source | What it does |
|---|---|---|
| `naive_search` | Project 1 | TF-IDF search over the primary corpus |
| `multi_query_search` | Project 2 | Concept expansion + Reciprocal Rank Fusion |
| `hybrid_search` | Project 3 | BM25 + TF-IDF fused retrieval |
| `graph_local` | Project 6 | Entity neighbourhood traversal (1 hop) |
| `graph_global` | Project 6 | Community summaries + 2-hop neighbourhood |
| `corrective_fallback` | Project 5 | Local fallback corpus search (no live web) |
| `calculator` | Original | Safe AST arithmetic; only numbers and `+ - * /` |
| `structured_lookup` | Original | Graph entity → documents/chunks lookup |

Re-planning chains try the tool that fixes a different failure mode:
for example `naive_search → multi_query_search → hybrid_search →
corrective_fallback`, and `graph_global → multi_query_search →
corrective_fallback`. Calculator and lookup are deterministic, so they
have no re-plan chain.

## Observation grading and stop conditions

- Every retrieved chunk is graded Correct / Ambiguous / Incorrect by
  Project 5's deterministic evaluator.
- A sub-goal is **satisfied** when at least one chunk grades Correct or
  Ambiguous with at least two overlapping terms. Relationship
  sub-goals additionally need usable evidence from two documents,
  because one document cannot answer a connection question.
- A **weak** observation re-plans with the next tool in the chain,
  while budget remains.
- If a re-plan tool returns **no new chunks**, re-planning stops for
  that sub-goal: evidence is not changing, and continuing would loop
  over the same chunks. This is recorded as `loop_prevented`.
- The **step budget** is 6 tool calls per question. Spending it stops
  execution and is recorded as `budget_exhausted`; unanswered
  sub-goals make the answer partial.
- Synthesis keeps extractive sentences per sub-goal, document-diverse
  first, drops sentences from Incorrect chunks, and states the gap
  when a sub-goal or an exact/guaranteed-style request is unsupported.
  Calculator sentences are uncited because their inputs come from the
  question, not the corpus.

## Agentic evaluation set (documented change)

Project 7 adds 10 in-scope multi-step / tool-choice questions plus 2
out-of-scope questions. The in-scope questions need more than one tool
or sub-goal: regularisation plus gradient boosting (primary +
fallback), paraphrase plus SVM margin, precision/recall/calibration
plus LoRA, exact-term plus paraphrase, two calculation-plus-explanation
questions with expected numeric results (precision 75%, recall 70%), a
structured lookup plus definition, chunking/embeddings/citations plus
HNSW, feature scaling plus drift monitoring, and backpropagation plus
an exact XGBoost learning-rate request. Relevant documents span both
corpora where the question does. All seven systems are measured on
this set and on the earlier combined, reflection, fallback and
relationship sets.

**Multi-step success** means: answered, recall at least 0.75, and
citations covering at least two relevant documents (one for
single-document questions), or the expected calculation result present
in the answer for calculation questions. Recall is over the returned
evidence list, as in Projects 5–6; the agent returns up to six chunks
after several tool calls, so average evidence size, steps and tool
calls are reported with it. Unsupported-sentence rate uses Project 5's
deterministic evaluator for every system.

This set was designed to need tool choice, so a perfect agent score on
it proves the mechanism works on questions of this shape — not that a
rule-based planner generalises. The earlier sets below are the check
that the agent does not break ordinary questions.

## Evaluation

Same primary and fallback corpora, top-k = 3 per tool. Full
per-question rows, tool distributions and cost metrics are in
`outputs/metrics.json`.

### Agentic set (new in Project 7)

| System | Recall@3 | Hit | Answered | Refusal | Unsupported | Multi-step success | Avg evidence | Avg tool calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive | 0.6500 | 0.9000 | 0.8000 | 1.0000 | 0.1500 | 0.1000 | 3.0000 | — |
| Multi-Query | 0.6833 | 0.9000 | 0.9000 | 1.0000 | 0.1250 | 0.2000 | 3.0000 | — |
| Hybrid | 0.6500 | 0.9000 | 0.8000 | 1.0000 | 0.2083 | 0.2000 | 2.5000 | — |
| Self-RAG | 0.6833 | 0.9000 | 0.9000 | 1.0000 | 0.0833 | 0.2000 | 2.5000 | — |
| Corrective | 0.8583 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.3000 | 5.5000 | — |
| GraphRAG | 0.7583 | 0.9000 | 0.9000 | 1.0000 | 0.0000 | 0.4000 | 3.0000 | — |
| **Agentic** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **0.0000** | **1.0000** | 4.4167 | 2.0000 |

Agent cost on this set: average 2.0000 steps/tool calls per question,
budget exhaustion 0.0000, loop prevention triggered on 0.2500 of
questions. Tool use: corrective_fallback 6, naive_search 5,
graph_global 4, multi_query_search 4, calculator 2, hybrid_search 2,
structured_lookup 1.

### Combined set (harder paraphrase + exact-term)

Agentic recall@3 0.9821, answered 1.0000, refusal 1.0000, unsupported
0.0000, multi-step success 0.9643, at 1.1765 average tool calls.
GraphRAG still leads this set (recall 1.0000, success 1.0000): the
agent routes one paraphrase question to Multi-Query and misses the
second relevant document, which GraphRAG's entity ranking finds.
Planning does not automatically beat the best single tool.

### Reflection set

Agentic recall@3 1.0000, answered 0.8333, refusal 0.6667, unsupported
0.0000, at 2.0833 average tool calls. Self-RAG and GraphRAG answer
1.0000 with refusal 1.0000. The agent refuses the exact-chunk-size
question because its only evidence grades weak and re-planning adds no
new chunks — grading discipline costs one answered question — and,
like Corrective RAG, it partially answers the XGBoost and random
forest lures from the fallback corpus instead of refusing them.

### Fallback set

Agentic matches Corrective: recall@3 1.0000, answered 1.0000, refusal
1.0000, unsupported 0.0000 — with 2.7000 average evidence chunks and
1.1000 tool calls against Corrective's 6.0000 evidence chunks, because
the router sends fallback topics straight to the fallback tool instead
of retrieving primary evidence first.

### Relationship set

Agentic matches GraphRAG on recall@3 (0.7917), answered (1.0000),
refusal (1.0000) and multi-step success (0.5000), with unsupported
0.0000 against GraphRAG's 0.0333, at 1.3333 average tool calls. The
agent mostly routes these questions to the graph tool and adds
evidence grading on top.

### Grand total (all sets, 62 in-scope + 18 out-of-scope)

| System | Recall@3 | Hit | Answered | Refusal | Unsupported | Multi-step success | Avg evidence |
|---|---:|---:|---:|---:|---:|---:|---:|
| Naive | 0.7433 | 0.8548 | 0.7258 | 0.7778 | 0.1901 | 0.4194 | 3.0000 |
| Multi-Query | 0.7567 | 0.8548 | 0.8065 | 0.7778 | 0.1752 | 0.5000 | 3.0000 |
| Hybrid | 0.7567 | 0.8548 | 0.7258 | 0.8333 | 0.1915 | 0.4677 | 2.2125 |
| Self-RAG | 0.7567 | 0.8548 | 0.8548 | 1.0000 | 0.0153 | 0.5645 | 2.4750 |
| Corrective | 0.9059 | 1.0000 | 0.9839 | 0.8889 | 0.0000 | 0.6613 | 4.7250 |
| GraphRAG | 0.7984 | 0.8548 | 0.9032 | 1.0000 | 0.0136 | 0.6935 | 3.0000 |
| **Agentic** | **0.9583** | **1.0000** | **0.9839** | 0.8889 | **0.0000** | **0.8871** | 3.2500 |

Agent cost grand total: 1.4500 average steps/tool calls per question,
budget exhaustion 0.0000 at a budget of 6, loop prevention triggered
on 0.2750 of questions. Tool use across 80 questions:
multi_query_search 34, graph_global 27, naive_search 21,
corrective_fallback 18, hybrid_search 11, graph_local 2, calculator 2,
structured_lookup 1.

### Honest read of these numbers

- **Tool choice is the win.** On questions needing two strategies, no
  single earlier system exceeds 0.4000 multi-step success; the agent
  reaches 1.0000 by decomposing and routing each part. Grand-total
  recall rises to 0.9583 (best earlier: Corrective 0.9059) and
  multi-step success to 0.8871 (best earlier: GraphRAG 0.6935).
- **The win is bought, and the price is visible.** The agent averages
  1.4500 tool calls and 3.2500 evidence chunks per question grand
  total, and 2.0000 calls with 4.4167 chunks on the agentic set.
  Recall over a larger evidence list is not free; compare the cost
  columns, not only the recall column.
- **Planning can also lose.** On the combined set GraphRAG alone beats
  the agent (recall 1.0000 vs 0.9821), and on reflection questions
  Self-RAG/GraphRAG refuse more cleanly (1.0000 vs 0.6667). A router
  is another component that can be wrong.
- **Budget exhaustion never triggers at budget 6** on these sets
  (0.0000). The mechanism is tested with a budget of 1, but these
  questions do not stress it; longer compound questions would.
- **Loop prevention does real work**: it stops re-planning on 0.2750
  of questions, mostly out-of-scope and weak-evidence cases where a
  second tool returns the same chunks. Without it, the agent would
  burn its budget re-reading identical evidence.
- **The agentic set is designed for this architecture.** Perfect
  scores there show the loop works on compound/tool-choice questions
  of known shapes. Unseen phrasings, new tools and ambiguous
  decompositions are where a rule-based planner breaks first.

## Examples

Compound primary + fallback:

```text
Q: How do L1 and L2 regularisation differ, and how does gradient
   boosting build trees to fix errors?
plan: sg1 [relationship] -> graph_global
      sg2 [fallback_topic] -> corrective_fallback
step 1: graph_global -> regularisation#c0:Correct,
        overfitting#c0:Correct, cross-validation#c0:Ambiguous
        [subgoal_satisfied]
step 2: corrective_fallback -> fallback-gradient-boosting#c0:Correct,
        #c2:Correct, #c1:Ambiguous [subgoal_satisfied]
stop: all_subgoals_satisfied | tool calls 2 | replans 0
A: Regularisation penalises complexity ... [regularisation#c0]
   L1 can shrink some coefficients exactly to zero ...
   [regularisation#c0] Gradient boosting builds decision trees one
   after another ... [fallback-gradient-boosting#c0]
```

Calculation plus explanation:

```text
Q: A model flags 80 cases and 60 are truly positive. Compute precision
   as a percentage, and explain why precision and recall trade off at
   a threshold.
plan: sg1 [calculation] -> calculator
      sg2 [relationship] -> graph_global
step 1: calculator -> precision = 60.0 / 80.0 * 100 = 75%
step 2: graph_global -> precision-recall#c1:Ambiguous, ...
A: Calculation: precision = 60.0 / 80.0 * 100 = 75%. Choose the
   operating threshold from the cost of a false alarm versus the cost
   of a missed case ... [precision-recall#c1]
```

Weak evidence, re-plan, loop prevention, refusal:

```text
Q: What is the capital of France?
step 1: naive_search -> all Incorrect [replan_weak_evidence]
step 2: multi_query_search -> same chunks [stop_no_new_evidence]
stop: tools_exhausted | tool calls 2 | replans 1
A: I do not have enough evidence in the knowledge base to answer that.
```

Full traces — plan with routing reasons, per-step observations with
verdicts, new/seen chunks, decisions, visited memory and stop reason —
are in `outputs/examples.json`.

## How to run

```bash
cd project-07-agentic-rag
python3 code/agentic_rag.py
python3 -m unittest discover -s code -v
```

The demo prints compound, calculation, lookup and refusal examples
with full plan/step traces, the seven-system evaluation with cost
metrics, and writes `outputs/metrics.json` and `outputs/examples.json`.

## Honest limits

- The planner is rules, not a model. Decomposition splits on documented
  connectors; a compound question phrased differently can stay one
  sub-goal or split wrongly, and routing cues are hand-written for
  this corpus and tool set.
- Routing order creates false positives: acronyms route to Hybrid even
  in out-of-scope questions ("ML engineer salary"), and three matched
  entities route to the graph even for exact-term lists. Measured
  outcomes are still strong here, but routing accuracy itself is not
  separately labelled.
- Observation grading reuses Project 5's evaluator thresholds. Weak
  grading can stop a sub-goal that a better tool would have answered;
  the exact-chunk-size refusal is that failure, kept visible.
- The calculator only handles documented templates (precision/recall
  style, part/whole percentage, difference, ratio). It is not a
  general maths solver, and its sentences are uncited by design.
- The fallback tool still searches a local secondary corpus, not the
  live web. Agent coverage is exactly the union of its tools' corpora.
- The corpus is tiny (15 primary + 9 fallback documents). Perfect
  agentic-set scores are a mechanism proof on designed questions, not
  production evidence.
- No tool here can take a real-world action. A production agent with
  write tools needs approval gates, sandboxing and audit logs beyond
  anything measured in this project.

## Interview questions this project prepares you for

1. When does an agentic planner beat a fixed RAG pipeline, and when is
   it just extra cost and failure modes?
2. How do you evaluate plan quality and tool choice separately from
   final answer quality?
3. What stop conditions prevent agent loops, and how do you measure
   budget exhaustion and loop prevention in production?
4. Your agent improved recall but spent more tool calls. How do you
   report that trade-off honestly?
5. How would you replace the rule-based planner with an LLM planner
   while keeping traces, budgets and refusal behaviour?

## Files

- `code/agentic_rag.py` — planner, router, tools, executor loop,
  observation grading, synthesis, evaluation, demo.
- `code/test_agentic_rag.py` — 10 tests.
- `outputs/metrics.json` — seven-system evaluation on all documented
  sets, with agent cost metrics and per-question rows.
- `outputs/examples.json` — compound/calculation/lookup/refusal
  examples with full agent traces.
- `LEARNING-NOTES.md` — concepts and traps to be able to explain.
