# Learning Notes — Project 7: Agentic RAG

## The one-sentence idea

Agentic RAG plans per question: decompose into sub-goals, choose a tool
for each, grade what comes back, re-plan when evidence is weak, and
stop on budget, satisfaction or loop prevention — with every decision
logged.

## What to be able to explain

- **The loop is the architecture.** Plan → act → observe → decide.
  Earlier projects are fixed pipelines; the agent's contribution is
  choosing among them per sub-goal and reacting to weak observations.
  Here the planner is documented rules, not an LLM — say so plainly.
- **Decomposition is fragile.** Splitting on ", and" and semicolons
  works for known shapes. Short follow-ups ("What do we watch?") must
  merge into the clause they refer to, and numeric context must attach
  to the clause that uses it, or sub-goals become empty or unanswerable.
- **Routing order is a policy.** Calculation and lookup cues first,
  then global cues, fallback topics, exact codes, entity counts,
  paraphrase phrases, plain search last. Every order creates false
  positives: "ML engineer salary" routes to Hybrid because ML is an
  acronym; three entities route exact-term lists to the graph. Measure
  outcomes per set, not just routing intentions.
- **Observation grading makes retrieval a decision.** Correct /
  Ambiguous / Incorrect verdicts plus an overlap floor decide
  satisfied versus re-plan. Relationship sub-goals need usable
  evidence from two documents. Weak grading has a cost: the
  exact-chunk-size question is refused here although Self-RAG answers
  it partially.
- **Budgets and memory are safety, not decoration.** Six tool calls
  maximum, no tool repeated per sub-goal, visited-chunk memory across
  steps, and re-planning stops when a tool adds no new evidence. Loop
  prevention triggered on 27.5% of grand-total questions.
- **Cost is part of the result.** Recall over up to six evidence
  chunks after several tool calls must be reported with average steps,
  tool calls and evidence size, or the comparison is rigged.

## Numbers worth remembering

- Agentic set (designed for tool choice): agent recall@3 1.0000,
  multi-step success 1.0000, unsupported 0.0000, at 2.0000 average
  tool calls and 4.4167 evidence chunks. Best earlier system:
  Corrective recall 0.8583, GraphRAG success 0.4000.
- Grand total (62 in-scope + 18 out-of-scope): agent recall 0.9583,
  success 0.8871, unsupported 0.0000, 1.4500 average tool calls,
  budget exhaustion 0.0000, loop prevention 0.2750.
- Combined set: GraphRAG alone still wins recall (1.0000 vs agent
  0.9821). Planning does not automatically beat the best single tool.
- Reflection set: agent answered 0.8333, refusal 0.6667; Self-RAG and
  GraphRAG are 1.0000 / 1.0000. Grading discipline plus fallback
  access trades refusal cleanliness for coverage.
- Fallback set: agent matches Corrective recall 1.0000 with 2.7000
  evidence chunks and 1.1000 tool calls versus Corrective's 6.0000
  chunks, because routing goes straight to the fallback tool.
- Tool use grand total: multi_query 34, graph_global 27, naive 21,
  corrective_fallback 18, hybrid 11, graph_local 2, calculator 2,
  structured_lookup 1. Rare tools still matter on their questions.

## Traps this project exposes

- **A designed test set flatters the design.** The agentic set needs
  exactly the decompositions and tools built here. Perfect scores
  prove the mechanism, not generalisation. The earlier sets are the
  regression check.
- **Recall without cost is marketing.** More tool calls and a larger
  evidence list mechanically raise recall. Always pair recall with
  steps, tool calls and evidence size.
- **Re-planning can loop.** Without visited memory and a no-new-
  evidence stop, weak questions burn the whole budget re-reading the
  same chunks. Out-of-scope questions are where loops hide.
- **The router is a new failure mode.** Wrong decomposition or wrong
  first tool wastes budget and can miss evidence the best single
  system finds, as on the combined set.
- **Fallback access changes refusal behaviour.** Routing lure
  questions to a fallback corpus turns refusals into partial answers.
  Sometimes that is coverage; sometimes it is answering what should
  be refused. Decide per product, measure both rates.
- **Calculator output is uncited by design.** Inputs come from the
  question. Label calculations clearly and keep the arithmetic tool
  sandboxed: AST whitelist, no arbitrary code execution.

## What production Agentic RAG would change

An LLM or learned planner with evaluated plan quality, tool schemas
with typed inputs/outputs, parallel sub-goal execution, per-tool
latency and cost budgets, human approval gates for any write action,
sandboxed code/tool execution, trace-based debugging and replay, and
routing learned or A/B-tested per question type. Evaluation stays
separable: decomposition accuracy, tool-choice accuracy, observation
grading, loop/budget behaviour, final recall, groundedness, refusal,
latency and cost per answered question.

## Bridge to Project 8 (Multi-Hop RAG)

The agent chooses tools per sub-goal, but each sub-goal is still
answered from evidence retrieved in one step. Multi-hop questions need
evidence chained across documents, where the second retrieval depends
on what the first one found. The trace, budget and grading discipline
built here are what keep that chaining honest.
