# Project 6 — GraphRAG

GraphRAG for questions that connect concepts across documents, and for
corpus-wide theme questions. Python end to end, standard library only,
zero paid APIs or API keys, original code and corpus text.

## Honest scope: deterministic graph, not LLM extraction

Real GraphRAG systems usually use an LLM to extract entities and
relationships and to write community summaries. This teaching version
does not. Extraction is a documented entity lexicon plus sentence
co-occurrence rules, community detection is deterministic label
propagation, and community summaries are extractive sentences with chunk
citations. Every node, edge, community and routing decision can be
inspected in `outputs/graph.json` and in each answer's `graph_trace`.

GraphRAG here searches only the primary corpus from Project 1. It does
not use Project 5's local fallback corpus, so it is expected to fail the
fallback-only questions. That failure is measured and reported below.

## Learning objectives

1. How entities and relationships turn a chunk store into a graph with
   provenance: every relationship edge lists the chunks and sentences it
   came from.
2. How community detection groups related concepts, and why generic hub
   words must be excluded or the graph collapses into one community.
3. The difference between local search (entity neighbourhood traversal)
   and global search (community summaries for corpus-wide questions),
   and how to route between them with documented rules.
4. Why relationship questions need document-diverse evidence: three
   chunks from one document cannot answer a three-document question.
5. How to measure relationship success separately from recall, answered
   rate, refusal and unsupported sentences.

## Architecture

```text
Primary corpus chunks (Project 1, unchanged)
        |
Entity extraction (documented lexicon + aliases)
        |
Sentence-level relationships (cue-word labels, chunk provenance)
        |
Graph: 51 entity nodes, 25 chunk nodes,
       111 relationship edges, 105 mention edges
        |
Communities: deterministic weighted label propagation
             -> 11 communities, sizes [9, 9, 9, 7, 5, 4, 2, 2, 2, 1, 1]
        |
Extractive community summaries (top entities + cited sentences)
        |
Question -> matched entities -> route
        |                         |
   Local search              Global search
   1-hop neighbourhood       community ranking +
   + chunk retrieval         2-hop neighbourhood
        |                         |
Document-diverse evidence (one chunk per document first)
        |
Evidence grading (Project 5 evaluator; Incorrect chunks dropped)
        |
Extractive cited answer, partial answer with gap stated, or refusal
```

## Graph construction rules

- **Entities:** a hand-written lexicon maps canonical concepts (for
  example `overfitting`, `threshold`, `chunking`) to aliases
  (`memorising`, `operating threshold`, `pieces of text`). Generic words
  such as "model", "data" and "training" are deliberately excluded.
- **Relationships:** two entities mentioned in the same sentence get an
  edge. The label comes from cue words in that sentence
  (`controls_or_supports`, `measures_or_estimates`,
  `affects_or_depends_on`, `risk_or_protection`, `decision_tradeoff`,
  `monitors_or_triggers`), defaulting to `co_occurs_with`. Edge weight is
  the number of supporting sentences; provenance chunk IDs, document IDs
  and sentences are stored on every edge.
- **Communities:** weighted label propagation. Each entity starts with
  its own label and repeatedly adopts the neighbour label with the
  greatest total edge weight; ties go to the smallest label and updates
  run in sorted order, so the result is deterministic. Isolated entities
  (`monitoring`, `retraining`) form singleton communities.
- **Summaries:** each community summary lists its top entities by
  weighted degree and up to three representative sentences, one per
  chunk, each with its citation.

Largest communities found: a validation/leakage community
(cross-validation, class imbalance, data leakage, grouped folds,
scalers, stratified folds, time-based splits, imputers), a
regularisation community (validation, feature selection,
regularisation, early stopping, coefficients, L1), a retrieval
community (passages, retrieval, generator, hit rate, recall at k,
chunking, citations, RAG), a metrics community (recall, ROC AUC,
threshold, precision, confusion matrix, PR AUC, accuracy) and a
bias/variance community (generalisation, variance, noise, overfitting,
bias). These are recognisable topics, which is the sanity check that
the graph means something.

## Routing rules

- **Global** when the question contains a global cue (`overall`,
  `across`, `themes`, `connected`, `relationship`, `connect`,
  `together`, `summarise`, ...) or matches at least three entities.
  Global search ranks communities, traverses two hops, and may fill
  answer breadth from community summaries.
- **Local** otherwise: one-hop neighbourhood traversal plus chunk
  retrieval around the matched entities.
- Corpus-wide theme questions rank broad, well-connected communities
  rather than only the community containing one matched word.
- Evidence ranking combines TF-IDF score, matched-entity presence,
  neighbour-entity presence and community membership, then selects at
  most one chunk per document before allowing duplicates. This document
  diversification is what relationship questions need.
- Retrieved chunks are graded with Project 5's deterministic evaluator;
  sentences from `Incorrect` chunks are not used. Exact/guaranteed/
  version-style requests that the evidence does not cover become partial
  answers with the gap stated. No anchored evidence means refusal.

## Relationship/global evaluation set (documented change)

Project 6 adds 10 in-scope relationship/global questions whose relevant
evidence spans two to four documents (for example bias/variance/
overfitting/regularisation; chunking/embeddings/RAG evaluation;
leakage/grouped and time-based splits/drift; and one corpus-wide themes
question), plus 2 out-of-scope questions. All six systems are measured
on this set and on the earlier combined, reflection and fallback sets.

**Relationship success** means: answered, recall@3 at least 0.75, and
citations covering at least two relevant documents. The 0.75 threshold
exists because the themes question labels four relevant documents while
top-k is three. Unsupported-sentence rate uses Project 5's deterministic
evaluator for every system.

## Evaluation

Same primary corpus, top-k = 3. Full per-question rows are in
`outputs/metrics.json`.

### Relationship set (new in Project 6)

| System | Recall@3 | Hit | Answered | Refusal | Unsupported | Relationship success |
|---|---:|---:|---:|---:|---:|---:|
| Naive | 0.6583 | 1.0000 | 0.9000 | 0.5000 | 0.2333 | 0.1000 |
| Multi-Query | 0.6583 | 1.0000 | 0.9000 | 0.5000 | 0.2333 | 0.1000 |
| Hybrid | 0.6917 | 1.0000 | 0.9000 | 0.5000 | 0.2333 | 0.2000 |
| Self-RAG | 0.6583 | 1.0000 | 0.7000 | 1.0000 | 0.0000 | 0.1000 |
| Corrective | 0.6583 | 1.0000 | 0.9000 | 1.0000 | 0.0000 | 0.1000 |
| **GraphRAG** | **0.7917** | **1.0000** | **1.0000** | **1.0000** | 0.0333 | **0.5000** |

### Combined set (harder paraphrase + exact-term)

| System | Recall@3 | Answered | Refusal | Unsupported |
|---|---:|---:|---:|---:|
| Naive | 0.9643 | 0.8929 | 1.0000 | 0.0364 |
| Multi-Query | 0.9821 | 1.0000 | 1.0000 | 0.0462 |
| Hybrid | 0.9821 | 0.8929 | 1.0000 | 0.0822 |
| Self-RAG | 0.9821 | 1.0000 | 1.0000 | 0.0000 |
| Corrective | 0.9643 | 1.0000 | 1.0000 | 0.0000 |
| **GraphRAG** | **1.0000** | **1.0000** | **1.0000** | 0.0139 |

### Reflection set

GraphRAG matches Self-RAG: recall@3 1.0000, answered 1.0000, refusal
1.0000, unsupported 0.0000. Naive/Multi-Query/Hybrid keep their high
unsupported rates (0.6875–0.7857); Corrective refusal is 0.6667 because
its fallback answers two former lures partially.

### Fallback set

GraphRAG recall@3 is **0.0000**, answered 0.3750, refusal 1.0000 — the
same failure as Naive/Multi-Query/Hybrid/Self-RAG, because the answers
exist only in Project 5's secondary corpus. Corrective remains 1.0000
recall there. A graph over the wrong corpus cannot invent coverage.

### Grand total (all sets)

| System | Recall@3 | Hit | Answered | Refusal | Unsupported | Relationship success |
|---|---:|---:|---:|---:|---:|---:|
| Naive | 0.7612 | 0.8462 | 0.7115 | 0.7500 | 0.1980 | 0.0192 |
| Multi-Query | 0.7708 | 0.8462 | 0.7885 | 0.7500 | 0.1858 | 0.0577 |
| Hybrid | 0.7772 | 0.8462 | 0.7115 | 0.8125 | 0.1880 | 0.0577 |
| Self-RAG | 0.7708 | 0.8462 | 0.8462 | 1.0000 | 0.0000 | 0.0769 |
| Corrective | 0.9151 | 1.0000 | 0.9808 | 0.8750 | 0.0000 | 0.0192 |
| GraphRAG | 0.8061 | 0.8462 | 0.9038 | 1.0000 | 0.0165 | **0.1923** |

### Honest read of these numbers

- **Graph structure helps connected questions.** Relationship recall
  rises to 0.7917 (earlier systems 0.6583–0.6917) and relationship
  success to 0.5000 (earlier 0.1000–0.2000), with answered and refusal
  both 1.0000 on that set.
- **It also helps ordinary retrieval here** (combined recall 1.0000),
  because entity matching plus document diversification is a strong
  ranking signal on this tiny corpus. Do not generalise that to large
  corpora without re-measuring.
- **Unsupported rate is low but not zero** (0.0333 relationship,
  0.0165 grand total). Self-RAG and Corrective remain at 0.0000 because
  they explicitly drop or grade evidence before answering; GraphRAG
  borrows Project 5 grading but still answers more broadly.
- **Coverage is unchanged.** Fallback recall stays 0.0000. GraphRAG and
  Corrective RAG fix different failure modes: connection versus
  coverage. A production system may need both.
- **The themes question is the weakest case.** Its four labelled
  relevant documents cannot all fit in top-3, and community summaries
  answer with breadth rather than the exact labelled documents. Global
  search quality needs its own evaluation design at larger scale.

## Examples

Local search:

```text
Q: What does probability calibration mean?
route: local | matched: ['calibration', 'probabilities']
neighbours: ['roc auc', 'threshold', 'validation']
A: Check reliability plots or calibration error on held-out data before
using scores as probabilities for business decisions. [calibration#c0]
AUC does not tell you whether predicted probabilities are calibrated...
[roc-auc#c0]
```

Global relationship search:

```text
Q: How do bias, variance, overfitting and regularisation connect?
route: global | matched: ['bias', 'variance', 'overfitting', 'regularisation']
A: In an interview, connect the diagnosis to evidence: similar train and
validation error suggests bias, while a large gap suggests variance.
[bias-variance#c1] Useful controls include more representative data,
simpler models, regularisation, early stopping, feature selection, and
honest validation. [overfitting#c0] Regularisation penalises complexity
so the model prefers simpler explanations... [regularisation#c0]
```

Global theme search routes to community summaries and answers with
cited sentences from several communities (drift, validation design,
threshold metrics). Out-of-scope questions refuse.

Full traces — matched entities, traversed edges with provenance,
communities used, evidence verdicts — are in `outputs/examples.json`.

## How to run

```bash
cd project-06-graphrag
python3 code/graph_rag.py
python3 -m unittest discover -s code -v
```

The demo prints graph statistics, local/global/theme/refusal examples,
the six-system evaluation, and writes `outputs/metrics.json`,
`outputs/examples.json` and `outputs/graph.json`.

## Honest limits

- The entity lexicon is hand-written for this corpus. New domains need
  new extraction; an LLM extractor would generalise better but would
  need its own precision/recall evaluation and provenance checks.
- Sentence co-occurrence is not true relation extraction. Cue-word
  labels are documented heuristics, and some edges only mean "mentioned
  together".
- Label propagation communities are unstable in general: small graph
  changes can flip labels. Deterministic tie-breaking makes this
  project reproducible, not universally correct.
- Community summaries are extractive, not synthesised. They cannot
  state a theme that no single sentence states.
- The corpus is tiny (15 documents, 25 chunks). Perfect combined recall
  is a ceiling effect, not production proof.
- GraphRAG does not fix missing coverage, stale data, or wrong source
  documents. It connects what is present.

## Interview questions this project prepares you for

1. When does GraphRAG beat plain vector retrieval, and when is it
   overkill?
2. How would you evaluate entity/relationship extraction quality before
   trusting the graph?
3. Local versus global search: how do you route, and what breaks when
   routing is wrong?
4. Why can community summaries hallucinate themes, and how do citations
   or extractive summaries control that?
5. Your graph improved relationship questions but not fallback coverage.
   What architecture would you combine it with, and why?

## Files

- `code/graph_rag.py` — extraction, graph, communities, local/global
  search, evaluation, demo.
- `code/test_graph_rag.py` — 10 tests.
- `outputs/graph.json` — nodes, relationship edges with provenance,
  mention edges, communities and summaries.
- `outputs/metrics.json` — six-system evaluation on all documented sets.
- `outputs/examples.json` — local/global/theme/refusal examples with
  full graph traces.
- `LEARNING-NOTES.md` — concepts and traps to be able to explain.
