# RAG Architectures — A Learning Series

Eight retrieval-augmented generation (RAG) architectures, built one by one
in a single repository by Nitin Sethi / Unwrapping AI. The purpose is
learning: each project is small enough to read end to end, uses original
code, and is measured before the next architecture is added.

No paid APIs or API keys are required for Project 1. Later projects will
state their requirements explicitly before anything is added.

## Roadmap

| # | Project | What it teaches | Status |
|---|---|---|---|
| 1 | [Naive RAG](project-01-naive-rag/) | Chunking, TF-IDF retrieval from scratch, grounded cited answers, refusal, recall@k evaluation | Built |
| 2 | Multi-Query RAG | Generating several query rewrites and merging retrieved evidence | Planned |
| 3 | Hybrid Search RAG | Combining keyword (BM25-style) and vector retrieval | Planned |
| 4 | Self-RAG | The system critiques its own retrieval and answer before responding | Planned |
| 5 | Corrective RAG | Detecting weak retrieval and correcting it before answering | Planned |
| 6 | GraphRAG | Entities and relationships as a graph for connected questions | Planned |
| 7 | Agentic RAG | A planner that chooses tools and retrieval steps | Planned |
| 8 | Multi-Hop RAG | Chaining evidence across documents for multi-step questions | Planned |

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

## Rules for this series

- Original code and original corpus text; external posts are inspiration
  for the topic list only, never copied.
- One architecture at a time, understood and measured before moving on.
- Each project is approved before it is posted to GitHub, LinkedIn, or
  turned into a reel.
- Honest limits in every README: what the project does not prove matters
  as much as the headline metric.
