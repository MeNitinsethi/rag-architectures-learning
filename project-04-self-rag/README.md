# Project 4 — Self-RAG

The fourth of eight RAG architectures in this learning series, in pure
Python (standard library only, no paid APIs, no API keys, no LLM).

Projects 1–3 changed how evidence is found. This project changes what
happens after retrieval: the system judges its own evidence and its own
draft before answering, revises once if the judgement is poor, and refuses
or answers partially when the evidence cannot support the full question.

## Honest scope: a teaching simulation

Real Self-RAG trains a model to emit reflection tokens during generation —
deciding whether to retrieve, whether a passage is relevant, whether a
generated segment is supported by evidence, and whether the answer is
useful. **This project does not train such a model.** Deterministic Python
rules simulate those reflection decisions so that every judgement is
inspectable, logged in a trace, and unit-tested. The architecture lesson
(the loop and its failure modes) is real; the reflection itself is rules,
not learned behaviour.

## Learning objectives

1. Why retrieval success is not answer success: irrelevant chunks can
   still produce fluent, cited, wrong answers.
2. How reflection decomposes into separate judgements: retrieve or not,
   relevant or not, supported or not, complete or not.
3. Why partial answers ("evidence covers part of this") beat both false
   confidence and blanket refusal.
4. How to measure unsupported sentences, not just recall and refusal.

## Architecture

```text
Question
   |
   v
[Retrieve?]  corpus knows any question term?
   | no ----------------> [Refuse]
   v yes
TF-IDF retrieval (Project 1 index, unchanged), top-3
   |
   v
[Relevant?] grade each chunk (score + term overlap + unknown-concept load)
   |
   v
Draft extractive cited answer from retrieved sentences
   |
   v
[Supported?] each sentence verbatim in its cited chunk
             AND that chunk graded relevant
   |
   v
[Useful?] question-term coverage + unsupported-request markers
   |  (exact value / guarantee / version / date the corpus cannot supply)
   v
Weak, incomplete, or unsupported draft?
   | yes -> revise once: Project 2 expanded multi-query retrieval,
   |        re-grade, re-draft, drop unsupported sentences
   v
[Answer] / [PartialAnswer] with the gap stated / [Refuse]
```

Every step is appended to `reflection_trace` in the result, so a wrong
decision can be located precisely instead of guessed at.

## Reflection rules (documented, not tuned per question)

- **Retrieve decision:** retrieve only if at least one question term exists
  in the corpus vocabulary; otherwise `[NoRetrieve]` and refuse.
- **Relevance grading:** a chunk is `[Relevant]` if it overlaps the
  question and either scores at least 0.22 (strong topical match), or
  scores at least 0.18 with at most one unknown question concept, or
  scores at least 0.12 with two or more overlapping terms and at most one
  unknown concept, or overlaps three or more terms. The unknown-concept
  load is what catches topical lures: "Which GPU is cheapest for training
  a 70B model?" matches generic words (*training*, *model*) but its real
  concepts are unknown to the corpus, so its chunks grade `[Irrelevant]`.
- **Support check:** a draft sentence is `[Supported]` only if it appears
  verbatim in its cited chunk **and** that chunk graded `[Relevant]`.
  Extractive sentences are always verbatim, so in this project
  "unsupported" means "cited to irrelevant evidence" — exactly the
  fluent-but-wrong failure reflection exists to catch.
- **Usefulness check:** complete if relevant evidence covers at least half
  the question terms, or the question contains no unsupported-request
  marker (*exact, guaranteed, capital, version, library, date, legal,
  hospital, cheapest, salary*). Lay paraphrases have low literal coverage
  even when answered well, so coverage alone must not label them partial.
- **Revision:** at most one retry, using Project 2's deterministic query
  expansion. Unsupported sentences are dropped, never rewritten.

## Evaluation

Same corpus (15 documents, 25 chunks), top-k = 3. Three documented sets:

- **Combined set** — Project 2's harder paraphrase set plus Project 3's
  exact-term set (28 in-scope, 6 out-of-scope), unchanged.
- **Reflection set** — new in Project 4 (6 partial-evidence, 6
  unsupported). Partial questions mix an answerable part with an
  unanswerable part (an exact hospital threshold, a library version, a
  guaranteed accuracy). Unsupported questions use topical lure words
  (XGBoost learning rate, GPU price, random-forest tree count). Correct
  behaviour: partial answer with the gap stated, or refusal.
- **Grand total** — both sets together (34 in-scope, 12 out-of-scope).

Unsupported-sentence rate is measured for every system with the same
deterministic grader: a cited sentence counts as unsupported when its
cited chunk grades `[Irrelevant]` for that question (using the producing
system's own query variants where it has them).

| Set | System | Recall@3 | Hit | Answered | Refusal | Unsupported sentences |
|---|---|---|---|---|---|---|
| Combined | Naive | 0.9643 | 1.0000 | 0.8929 | 1.0000 | 0.2545 |
| Combined | Multi-Query | 0.9821 | 1.0000 | 1.0000 | 1.0000 | 0.0923 |
| Combined | Hybrid | 0.9821 | 1.0000 | 0.8929 | 1.0000 | 0.3836 |
| Combined | Self-RAG | 0.9821 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| Reflection | Naive | 1.0000 | 1.0000 | 0.3333 | 0.5000 | 0.7857 |
| Reflection | Multi-Query | 1.0000 | 1.0000 | 0.5000 | 0.5000 | 0.6875 |
| Reflection | Hybrid | 1.0000 | 1.0000 | 0.3333 | 0.6667 | 0.7500 |
| Reflection | Self-RAG | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| Grand total | Naive | 0.9706 | 1.0000 | 0.7941 | 0.7500 | 0.3623 |
| Grand total | Multi-Query | 0.9853 | 1.0000 | 0.9118 | 0.7500 | 0.2099 |
| Grand total | Hybrid | 0.9853 | 1.0000 | 0.7941 | 0.8333 | 0.4353 |
| Grand total | Self-RAG | 0.9853 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |

Inside the Self-RAG loop itself, the first-pass draft contained 72
unsupported sentences out of 130 across the grand-total questions
(unsupported rate 0.5538); after grading, revision and dropping, the final
answers contain 0 unsupported sentences out of 81.

Honest reading: reflection does not improve recall over Multi-Query
(0.9821 combined for both) — it is not a retrieval improvement. What it
fixes is answer discipline: earlier systems answer lure questions with
sentences cited to irrelevant chunks (unsupported rates 0.21–0.44 grand
total) and either refuse partial questions outright or answer them without
stating the gap. Self-RAG answers all six partial questions partially,
refuses all six unsupported questions, and keeps the combined-set answered
rate at 1.0000. The cost is extra retrieval and grading work per question,
plus hand-written rules that a trained reflection model would have to
learn — and that will misgrade questions outside this tiny corpus.

## Run it

```bash
cd project-04-self-rag
python3 code/self_rag.py
python3 -m unittest discover -s code -v
```

The demo prints four questions with their reflection traces (partial
answer, lure refusal, paraphrase revision, no-retrieve refusal), the
four-system evaluation, and writes `outputs/metrics.json` and
`outputs/examples.json`.

## Interview questions this project prepares you for

1. What do Self-RAG's reflection tokens decide, and where can each fail?
2. How is "supported by evidence" different from "relevant evidence"?
3. When should a RAG system answer partially instead of refusing?
4. How would you measure unsupported claims in production answers?
5. What changes when reflection is learned instead of rule-based?

## Limits

- Reflection is deterministic rules, not a trained model; thresholds and
  marker words are hand-written for this corpus and will not transfer
  unchanged to a real knowledge base.
- Answers are extractive, so support checking is easier than with
  generated text, where paraphrase makes verbatim checks useless and
  entailment checking is needed.
- One revision only, with Project 2's lexicon expansion; no web search,
  no second corpus, no clarification question back to the user.
- Tiny corpus, small question sets: rates move in large steps and prove
  mechanism, not production quality.
