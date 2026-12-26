# Learning Notes — Project 1: Naive RAG

Read these after running the demo. Each note is a thing to be able to say
out loud, in your own words, before starting Project 2.

## The one-sentence version

Naive RAG retrieves the most similar chunks for a question and answers
only from them; its quality ceiling is set by retrieval, not by the
generator.

## Concepts to own

- **Chunking:** retrieval units must be small enough to match precisely
  and large enough to keep meaning. Every chunk keeps a stable ID
  (`doc#c0`) so answers can cite it and failures can be inspected.
- **TF-IDF:** a term matters more when it appears often in one chunk
  (term frequency) but rarely across the corpus (inverse document
  frequency). "The" is everywhere and tells you nothing; "leakage" is
  rare and tells you a lot.
- **Cosine similarity:** compares vector direction, not length, so a
  long chunk does not win just by containing more words.
- **Top-k:** retrieving 3 chunks balances evidence against noise. Larger
  k raises recall but dilutes the answer and costs context.
- **Grounding:** an answer sentence without a retrieved source is a
  claim, not evidence. Citations make the claim checkable.
- **Refusal:** when the top score or query-term coverage is low, saying
  "not enough evidence" is a feature. A system that always answers will
  eventually answer confidently from the wrong passage.
- **Recall@k vs hit rate:** recall@k asks how much of the needed
  evidence was found; hit rate only asks whether at least one relevant
  chunk appeared. Hit rate alone can hide missing evidence.

## What the metrics really say

Recall@3 and hit rate are both 1.000 on 20 labelled questions, and all
3 out-of-scope questions are refused. Treat this as a pipeline proof,
not a quality claim: the corpus is 15 short documents with distinct
vocabulary, so keyword matching is playing on easy mode. The honest
next step is a harder question set — paraphrases with synonyms,
abbreviations, and questions needing two documents — measured against
this same baseline.

## Failure modes to demonstrate live

1. Ask with a synonym the corpus never uses; watch retrieval miss.
2. Ask a question needing two documents; watch the extractive answer
   cover only one side.
3. Ask something out of scope; watch the refusal gate work.
4. Lower the score threshold in code; watch weak chunks enter answers.

## Bridge to Project 2 (Multi-Query RAG)

Naive RAG bets everything on one phrasing of the question. Multi-Query
generates several rewrites, retrieves for each, and merges the evidence.
The learning question is precise: on the same corpus and questions, does
query diversity find evidence that a single phrasing misses — and what
does the extra retrieval cost in noise?
