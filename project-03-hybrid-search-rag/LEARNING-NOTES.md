# Learning Notes — Project 3, Hybrid Search RAG

Read these after running the demo. Each note is something you should be
able to explain without looking at the code.

## 1. BM25 in one breath

For each query term, BM25 adds `idf(term) × saturated term frequency`,
where saturation means the second occurrence of a term in a chunk adds
less than the first, and the tenth adds almost nothing. Chunk length is
normalised against the average chunk length, so a long chunk is not
rewarded just for containing more words. `k1` (1.5 here) controls how
fast saturation kicks in; `b` (0.75) controls how strongly length is
penalised. TF-IDF cosine instead normalises every chunk to unit length,
which can let a short chunk with one mention outrank a longer chunk
that discusses the term properly.

## 2. Ranks fuse, scores do not

BM25 scores are unbounded (14.312 in the demo); TF-IDF cosines live in
0–1 (0.4449 for the same chunk). Averaging raw scores would let BM25
drown TF-IDF. Reciprocal Rank Fusion only uses positions:
`weight / (60 + rank)` per list. A chunk both retrievers like beats a
chunk only one retriever loves. Project 2 used the same trick across
query variants; here it is used across retrievers. Learn the pattern
once, recognise it everywhere.

## 3. The disagreement example is the whole lesson

On the rare-disease question, TF-IDF ranked `class-imbalance` 4th —
outside the top-3 the answer can use — while BM25 ranked it 3rd.
Fusion kept it. Hybrid search earns its keep exactly there: not when
retrievers agree (the L1 example), but when one covers the other's
blind spot. If your two retrievers always agree, the second one is
cost without benefit.

## 4. Recall improved, answered rate did not — different failures

Hybrid recall@3 rose to Multi-Query's level, but the answered rate
stayed at Naive's 0.8125 on paraphrase questions. Those refusals are
vocabulary gaps: the user's words do not exist in the corpus, so no
lexical retriever, however good, finds confident evidence. Query
expansion (Project 2) attacks that failure; hybrid ranking does not.
Naming which failure you have is worth more than adding components.

## 5. A saturated test set is information, not embarrassment

Every system scored 1.0000 on the exact-term set, because TF-IDF is
already lexical. Reporting that plainly — instead of quietly dropping
the set — is what makes the recall gain on the harder set believable.
In an interview, "our exact-term set saturated, so it could not
separate the systems" is a stronger answer than a cherry-picked win.

## 6. What "hybrid" usually means in production

Here both retrievers are lexical (BM25 + TF-IDF) because the series is
standard-library-only. Production hybrid search normally pairs BM25
with dense embedding retrieval, where the disagreement is semantic vs
exact. The fusion, deduplication, evidence gate and evaluation design
in this project transfer unchanged; only one retriever would be swapped.

## Before Project 4 (Self-RAG)

Be able to answer: if retrieval returns weak evidence, how would the
system know — and what could it do before answering? Project 4 adds
self-critique of retrieval and answer quality on top of this stack.
