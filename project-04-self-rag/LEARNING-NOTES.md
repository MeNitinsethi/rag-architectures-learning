# Learning Notes — Project 4, Self-RAG

## The one-sentence idea

Retrieval finding *something* is not evidence the answer is right; the
system must grade its own evidence and draft, revise once, and be willing
to answer partially or refuse.

## What reflection actually decomposes into

Four separate judgements, each with its own failure mode:

1. **Retrieve?** Some questions should never reach the index. If no
   question term exists in the corpus vocabulary, retrieval can only
   return noise with citations attached.
2. **Relevant?** A chunk can score well on generic words (*training*,
   *model*, *data*) while the question's real concepts (GPU, XGBoost,
   salary) are unknown to the corpus. Unknown-concept load is the signal
   that separates a topical match from a lure.
3. **Supported?** Every draft sentence must trace to a chunk that itself
   graded relevant. A verbatim sentence cited to irrelevant evidence is
   still an unsupported claim in context.
4. **Useful / complete?** Even supported sentences may cover only part of
   the question. Exact values, guarantees, versions and dates are requests
   a teaching corpus cannot satisfy; saying so is part of the answer.

## Numbers worth remembering

- First-pass drafts: 72 of 130 sentences unsupported (0.5538). Retrieval
  noise is the default, not the exception.
- After grading + one expanded revision + dropping: 0 of 81 final
  sentences unsupported, with no loss in answered rate on the combined
  set (1.0000, matching Multi-Query).
- Reflection set: earlier systems refused only 0.5000–0.6667 of lure
  questions and answered partial questions at 0.3333–0.5000 without
  stating gaps; Self-RAG scored 1.0000 on both behaviours.
- Recall did not move (0.9821 combined, same as Multi-Query and Hybrid).
  Reflection is answer discipline, not better retrieval.

## Traps this project exposes

- **Citations are not grounding.** Naive/Hybrid answers carry citations
  on every sentence and still post unsupported rates of 0.36–0.44 grand
  total, because the cited chunks are irrelevant.
- **Refusal gates tuned for out-of-scope questions miss lures.** Topical
  words pass score/coverage gates; grading must look at what the question
  asks that the corpus does not know.
- **Coverage is not completeness.** Lay paraphrases have low literal term
  coverage even when fully answered; labelling them partial would train
  users to ignore the partial warning when it matters.
- **Dropping beats rewriting** when generation is extractive: an
  unsupported sentence removed is safer than a fluent repair invented
  without evidence.

## What a trained Self-RAG would change

Reflection tokens learned from data would replace hand-written thresholds,
marker lists and lexicon expansion; support checking would need entailment
rather than verbatim matching once answers are generated; and the loop
could retrieve mid-generation, segment by segment, instead of once per
question. The evaluation questions stay the same: recall, answered rate,
refusal, and unsupported-sentence rate, measured separately.
