"""Agentic RAG teaching version, Python standard library only.

Idea: earlier projects each apply one fixed retrieval strategy to every
question. An agentic system instead plans per question:

    question -> planner decomposes into sub-goals
             -> router chooses a tool per sub-goal
             -> executor runs tools under a step budget
             -> each observation is graded; weak evidence triggers re-planning
             -> visited-chunk memory prevents loops
             -> extractive cited synthesis, partial answer, or refusal

Tools are the earlier projects themselves, reused unchanged: Naive
search (Project 1), Multi-Query expansion (Project 2), Hybrid BM25+TF-IDF
(Project 3), Corrective fallback corpus (Project 5), Graph local/global
search (Project 6), plus two small original tools: a safe calculator for
arithmetic sub-goals and a structured entity lookup over the graph.

Honest scope: real agentic RAG usually uses an LLM planner that writes
plans, picks tools and judges observations in natural language. This
project has no LLM, no paid APIs and no API keys. The planner, router
and observation grader are documented deterministic rules, so every
decision is inspectable in the agent trace. That is a simulation of the
agentic loop, not an LLM agent, and the README says so plainly.

The primary corpus, fallback corpus and earlier evaluation sets are
imported unchanged from Projects 1-6 so the comparison stays honest.
The agent may spend several tool calls and return up to six evidence
chunks; that extra cost is measured (average steps, tool calls and
evidence size) rather than hidden.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import operator
import re
import sys
from collections import Counter
from pathlib import Path


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_ROOT = Path(__file__).resolve().parents[2]
naive = _load_module(
    "naive_rag_p1", _ROOT / "project-01-naive-rag" / "code" / "naive_rag.py"
)
multi = _load_module(
    "multi_query_rag_p2",
    _ROOT / "project-02-multi-query-rag" / "code" / "multi_query_rag.py",
)
hybrid = _load_module(
    "hybrid_search_rag_p3",
    _ROOT / "project-03-hybrid-search-rag" / "code" / "hybrid_search_rag.py",
)
selfrag = _load_module(
    "self_rag_p4", _ROOT / "project-04-self-rag" / "code" / "self_rag.py"
)
corrective = _load_module(
    "corrective_rag_p5",
    _ROOT / "project-05-corrective-rag" / "code" / "corrective_rag.py",
)
graphrag = _load_module(
    "graph_rag_p6", _ROOT / "project-06-graphrag" / "code" / "graph_rag.py"
)

CORPUS = naive.CORPUS
REFUSAL = naive.REFUSAL
tokenize = naive.tokenize
split_sentences = naive.split_sentences
NaiveRAG = naive.NaiveRAG
MultiQueryRAG = multi.MultiQueryRAG
HybridSearchRAG = hybrid.HybridSearchRAG
SelfRAG = selfrag.SelfRAG
CorrectiveRAG = corrective.CorrectiveRAG
GraphRAG = graphrag.GraphRAG
HARDER_QUESTIONS = multi.HARDER_QUESTIONS
EXACT_TERM_QUESTIONS = hybrid.EXACT_TERM_QUESTIONS
REFLECTION_QUESTIONS = selfrag.REFLECTION_QUESTIONS
FALLBACK_QUESTIONS = corrective.FALLBACK_QUESTIONS
RELATIONSHIP_QUESTIONS = graphrag.RELATIONSHIP_QUESTIONS
PARTIAL_NOTE = selfrag.PARTIAL_NOTE
UNSUPPORTED_MARKERS = corrective.UNSUPPORTED_MARKERS
CONCEPT_LEXICON = multi.CONCEPT_LEXICON
expand_queries = multi.expand_queries
extract_entities = graphrag.extract_entities
ENTITY_LEXICON = graphrag.ENTITY_LEXICON
GLOBAL_CUES = graphrag.GLOBAL_CUES

# ---------------------------------------------------------------------------
# Planner rules (documented, deterministic)
# ---------------------------------------------------------------------------
# Strong topic phrases whose answers live in Project 5's fallback corpus.
# Single generic fallback words (called, stop, exact, database) are
# deliberately not cues: they appear in primary-corpus questions too.
FALLBACK_TOPIC_CUES = (
    "gradient boosting", "xgboost", "random forest", "support vector",
    "svm", "k-means", "k means", "pca", "principal component",
    "backpropagation", "self-attention", "transformer", "hnsw",
    "vector database", "lora", "fine-tuning", "fine tuning",
)
CALC_CUES = (
    "compute", "calculate", "calculation", "percentage", "percent",
    "ratio", "difference between", "how many more",
)
LOOKUP_CUES = (
    "which documents mention", "which documents cover",
    "list the documents", "which topics mention", "documents mention",
    "where is", "which document",
)
CONNECT_CUES = (
    "connect", "relate", "related", "relationship", "trade off",
    "trade-off", "affect", "together", "versus", "differ",
)
EXACT_CODE = re.compile(r"\b(?:L1|L2|PR AUC|ROC AUC|AUC|HNSW|PCA|SVM)\b")
ACRONYM = re.compile(r"\b[A-Z]{2,}\b")
NUMBER = re.compile(r"\d+(?:\.\d+)?")

# Re-planning chains: when an observation is weak, try the next tool that
# fixes a different failure mode. A tool is never repeated for the same
# sub-goal, and re-planning stops when a tool adds no new evidence.
REPLAN_CHAINS: dict[str, list[str]] = {
    "naive_search": ["multi_query_search", "hybrid_search",
                     "corrective_fallback"],
    "multi_query_search": ["hybrid_search", "corrective_fallback"],
    "hybrid_search": ["multi_query_search", "corrective_fallback"],
    "graph_global": ["multi_query_search", "corrective_fallback"],
    "graph_local": ["multi_query_search", "corrective_fallback"],
    "corrective_fallback": ["hybrid_search"],
    "calculator": [],
    "structured_lookup": [],
}
TOOL_DESCRIPTIONS = {
    "naive_search": "Project 1 TF-IDF search over the primary corpus",
    "multi_query_search": "Project 2 concept expansion + RRF fusion",
    "hybrid_search": "Project 3 BM25 + TF-IDF RRF fusion",
    "graph_local": "Project 6 entity neighbourhood traversal",
    "graph_global": "Project 6 community summaries + neighbourhood",
    "corrective_fallback": "Project 5 local fallback corpus search",
    "calculator": "safe arithmetic evaluation (original tool)",
    "structured_lookup": "graph entity -> documents lookup (original tool)",
}
MAX_EVIDENCE_CHUNKS = 6
DEFAULT_STEP_BUDGET = 6

# Documented multi-step / tool-choice set, added in Project 7. In-scope
# questions need more than one tool or more than one sub-goal: compound
# primary+fallback questions, paraphrase+exact mixes, relationship+
# fallback mixes, calculation plus explanation, and a structured lookup.
# Relevant documents span both corpora where the question does. All seven
# systems are measured on this set; earlier systems each have only one
# strategy, which is exactly the comparison. Calculation questions carry
# the expected numeric result so tool use can be scored, not assumed.
AGENTIC_QUESTIONS: list[dict[str, object]] = [
    {"question": "How do L1 and L2 regularisation differ, and how does "
                 "gradient boosting build trees to fix errors?",
     "relevant": ["regularisation", "fallback-gradient-boosting"]},
    {"question": "The model is too flexible and keeps memorising training "
                 "examples; also, what does the margin mean in a support "
                 "vector machine?",
     "relevant": ["overfitting", "bias-variance", "fallback-svm"]},
    {"question": "How do precision, recall and calibration connect, and "
                 "how does LoRA fine-tuning work?",
     "relevant": ["precision-recall", "calibration", "fallback-lora"]},
    {"question": "PR AUC confusion matrix rare positive class: what should "
                 "I inspect, and can I trust the probability when the model "
                 "says eighty percent?",
     "relevant": ["class-imbalance", "calibration"]},
    {"question": "A model flags 80 cases and 60 are truly positive. "
                 "Compute precision as a percentage, and explain why "
                 "precision and recall trade off at a threshold.",
     "relevant": ["precision-recall"], "expected_calculation": 75.0},
    {"question": "There are 100 truly positive cases and the model finds "
                 "70 of them. Calculate recall as a percentage, and say why "
                 "accuracy can mislead with class imbalance.",
     "relevant": ["precision-recall", "class-imbalance"],
     "expected_calculation": 70.0},
    {"question": "Which documents mention calibration, and what does "
                 "calibration mean?",
     "relevant": ["calibration", "roc-auc"]},
    {"question": "How do chunking, embeddings and citations connect, and "
                 "how does HNSW search a vector database quickly?",
     "relevant": ["chunking", "embeddings", "rag-basics",
                  "fallback-vector-databases"]},
    {"question": "Why does feature scaling matter for distance models, and "
                 "how should model drift be monitored after deployment?",
     "relevant": ["feature-scaling", "model-drift"]},
    {"question": "How does backpropagation use the chain rule, and what "
                 "exact learning rate should I use for XGBoost?",
     "relevant": ["fallback-backpropagation", "fallback-gradient-boosting"]},
    {"question": "What is the capital of France?", "relevant": []},
    {"question": "What salary should an ML engineer in Riyadh expect?",
     "relevant": []},
]


# ---------------------------------------------------------------------------
# Planner: decomposition and tool routing
# ---------------------------------------------------------------------------
def _content_terms(text: str) -> set[str]:
    return set(tokenize(text))


def decompose(question: str) -> list[str]:
    """Split a compound question into sub-goal clauses.

    Splits on sentence boundaries, semicolons and ", and " when both
    sides carry real content. Short follow-up clauses with no entity,
    cue or content of their own ("What is that called?", "Why?") are
    merged back into the previous clause, and a leading numeric context
    sentence ("A model flags 80 cases...") is attached to the clause
    that uses it. This is the deterministic stand-in for an LLM planner
    writing sub-goals.
    """
    raw_parts: list[str] = []
    for sentence in re.split(r"(?<=[?.])\s+", question.strip()):
        for part in re.split(r";\s*(?:also,?\s*)?|,\s+and\s+|\s+and\s+also\s+",
                             sentence):
            part = part.strip(" ,")
            if part:
                raw_parts.append(part)

    clauses: list[str] = []
    pending_context = ""
    for part in raw_parts:
        terms = _content_terms(part)
        has_signal = bool(
            extract_entities(part)
            or any(cue in part.lower() for cue in FALLBACK_TOPIC_CUES)
            or any(cue in part.lower() for cue in CALC_CUES + LOOKUP_CUES)
            or len(terms) >= 5
        )
        is_context = bool(NUMBER.search(part)) and not any(
            cue in part.lower()
            for cue in CALC_CUES + ("explain", "why", "how", "what",
                                    "which", "say", "list")
        )
        if is_context and not clauses:
            pending_context = part
            continue
        previous = clauses[-1].lower() if clauses else ""
        keep_short = bool(
            any(cue in previous for cue in LOOKUP_CUES + CALC_CUES)
            and extract_entities(part)
        )
        if clauses and (not has_signal or (len(terms) <= 3 and not keep_short
                and not any(cue in part.lower()
                            for cue in FALLBACK_TOPIC_CUES + CALC_CUES))):
            clauses[-1] = clauses[-1].rstrip("?.") + ". " + part
            continue
        if pending_context:
            part = pending_context.rstrip(".") + ". " + part
            pending_context = ""
        clauses.append(part)
    if pending_context:
        clauses.append(pending_context)
    return clauses or [question]


def classify_subgoal(text: str) -> dict[str, object]:
    """Route one sub-goal to a tool with a documented reason."""
    lowered = text.lower()
    entities = extract_entities(text)
    numbers = NUMBER.findall(text)
    if numbers and any(cue in lowered for cue in CALC_CUES):
        return {"type": "calculation", "tool": "calculator",
                "entities": entities,
                "reason": "numbers plus a calculation cue"}
    if any(cue in lowered for cue in LOOKUP_CUES) and entities:
        return {"type": "lookup", "tool": "structured_lookup",
                "entities": entities,
                "reason": "asks which documents mention an entity"}
    if any(cue in lowered for cue in GLOBAL_CUES):
        return {"type": "relationship", "tool": "graph_global",
                "entities": entities,
                "reason": "global/connection cue in the wording"}
    if any(cue in lowered for cue in FALLBACK_TOPIC_CUES):
        return {"type": "fallback_topic", "tool": "corrective_fallback",
                "entities": entities,
                "reason": "topic phrase lives in the fallback corpus"}
    if (EXACT_CODE.search(text) or ACRONYM.search(text)) and not (
        len(entities) >= 2
        and any(cue in lowered for cue in CONNECT_CUES)
    ):
        return {"type": "exact_term", "tool": "hybrid_search",
                "entities": entities,
                "reason": "exact code/acronym wording suits BM25+TF-IDF"}
    if len(entities) >= 3:
        return {"type": "relationship", "tool": "graph_global",
                "entities": entities,
                "reason": "at least three matched entities"}
    if len(entities) == 2 and any(cue in lowered for cue in CONNECT_CUES):
        return {"type": "relationship", "tool": "graph_local",
                "entities": entities,
                "reason": "two entities with a connection cue"}
    if any(phrase in lowered for phrase in CONCEPT_LEXICON):
        return {"type": "paraphrase", "tool": "multi_query_search",
                "entities": entities,
                "reason": "lay paraphrase phrase needs concept expansion"}
    return {"type": "direct", "tool": "naive_search", "entities": entities,
            "reason": "plain primary-corpus question"}


def plan(question: str) -> list[dict[str, object]]:
    """Full plan: sub-goals with type, first tool and routing reason."""
    subgoals = []
    for index, clause in enumerate(decompose(question)):
        routed = classify_subgoal(clause)
        subgoals.append({
            "id": f"sg{index + 1}",
            "text": clause,
            **routed,
        })
    return subgoals


# ---------------------------------------------------------------------------
# Calculator tool: safe arithmetic, no eval of arbitrary code
# ---------------------------------------------------------------------------
_SAFE_OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub,
    ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.USub: operator.neg,
}


def safe_calculate(expression: str) -> float:
    """Evaluate a numeric arithmetic expression via the AST.

    Only numbers and + - * / (and unary minus) are allowed; names, calls
    and attributes raise ValueError. This is the calculator tool's guard
    against executing planner- or user-supplied code.
    """
    tree = ast.parse(expression, mode="eval")

    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPERATORS:
            return _SAFE_OPERATORS[type(node.op)](
                evaluate(node.left), evaluate(node.right)
            )
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPERATORS:
            return _SAFE_OPERATORS[type(node.op)](evaluate(node.operand))
        raise ValueError(f"disallowed expression element: {ast.dump(node)}")

    return evaluate(tree)


def calculation_for(text: str) -> dict[str, object] | None:
    """Build a calculation from a sub-goal's numbers, or None.

    Documented templates: precision-style (flagged cases, truly positive
    among them), recall-style (truly positive cases, found among them),
    and a generic part/whole percentage. The expression is built by the
    planner from numbers in the question, then run through the safe
    calculator; inputs come from the user, so no citation applies.
    """
    numbers = [float(n) for n in NUMBER.findall(text)]
    lowered = text.lower()
    if len(numbers) < 2:
        return None
    first, second = numbers[0], numbers[1]
    if "precision" in lowered and "flag" in lowered:
        expression, label = f"{second} / {first} * 100", "precision"
    elif "recall" in lowered and ("find" in lowered or "found" in lowered):
        expression, label = f"{second} / {first} * 100", "recall"
    elif "percent" in lowered:
        whole, part = max(first, second), min(first, second)
        expression, label = f"{part} / {whole} * 100", "percentage"
    elif "difference" in lowered:
        expression, label = f"{first} - {second}", "difference"
    elif "ratio" in lowered:
        expression, label = f"{first} / {second}", "ratio"
    else:
        return None
    value = safe_calculate(expression)
    unit = "%" if label in ("precision", "recall", "percentage") else ""
    return {
        "label": label,
        "expression": expression,
        "value": round(value, 4),
        "unit": unit,
        "sentence": f"Calculation: {label} = {expression} = "
                    f"{value:g}{unit}.",
    }


# ---------------------------------------------------------------------------
# Agent: executor loop with budget, grading, re-planning, memory
# ---------------------------------------------------------------------------
class AgenticRAG:
    """Rule-based planner + tool executor over Projects 1-6."""

    def __init__(self, corpus=None, step_budget: int = DEFAULT_STEP_BUDGET):
        self.naive = NaiveRAG(corpus=corpus)
        self.multi = MultiQueryRAG(corpus=corpus)
        self.hybrid = HybridSearchRAG(corpus=corpus)
        self.corrective = CorrectiveRAG(corpus=corpus)
        self.graph = GraphRAG(corpus=corpus)
        self.grader = self.corrective
        self.step_budget = step_budget

    # -- tools --------------------------------------------------------------
    def _tool_naive_search(self, query: str, top_k: int):
        return self.naive.index.search(query, top_k=top_k), [query], {}

    def _tool_multi_query_search(self, query: str, top_k: int):
        variants, retrieved = self.multi.retrieve(query, top_k=top_k)
        return retrieved, variants, {}

    def _tool_hybrid_search(self, query: str, top_k: int):
        ranking = self.hybrid.retrieve(query, top_k=top_k)
        return ranking["fused"], [query], {}

    def _tool_corrective_fallback(self, query: str, top_k: int):
        variants, graded = self.corrective.fallback_retrieve(query, top_k)
        return graded, variants, {}

    def _tool_graph(self, query: str, top_k: int, route: str):
        graph = self.graph
        matched = extract_entities(query)
        hops = 2 if route == "global" else 1
        neighbours, traversed = graph._neighbours(matched, hops=hops)
        ranked_communities = graph._rank_communities(query, matched)
        if route == "global":
            used = ranked_communities[:3]
        else:
            used_ids = {graph.entity_community[e] for e in matched}
            used = [s for s in ranked_communities
                    if int(s["community_id"]) in used_ids][:3]
        community_ids = {int(s["community_id"]) for s in used}
        retrieved = graph._rank_chunks(
            query, matched, neighbours, community_ids, top_k=top_k
        )
        expansion = " ".join(
            [query] + matched
            + [alias for e in matched for alias in ENTITY_LEXICON[e]]
            + sorted(neighbours)
        )
        return retrieved, [query, expansion], {
            "route": route,
            "matched_entities": matched,
            "neighbour_entities": sorted(neighbours),
            "traversed_edges": traversed,
            "communities_used": [
                {"community_id": s["community_id"], "label": s["label"],
                 "top_entities": s["top_entities"]}
                for s in used
            ],
        }

    def _tool_structured_lookup(self, query: str, top_k: int):
        matched = extract_entities(query)
        retrieved, seen = [], set()
        lookup: dict[str, object] = {}
        for entity in matched:
            chunk_ids = sorted(self.graph.entity_chunks.get(entity, set()))
            lookup[entity] = {
                "doc_ids": sorted(self.graph.entity_docs.get(entity, set())),
                "chunk_ids": chunk_ids,
                "community_id": self.graph.entity_community.get(entity),
            }
            for chunk_id in chunk_ids:
                if chunk_id in seen:
                    continue
                seen.add(chunk_id)
                chunk = self.graph.chunk_by_id[chunk_id]
                retrieved.append({
                    "chunk_id": chunk.chunk_id, "doc_id": chunk.doc_id,
                    "title": chunk.title, "text": chunk.text,
                    "score": 0.3,
                })
        expansion = " ".join(
            [query] + matched
            + [alias for e in matched for alias in ENTITY_LEXICON[e]]
        )
        return retrieved[:max(top_k, 3)], [query, expansion], {
            "lookup": lookup, "matched_entities": matched,
        }

    def _run_tool(self, tool: str, query: str, top_k: int):
        if tool == "naive_search":
            return self._tool_naive_search(query, top_k)
        if tool == "multi_query_search":
            return self._tool_multi_query_search(query, top_k)
        if tool == "hybrid_search":
            return self._tool_hybrid_search(query, top_k)
        if tool == "corrective_fallback":
            return self._tool_corrective_fallback(query, top_k)
        if tool == "graph_global":
            return self._tool_graph(query, top_k, "global")
        if tool == "graph_local":
            return self._tool_graph(query, top_k, "local")
        if tool == "structured_lookup":
            return self._tool_structured_lookup(query, top_k)
        raise ValueError(f"unknown tool: {tool}")

    # -- observation grading --------------------------------------------------
    def _grade_observation(self, subgoal: dict[str, object],
                           retrieved: list[dict[str, object]],
                           variants: list[str]) -> list[dict[str, object]]:
        grading_terms = set(tokenize(" ".join(variants)))
        graded = []
        for item in retrieved:
            source = ("fallback"
                      if str(item["doc_id"]).startswith("fallback-")
                      else "primary")
            graded.append(self.grader.evaluate_chunk(
                str(subgoal["text"]), item, source=source,
                grading_terms=grading_terms,
            ))
        return graded

    @staticmethod
    def _observation_strong(subgoal: dict[str, object],
                            graded: list[dict[str, object]]) -> bool:
        """Satisfied = usable evidence, not just any retrieval.

        A sub-goal is satisfied when at least one chunk grades Correct or
        Ambiguous with at least two overlapping terms. Relationship
        sub-goals additionally need usable evidence from two documents,
        because one document cannot answer a connection question.
        """
        usable = [g for g in graded
                  if g["verdict"] != "Incorrect"
                  and len(g["overlap_terms"]) >= 2]  # type: ignore[arg-type]
        if not usable:
            return False
        if subgoal["type"] == "relationship":
            return len({str(g["doc_id"]) for g in usable}) >= 2
        return True

    # -- main loop --------------------------------------------------------------
    def answer(self, question: str, top_k: int = 3) -> dict[str, object]:
        subgoals = plan(question)
        trace_steps: list[dict[str, object]] = []
        visited_chunks: set[str] = set()
        evidence: dict[str, dict[str, object]] = {}
        subgoal_evidence: dict[str, list[dict[str, object]]] = {
            str(sg["id"]): [] for sg in subgoals
        }
        subgoal_sentences: dict[str, list[tuple[str, str | None]]] = {
            str(sg["id"]): [] for sg in subgoals
        }
        satisfied: dict[str, bool] = {}
        query_variants: list[str] = []
        tool_calls = 0
        budget_exhausted = False
        loop_prevented = False
        replans = 0

        for subgoal in subgoals:
            sg_id = str(subgoal["id"])
            text = str(subgoal["text"])
            first_tool = str(subgoal["tool"])

            if first_tool == "calculator":
                if tool_calls >= self.step_budget:
                    budget_exhausted = True
                    satisfied[sg_id] = False
                    continue
                tool_calls += 1
                calculation = calculation_for(text)
                if calculation:
                    subgoal_sentences[sg_id].append(
                        (str(calculation["sentence"]), None)
                    )
                    satisfied[sg_id] = True
                    decision = "subgoal_satisfied"
                else:
                    satisfied[sg_id] = False
                    decision = "calculation_not_possible"
                trace_steps.append({
                    "step": len(trace_steps) + 1,
                    "subgoal_id": sg_id, "subgoal": text,
                    "tool": "calculator", "query": text,
                    "observation": {"calculation": calculation},
                    "decision": decision,
                })
                continue

            tools_to_try = [first_tool] + [
                t for t in REPLAN_CHAINS[first_tool] if t != first_tool
            ]
            tried: set[str] = set()
            sg_satisfied = False
            for attempt, tool in enumerate(tools_to_try):
                if tool in tried:  # memory: never repeat a tool per sub-goal
                    loop_prevented = True
                    continue
                if tool_calls >= self.step_budget:
                    budget_exhausted = True
                    break
                tried.add(tool)
                tool_calls += 1
                if attempt > 0:
                    replans += 1
                retrieved, variants, extra = self._run_tool(tool, text, top_k)
                for variant in variants:
                    if variant not in query_variants:
                        query_variants.append(variant)
                graded = self._grade_observation(subgoal, retrieved, variants)
                new_chunks = [str(g["chunk_id"]) for g in graded
                              if str(g["chunk_id"]) not in visited_chunks]
                seen_chunks = [str(g["chunk_id"]) for g in graded
                               if str(g["chunk_id"]) in visited_chunks]
                for item in graded:
                    chunk_id = str(item["chunk_id"])
                    visited_chunks.add(chunk_id)
                    previous = evidence.get(chunk_id)
                    if previous is None or corrective.VERDICT_ORDER[
                        str(item["verdict"])
                    ] > corrective.VERDICT_ORDER[str(previous["verdict"])]:
                        evidence[chunk_id] = item
                    if item not in subgoal_evidence[sg_id]:
                        subgoal_evidence[sg_id].append(item)
                strong = self._observation_strong(subgoal, graded)
                if tool == "structured_lookup":
                    strong = bool(extra.get("matched_entities")) and strong
                    lookup = extra.get("lookup", {})
                    for entity, info in lookup.items():  # type: ignore[union-attr]
                        docs = info["doc_ids"]  # type: ignore[index]
                        chunks = info["chunk_ids"]  # type: ignore[index]
                        if docs and chunks:
                            subgoal_sentences[sg_id].append((
                                f"Documents mentioning {entity}: "
                                f"{', '.join(docs)}.",
                                str(chunks[0]),
                            ))
                if strong:
                    sg_satisfied = True
                    decision = "subgoal_satisfied"
                elif attempt == len(tools_to_try) - 1:
                    decision = "no_more_tools"
                elif not new_chunks:
                    # Evidence is not changing; another tool would loop
                    # over the same chunks. Stop re-planning this sub-goal.
                    loop_prevented = True
                    decision = "stop_no_new_evidence"
                else:
                    decision = "replan_weak_evidence"
                trace_steps.append({
                    "step": len(trace_steps) + 1,
                    "subgoal_id": sg_id, "subgoal": text,
                    "tool": tool, "query": text,
                    "query_variants": variants,
                    "observation": {
                        "retrieved": [
                            {"chunk_id": g["chunk_id"],
                             "doc_id": g["doc_id"],
                             "verdict": g["verdict"],
                             "confidence": g["confidence"],
                             "overlap_terms": g["overlap_terms"]}
                            for g in graded
                        ],
                        "new_chunks": new_chunks,
                        "seen_chunks": seen_chunks,
                        "strong": strong,
                        **extra,
                    },
                    "decision": decision,
                })
                if strong or decision in ("stop_no_new_evidence",
                                          "no_more_tools"):
                    break
            satisfied[sg_id] = sg_satisfied

        # -- synthesis: extractive sentences per sub-goal -------------------
        chosen: list[tuple[str, str | None]] = []
        seen_sentences: set[str] = set()
        for subgoal in subgoals:
            sg_id = str(subgoal["id"])
            for sentence, citation in subgoal_sentences[sg_id]:
                if sentence not in seen_sentences:
                    chosen.append((sentence, citation))
                    seen_sentences.add(sentence)
            cap = 3 if subgoal["type"] == "relationship" else 2
            focus_terms = set(tokenize(str(subgoal["text"])))
            for variant in expand_queries(str(subgoal["text"])):
                focus_terms.update(tokenize(variant))
            for entity in subgoal["entities"]:  # type: ignore[union-attr]
                focus_terms.update(tokenize(str(entity)))
                for alias in ENTITY_LEXICON[str(entity)]:
                    focus_terms.update(tokenize(alias))
            candidates: list[tuple[int, int, int, str, str]] = []
            for rank, item in enumerate(subgoal_evidence[sg_id]):
                if item["verdict"] == "Incorrect":
                    continue
                for order, sentence in enumerate(
                    split_sentences(str(item["text"]))
                ):
                    overlap = len(focus_terms & set(tokenize(sentence)))
                    if overlap >= 2 or (
                        overlap >= 1 and item["verdict"] == "Correct"
                    ):
                        candidates.append((
                            -overlap,
                            -corrective.VERDICT_ORDER[str(item["verdict"])],
                            rank * 10 + order,
                            sentence, str(item["chunk_id"]),
                        ))
            candidates.sort()
            if any(sentence in seen_sentences
                   for _n, _v, _o, sentence, _c in candidates):
                satisfied[sg_id] = True
            picked, picked_docs = 0, set()
            # Document diversity first, then fill remaining slots.
            for pass_number in (1, 2):
                for _neg, _verdict, _order, sentence, chunk_id in candidates:
                    if picked >= cap or len(chosen) >= 6:
                        break
                    doc_id = chunk_id.split("#")[0]
                    if sentence in seen_sentences:
                        continue
                    if pass_number == 1 and doc_id in picked_docs:
                        continue
                    chosen.append((sentence, chunk_id))
                    seen_sentences.add(sentence)
                    picked_docs.add(doc_id)
                    picked += 1
            if picked:
                satisfied[sg_id] = True

        ranked_evidence = sorted(
            evidence.values(),
            key=lambda g: (
                -corrective.VERDICT_ORDER[str(g["verdict"])],
                -float(g["confidence"]), str(g["chunk_id"]),
            ),
        )[:MAX_EVIDENCE_CHUNKS]
        retrieved_final = [
            {k: v for k, v in item.items()
             if k not in ("verdict", "confidence", "evaluator_score",
                          "overlap_terms", "unknown_terms", "source")}
            for item in ranked_evidence
        ]
        stop_reason = (
            "budget_exhausted" if budget_exhausted
            else "all_subgoals_satisfied" if all(satisfied.values())
            else "tools_exhausted"
        )
        trace: dict[str, object] = {
            "planner": "deterministic rule-based planner simulation; "
                       "not an LLM agent",
            "plan": subgoals,
            "steps": trace_steps,
            "step_budget": self.step_budget,
            "tool_calls": tool_calls,
            "replans": replans,
            "visited_chunks": sorted(visited_chunks),
            "budget_exhausted": budget_exhausted,
            "loop_prevented": loop_prevented,
            "subgoal_satisfied": satisfied,
            "stop_reason": stop_reason,
        }
        base = {
            "question": question,
            "retrieved": retrieved_final,
            "query_variants": query_variants or [question],
            "agent_trace": trace,
            "plan": subgoals,
            "steps_used": len(trace_steps),
            "tool_calls": tool_calls,
            "replans": replans,
            "budget_exhausted": budget_exhausted,
            "loop_prevented": loop_prevented,
            "tools_used": [str(s["tool"]) for s in trace_steps],
        }
        if not chosen:
            trace["synthesis"] = {"decision": "[Refuse]",
                                  "reason": "no sub-goal produced usable "
                                            "evidence within budget"}
            return {**base, "answer": REFUSAL, "refused": True,
                    "citations": [], "partial": False}

        answer_text = " ".join(
            f"{sentence} [{citation}]" if citation else sentence
            for sentence, citation in chosen
        )
        terms = set(tokenize(question))
        evidence_terms: set[str] = set()
        for sentence, _citation in chosen:
            evidence_terms.update(tokenize(sentence))
        uncovered_markers = (terms & UNSUPPORTED_MARKERS) - evidence_terms
        partial = bool(uncovered_markers) or not all(satisfied.values())
        if partial:
            answer_text += " " + PARTIAL_NOTE
        trace["synthesis"] = {
            "decision": "[PartialAnswer]" if partial else "[Answer]",
            "sentences_used": len(chosen),
            "subgoal_satisfied": satisfied,
        }
        return {
            **base,
            "answer": answer_text,
            "refused": False,
            "citations": sorted({c for _s, c in chosen if c}),
            "partial": partial,
        }


# ---------------------------------------------------------------------------
# Evaluation: all seven systems, same sets, cost reported
# ---------------------------------------------------------------------------
def _score_system(answer_fn, questions, grader: CorrectiveRAG, top_k: int = 3):
    """Same scoring shape as Projects 5-6, plus agent cost metrics.

    Recall is over the returned evidence list, as in Projects 5-6: the
    agent may return up to six chunks after several tool calls, so
    average evidence size, steps and tool calls are reported alongside
    to keep the cost visible. Multi-step success means answered,
    recall >= 0.75, and either citations covering at least two relevant
    documents or, for calculation questions, the expected numeric result
    present in the answer. Unsupported sentences use Project 5's
    deterministic evaluator for every system.
    """
    in_scope = [q for q in questions if q["relevant"]]
    out_scope = [q for q in questions if not q["relevant"]]
    recalls, hits, answered, rows = [], [], 0, []
    unsupported_total = sentence_total = 0
    successes = 0
    steps_total = tool_calls_total = evidence_total = 0
    budget_hits = loop_hits = cost_rows = 0
    tool_distribution: Counter[str] = Counter()
    for item in questions:
        question = str(item["question"])
        relevant = set(item["relevant"])  # type: ignore[arg-type]
        result = answer_fn(question, top_k=top_k)
        retrieved_docs = {str(h["doc_id"]) for h in result["retrieved"]}
        variants = list(result.get("query_variants", []))  # type: ignore[arg-type]
        for step in result.get("reflection_trace", []):  # type: ignore[union-attr]
            if isinstance(step, dict) and step.get("step") == "revise_retrieve_expanded":
                variants = list(step.get("query_variants", []))
        grading_terms = set(tokenize(" ".join(variants))) if variants else None
        unsupported, sentences = corrective.unsupported_sentence_rate(
            grader, question, str(result["answer"]), bool(result["refused"]),
            retrieved=result["retrieved"],  # type: ignore[arg-type]
            grading_terms=grading_terms,
        )
        unsupported_total += unsupported
        sentence_total += sentences
        cited_docs = {
            cid.split("#")[0] for cid in result.get("citations", [])  # type: ignore[union-attr]
        }
        if "tool_calls" in result:
            cost_rows += 1
            steps_total += int(result["steps_used"])
            tool_calls_total += int(result["tool_calls"])
            budget_hits += 1 if result["budget_exhausted"] else 0
            loop_hits += 1 if result["loop_prevented"] else 0
            tool_distribution.update(result["tools_used"])  # type: ignore[arg-type]
        evidence_total += len(result["retrieved"])
        expected_calculation = item.get("expected_calculation")
        calculation_correct = bool(
            expected_calculation is not None
            and f"{float(expected_calculation):g}" in str(result["answer"])
        )
        row = {
            "question": question,
            "relevant_docs": sorted(relevant),
            "retrieved_docs": sorted(retrieved_docs),
            "cited_docs": sorted(cited_docs),
            "refused": result["refused"],
            "partial": bool(result.get("partial", False)),
            "unsupported_sentences": unsupported,
            "answer_sentences": sentences,
            "evidence_chunks": len(result["retrieved"]),
            "steps_used": result.get("steps_used"),
            "tool_calls": result.get("tool_calls"),
            "tools_used": result.get("tools_used"),
            "budget_exhausted": result.get("budget_exhausted"),
            "loop_prevented": result.get("loop_prevented"),
            "calculation_correct": (
                calculation_correct if expected_calculation is not None
                else None
            ),
        }
        if relevant:
            recall = len(relevant & retrieved_docs) / len(relevant)
            hit = 1.0 if relevant & retrieved_docs else 0.0
            recalls.append(recall)
            hits.append(hit)
            answered += 0 if result["refused"] else 1
            if expected_calculation is not None:
                success = bool(
                    not result["refused"] and recall >= 0.75
                    and calculation_correct
                )
            else:
                success = bool(
                    not result["refused"] and recall >= 0.75
                    and len(relevant & cited_docs) >= min(2, len(relevant))
                )
            successes += 1 if success else 0
            row[f"recall_at_{top_k}"] = round(recall, 4)
            row["hit"] = bool(hit)
            row["multi_step_success"] = success
        rows.append(row)
    correct_refusals = sum(
        1 for item, row in zip(questions, rows)
        if not item["relevant"] and row["refused"]
    )
    return {
        f"recall_at_{top_k}": round(sum(recalls) / len(recalls), 4) if recalls else None,
        "hit_rate": round(sum(hits) / len(hits), 4) if hits else None,
        "in_scope_answered_rate": round(answered / len(in_scope), 4) if in_scope else None,
        "out_of_scope_refusal_rate": (
            round(correct_refusals / len(out_scope), 4) if out_scope else None
        ),
        "unsupported_sentence_rate": (
            round(unsupported_total / sentence_total, 4) if sentence_total else 0.0
        ),
        "unsupported_sentences": unsupported_total,
        "answer_sentences": sentence_total,
        "multi_step_success_rate": (
            round(successes / len(in_scope), 4) if in_scope else None
        ),
        "relationship_success_rate": (
            round(successes / len(in_scope), 4) if in_scope else None
        ),
        "avg_evidence_chunks": round(evidence_total / len(questions), 4),
        "avg_steps": round(steps_total / cost_rows, 4) if cost_rows else None,
        "avg_tool_calls": (
            round(tool_calls_total / cost_rows, 4) if cost_rows else None
        ),
        "budget_exhaustion_rate": (
            round(budget_hits / cost_rows, 4) if cost_rows else None
        ),
        "loop_prevented_rate": (
            round(loop_hits / cost_rows, 4) if cost_rows else None
        ),
        "tool_distribution": dict(sorted(tool_distribution.items())),
        "rows": rows,
    }


def evaluate(top_k: int = 3) -> dict[str, object]:
    grader = CorrectiveRAG()
    agent = AgenticRAG()
    systems = {
        "naive": NaiveRAG().answer,
        "multi_query": MultiQueryRAG().answer,
        "hybrid": HybridSearchRAG().answer,
        "self_rag": SelfRAG().answer,
        "corrective": grader.answer,
        "graphrag": GraphRAG().answer,
        "agentic": agent.answer,
    }
    sets = {
        "combined_set": HARDER_QUESTIONS + EXACT_TERM_QUESTIONS,
        "reflection_set": REFLECTION_QUESTIONS,
        "fallback_set": FALLBACK_QUESTIONS,
        "relationship_set": RELATIONSHIP_QUESTIONS,
        "agentic_set": AGENTIC_QUESTIONS,
        "grand_total_set": (
            HARDER_QUESTIONS + EXACT_TERM_QUESTIONS + REFLECTION_QUESTIONS
            + FALLBACK_QUESTIONS + RELATIONSHIP_QUESTIONS + AGENTIC_QUESTIONS
        ),
    }
    result: dict[str, object] = {
        "corpus_documents": len(CORPUS),
        "chunks": len(agent.naive.chunks),
        "fallback_corpus_documents": len(corrective.FALLBACK_CORPUS),
        "top_k": top_k,
        "agent": {
            "type": "deterministic rule-based planner simulation; "
                    "not an LLM agent; zero paid APIs or keys",
            "tools": TOOL_DESCRIPTIONS,
            "step_budget": agent.step_budget,
            "max_evidence_chunks": MAX_EVIDENCE_CHUNKS,
            "replan_chains": REPLAN_CHAINS,
            "recall_note": "recall_at_3 is over the returned evidence "
                           "list (agent up to six chunks after several "
                           "tool calls); average evidence size, steps "
                           "and tool calls are reported with it",
            "multi_step_success_definition": "answered, recall >= 0.75, "
                                             "and citations covering at "
                                             "least two relevant documents "
                                             "(one for single-document "
                                             "questions), or the "
                                             "expected calculation result "
                                             "for calculation questions",
            "unsupported_note": "unsupported-sentence rate uses Project "
                                "5's deterministic evaluator for every "
                                "system; calculator sentences are "
                                "uncited because inputs come from the "
                                "question",
        },
        "question_sets": {
            name: {
                "in_scope_questions": sum(1 for q in qs if q["relevant"]),
                "out_of_scope_questions": sum(1 for q in qs if not q["relevant"]),
            }
            for name, qs in sets.items()
        },
    }
    for set_name, questions in sets.items():
        result[set_name] = {
            name: _score_system(fn, questions, grader, top_k)
            for name, fn in systems.items()
        }
    return result


def main() -> None:
    system = AgenticRAG()
    metrics = evaluate(top_k=3)
    examples = [
        system.answer(
            "How do L1 and L2 regularisation differ, and how does gradient "
            "boosting build trees to fix errors?"
        ),
        system.answer(
            "A model flags 80 cases and 60 are truly positive. Compute "
            "precision as a percentage, and explain why precision and "
            "recall trade off at a threshold."
        ),
        system.answer(
            "Which documents mention calibration, and what does "
            "calibration mean?"
        ),
        system.answer("What is the capital of France?"),
    ]
    outputs = Path(__file__).resolve().parent.parent / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)
    (outputs / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    (outputs / "examples.json").write_text(
        json.dumps(examples, indent=2) + "\n", encoding="utf-8"
    )

    print("Agentic RAG demo (rule-based planner simulation, no API keys)")
    print(f"Tools: {', '.join(TOOL_DESCRIPTIONS)}")
    print(f"Step budget: {system.step_budget} tool calls per question")
    for example in examples:
        trace = example["agent_trace"]  # type: ignore[assignment]
        print(f"\nQ: {example['question']}")
        print("  plan:")
        for subgoal in trace["plan"]:
            print(f"    {subgoal['id']} [{subgoal['type']}] -> "
                  f"{subgoal['tool']} ({subgoal['reason']}): "
                  f"{subgoal['text']}")
        for step in trace["steps"]:
            observation = step["observation"]
            verdicts = [
                f"{o['chunk_id']}:{o['verdict']}"
                for o in observation.get("retrieved", [])
            ]
            print(f"  step {step['step']}: {step['tool']} -> "
                  f"{verdicts or observation.get('calculation')} "
                  f"[{step['decision']}]")
        print(f"  stop: {trace['stop_reason']} | tool calls "
              f"{trace['tool_calls']} | replans {trace['replans']} | "
              f"visited {len(trace['visited_chunks'])} chunks")
        print(f"A: {example['answer']}")
        print(f"Refused: {example['refused']} | partial: "
              f"{example['partial']} | citations: {example['citations']}")
    print("\nEvaluation (same corpora, documented sets, top-k=3 per tool)")
    for set_name in ("combined_set", "reflection_set", "fallback_set",
                     "relationship_set", "agentic_set", "grand_total_set"):
        print(f"[{set_name}]")
        for name in ("naive", "multi_query", "hybrid", "self_rag",
                     "corrective", "graphrag", "agentic"):
            s = metrics[set_name][name]  # type: ignore[index]
            cost = (
                f", avg steps {s['avg_steps']}, avg tool calls "
                f"{s['avg_tool_calls']}, budget-exhausted "
                f"{s['budget_exhaustion_rate']}, loop-prevented "
                f"{s['loop_prevented_rate']}"
                if s["avg_tool_calls"] is not None else ""
            )
            print(
                f"- {name}: recall@3 {s['recall_at_3']}, hit "
                f"{s['hit_rate']}, answered {s['in_scope_answered_rate']}, "
                f"refusal {s['out_of_scope_refusal_rate']}, unsupported "
                f"{s['unsupported_sentence_rate']}, multi-step-success "
                f"{s['multi_step_success_rate']}, avg evidence "
                f"{s['avg_evidence_chunks']}{cost}"
            )
    print(f"\nWrote {outputs / 'metrics.json'}")
    print(f"Wrote {outputs / 'examples.json'}")


if __name__ == "__main__":
    main()
