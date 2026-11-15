"""Accuracy and error diagnostics for intent evaluation."""

import sys
from time import perf_counter

from langchain_core.messages import AIMessage, HumanMessage

from backend.intent_router import EXAMPLES, INTENTS, classify_intent


def validate_intent_cases(cases, examples):
    if {row["strategy"] for row in examples} != set(INTENTS):
        raise ValueError("The example bank must cover all routes")
    example_queries = {row["query"].strip() for row in examples}
    ids = set()
    for row in cases:
        query = row["query"].strip()
        if (row["id"] in ids or not query or query in example_queries
                or row["expected_route"] not in INTENTS
                or any(turn["role"] not in ("human", "ai") or not turn["text"].strip()
                       for turn in row["history"])):
            raise ValueError(f"Invalid or overlapping intent case: {row['id']}")
        ids.add(row["id"])
    if {row["expected_route"] for row in cases} != set(INTENTS):
        raise ValueError("The intent test set must cover all routes")


def route_summary(rows):
    matrix = {label: dict.fromkeys((*INTENTS, "ERROR"), 0) for label in INTENTS}
    for row in rows:
        predicted = row.get("strategy")
        matrix[row["expected_route"]][predicted if predicted in INTENTS else "ERROR"] += 1
    by_route = {
        label: {"n": sum(counts.values()), "correct": counts[label]}
        for label, counts in matrix.items()
    }
    correct = sum(counts["correct"] for counts in by_route.values())
    return {
        "intent_accuracy": correct / len(rows) if rows else None,
        "intent_correct": correct,
        "intent_n": len(rows),
        "confusion_matrix": matrix,
        "by_expected_route": by_route,
    }


def evaluate_intents(cases, model, latency):
    rows = []
    for case in cases:
        messages = [
            (HumanMessage if turn["role"] == "human" else AIMessage)(content=turn["text"])
            for turn in case["history"]
        ] + [HumanMessage(content=case["query"])]
        row = {**case, "strategy": None, "intent_correct": False}
        start = perf_counter()
        try:
            route, trace = classify_intent(model, messages)
            row.update(strategy=route.strategy, routing=trace,
                       intent_correct=route.strategy == case["expected_route"])
        except Exception as exc:
            row["error"] = type(exc).__name__
            if (status := getattr(exc, "status_code", None)) is not None:
                row["error_status"] = status
        row["latency_ms"] = (perf_counter() - start) * 1000
        rows.append(row)
        if len(rows) % 12 == 0 or len(rows) == len(cases):
            print(f"intent: {len(rows)}/{len(cases)}", file=sys.stderr, flush=True)
    return {
        "summary": {**route_summary(rows), "latency_ms": latency(rows),
                    "execution_errors": sum("error" in row for row in rows)},
        "cases": rows,
    }
