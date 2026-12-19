"""Official assessment metrics."""
from __future__ import annotations

from typing import Any


def f1_score(predicted: list[bool], gold: list[bool]) -> float:
    tp = sum(p and g for p, g in zip(predicted, gold))
    fp = sum(p and not g for p, g in zip(predicted, gold))
    fn = sum(not p and g for p, g in zip(predicted, gold))
    if tp + fp == 0 and tp + fn == 0:
        return 1.0
    if tp + fp == 0 or tp + fn == 0:
        return 0.0
    return 2 * tp / (2 * tp + fp + fn)


def calculate_metrics(
    predictions: list[dict[str, Any]],
    gold_items: list[dict[str, Any]],
    candidate_name: str = "Candidate",
) -> dict[str, Any]:
    if len(predictions) != len(gold_items):
        raise ValueError("Predictions and gold items must have the same length.")
    if not gold_items:
        raise ValueError("Cannot evaluate an empty dataset.")

    solvability = []
    clarity_pred, clarity_gold = [], []
    routing_pred, routing_gold = [], []
    citation_hits = []
    costs = []

    for prediction, item in zip(predictions, gold_items):
        gold = item["gold"]
        solvability.append(
            prediction["solvable_by_ai"]["value"] == gold["solvable_by_ai"]
        )
        clarity_pred.append(not prediction["clarity"]["is_clear"])
        clarity_gold.append(not gold["is_clear"])
        routing_pred.append(bool(prediction["requires_technical_team"]))
        routing_gold.append(bool(gold["requires_technical_team"]))
        relevant = set(gold.get("relevant_source_ids") or [])
        if relevant:
            predicted_ids = {source.get("id") for source in prediction.get("citations", [])}
            citation_hits.append(bool(relevant.intersection(predicted_ids)))
        costs.append(float(prediction["telemetry"]["cost_usd"]))

    metrics = {
        "solvability_accuracy": sum(solvability) / len(solvability),
        "clarity_f1": f1_score(clarity_pred, clarity_gold),
        "technical_routing_f1": f1_score(routing_pred, routing_gold),
        "citation_hit_rate": (
            sum(citation_hits) / len(citation_hits) if citation_hits else 0.0
        ),
        "avg_cost_usd_per_ticket": sum(costs) / len(costs),
    }
    return {
        "schema_version": "1.0",
        "candidate_name": candidate_name or "Candidate",
        "dataset": "practice_tickets.json",
        "n_tickets": len(gold_items),
        "metrics": {key: round(value, 4) for key, value in metrics.items()},
    }
