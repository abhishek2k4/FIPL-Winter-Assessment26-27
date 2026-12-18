"""End-to-end deterministic ticket analysis pipeline."""
from __future__ import annotations

import re
import time
from typing import Any

from .decisions import classify_module, clarity_signals, is_out_of_scope, needs_developer
from .retrieval import HybridRetriever
from .privacy import sanitize_public


def _safe_steps(values: list[str], fallback: str) -> list[str]:
    safe = []
    for value in values:
        text = str(value).strip()
        if text and not re.search(
            r"\b(HF-[A-Z0-9.-]+|[A-Z]{2,}_[A-Z0-9_]+|"
            r"[a-z][a-z0-9]+-(?:worker|renderer|handler|spooler|refresher))\b",
            text, re.I,
        ):
            safe.append(text)
    return safe or [fallback]


def _technical_solution(source: dict[str, Any] | None) -> dict[str, Any]:
    if not source:
        return {
            "root_cause_hypothesis": "The available evidence indicates that technical investigation is required; the root cause is not yet established.",
            "fix_steps": ["Review application logs and reproduce the issue in a controlled environment."],
            "affected_components": [],
        }
    document = source["document"]
    private_text = str(document.get("private_text") or "").strip()
    fix_steps = [private_text] if private_text else [
        "Inspect the relevant application logs and reproduce the issue before proposing a code or database change."
    ]
    return {
        "root_cause_hypothesis": document.get("root_cause") or
            "A similar historical incident required developer intervention; confirm the current root cause before changing the system.",
        "fix_steps": fix_steps,
        "affected_components": [],
    }


class TicketAssistant:
    def __init__(self, index: dict[str, Any]) -> None:
        self.index = index
        self.retriever = HybridRetriever(index["documents"])

    def predict(self, ticket: dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        required = ("ticket_id", "created_at", "client_id", "subject", "description")
        if not isinstance(ticket, dict) or any(key not in ticket for key in required):
            raise ValueError("Ticket is missing one or more required input fields.")
        if not isinstance(ticket["ticket_id"], str):
            raise ValueError("ticket_id must be a string.")
        if not isinstance(ticket["subject"], str) or not isinstance(ticket["description"], str):
            raise ValueError("subject and description must be strings.")

        ticket_text = " ".join([
            ticket.get("subject", ""),
            ticket.get("description", ""),
            ticket.get("attachments_text") or "",
        ]).strip()
        retrieval = self.retriever.search(ticket_text)
        in_scope = not is_out_of_scope(ticket_text)
        is_clear, missing = clarity_signals(ticket_text)
        module = classify_module(ticket_text, ticket.get("module"), retrieval)
        requires_developer, developer_source = needs_developer(ticket_text, retrieval)

        citations = []
        for item in retrieval["tickets"][:3] + retrieval["notes"][:3]:
            document = item["document"]
            citations.append({
                "source_type": document["source_type"],
                "id": document["id"],
                "relevance": round(float(item["score"]), 4),
                "quote": None,
            })
        similar_ids = [
            item["document"]["id"]
            for item in retrieval["tickets"]
            if item["score"] >= 0.18
        ][:5]

        top_source = None
        candidates = retrieval["tickets"] + retrieval["notes"]
        if candidates:
            top_source = max(candidates, key=lambda item: item["score"])
            if top_source["score"] < 0.18:
                top_source = None

        if not in_scope:
            visibility = "manual"
            solution = None
            technical = None
            requires_developer = False
            reason = "This request is outside standard ERP support and needs manual handling."
        else:
            visibility = "technical_restricted" if requires_developer else "direct"
            technical = _technical_solution(developer_source) if requires_developer else None
            if not is_clear:
                request = "Please provide " + " and ".join(missing) + "."
                summary = "More information is needed before a reliable fix can be recommended."
                steps = [request]
            elif top_source is None:
                summary = "The ticket describes an ERP support issue, but the available knowledge base does not contain a verified fix."
                steps = ["Ask the relevant functional team to investigate and confirm the correct next step; do not change records based on an unverified guess."]
            else:
                document = top_source["document"]
                public = str(document.get("public_text") or "").strip()
                summary = public or "A similar issue was found in the knowledge base; review the cited source before applying a change."
                if requires_developer:
                    summary = "This issue has been referred to the technical team. " + summary
                summary = sanitize_public(
                    summary,
                    "This issue has been referred to the technical team for investigation."
                    if requires_developer else
                    "A similar issue was found; ask the functional team to verify the correct action.",
                )
                if requires_developer:
                    steps = ["The technical team will investigate. Do not repeat transactions or make system-level changes until the review is complete."]
                elif document.get("resolved_by_role") == "developer":
                    # Historical developer tickets can contain private instructions in
                    # resolution_steps even when the public summary is safe. Never expose them.
                    steps = ["Ask the functional team to review the public guidance and route technical symptoms to a developer."]
                else:
                    steps = _safe_steps(
                        document.get("resolution_steps") or [],
                        "Ask the relevant functional team to verify the steps against the current record before applying them.",
                    )
                    steps = [sanitize_public(step, "Ask the functional team to verify this step before proceeding.") for step in steps]
            if not is_clear:
                reason = "The ticket appears to be a standard ERP issue, but essential diagnostic information is missing."
            elif top_source is None:
                reason = "The issue is in scope, but no sufficiently relevant documented source was found."
            else:
                reason = "A related historical ticket or module note provides evidence for this classification."

            solution = {
                "summary": summary,
                "steps": steps,
                "audience": "client" if requires_developer else "functional",
            }

        max_score = max(
            [item["score"] for item in retrieval["tickets"] + retrieval["notes"]],
            default=0.0,
        )
        confidence = 0.2 if not in_scope else min(
            0.95,
            0.35 + 0.45 * max_score + (0.1 if developer_source and developer_source.get("exact_code_match") else 0.0)
            - (0.15 if not is_clear else 0.0),
        )
        if in_scope and top_source is None:
            confidence = min(confidence, 0.4)
        latency_ms = (time.perf_counter() - started) * 1000

        return {
            "ticket_id": ticket["ticket_id"],
            "solvable_by_ai": {
                "value": in_scope,
                "confidence": round(0.8 if in_scope else 0.95, 4),
                "reason": reason[:400],
            },
            "clarity": {
                "is_clear": is_clear,
                "missing_information": missing,
                "suggested_rewrite": None if is_clear else
                    "Please describe the exact symptom, the record affected, what you expected, what happened, and include the requested information.",
            },
            "classification": {"module": module},
            "requires_technical_team": bool(requires_developer),
            "visibility": visibility,
            "solution": solution,
            "technical_solution": technical,
            "citations": citations,
            "similar_ticket_ids": similar_ids,
            "confidence": round(max(0.0, min(1.0, confidence)), 4),
            "telemetry": {
                "latency_ms": round(latency_ms, 3),
                "input_tokens": 0,
                "output_tokens": 0,
                "cost_usd": 0.0,
                "model": "deterministic-bm25-chartrigram",
            },
        }


def fallback_prediction(ticket_id: str, reason: str = "Processing failed.") -> dict[str, Any]:
    """Schema-shaped manual fallback; callers must preserve one output per input line."""
    return {
        "ticket_id": ticket_id,
        "solvable_by_ai": {
            "value": False,
            "confidence": 0.0,
            "reason": reason[:400],
        },
        "clarity": {
            "is_clear": False,
            "missing_information": ["a valid ticket record for manual review"],
            "suggested_rewrite": "Please resubmit the ticket with its required fields.",
        },
        "classification": {"module": "other"},
        "requires_technical_team": False,
        "visibility": "manual",
        "solution": None,
        "technical_solution": None,
        "citations": [],
        "similar_ticket_ids": [],
        "confidence": 0.0,
        "telemetry": {
            "latency_ms": 0.0,
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_usd": 0.0,
            "model": "deterministic-fallback",
        },
    }
