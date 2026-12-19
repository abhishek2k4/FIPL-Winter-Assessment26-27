"""Application-level view permissions and public-response sanitization."""
from __future__ import annotations

import re
from typing import Any

TECHNICAL_PATTERNS = [
    re.compile(r"\bHF-[A-Z0-9.-]+\b", re.I),
    re.compile(r"\b[A-Z]{2,}_[A-Z0-9_]+\b"),
    re.compile(r"\b[a-z][a-z0-9]+-(?:worker|renderer|handler|spooler|refresher)\b", re.I),
    re.compile(r"\b(?:database lock|deadlock|SQL update|database table|cache table)\b", re.I),
]


def public_text_is_safe(value: str) -> bool:
    return not any(pattern.search(value or "") for pattern in TECHNICAL_PATTERNS)


def sanitize_public(value: str, fallback: str) -> str:
    """Replace an unsafe public sentence rather than attempting partial redaction."""
    sentences = re.split(r"(?<=[.!?])\s+", value.strip())
    safe = [sentence for sentence in sentences if sentence and public_text_is_safe(sentence)]
    if not safe and value.strip():
        return fallback
    return " ".join(safe) if safe else fallback


def render_view(
    prediction: dict[str, Any],
    role: str,
    user: str | None = None,
    assigned_to: str | None = None,
) -> dict[str, Any]:
    if role not in {"client", "support", "functional", "developer"}:
        raise ValueError("Role must be client, support, functional or developer.")

    client_fields = {
        "ticket_id", "visibility", "solution",
    }
    staff_fields = client_fields | {
        "solvable_by_ai", "clarity", "classification",
        "requires_technical_team", "citations", "confidence", "telemetry",
    }
    allowed = client_fields if role == "client" else staff_fields
    result = {key: prediction[key] for key in allowed if key in prediction}

    authorized_developer = (
        role == "developer"
        and bool(user)
        and bool(assigned_to)
        and user == assigned_to
        and prediction.get("requires_technical_team") is True
    )
    if authorized_developer and prediction.get("technical_solution") is not None:
        result["technical_solution"] = prediction["technical_solution"]
        result["technical_access"] = True
    elif role == "developer":
        result["technical_access"] = False
    return result
