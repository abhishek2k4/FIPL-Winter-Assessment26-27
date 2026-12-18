"""End-to-end deterministic ticket analysis pipeline."""
from __future__ import annotations

import re
import time
from typing import Any

from .decisions import classify_module, clarity_signals, is_out_of_scope, needs_developer
from .retrieval import HybridRetriever
from .privacy import sanitize_public



_NOTE_GENERIC_TERMS = {
    "the", "and", "for", "from", "with", "this", "that", "there", "their",
    "have", "has", "had", "was", "were", "are", "is", "does", "did", "not",
    "but", "you", "your", "they", "them", "then", "than", "into", "onto",
    "before", "after", "again", "only", "once", "please", "need", "show",
    "help", "support", "team", "record", "records", "data", "file", "files",
    "day", "date", "pay", "run", "order", "bill", "payment", "customer",
    "supplier", "item", "store", "bank", "page", "screen", "number", "amount",
    "report", "upload", "preview", "one", "two", "same", "right", "wrong",
    "miss", "misses", "missing", "lost", "appear", "appears", "issue", "problem",
    "old", "still",
}
_NOTE_SYNONYMS = {
    "voided": "cancelled",
    "void": "cancelled",
    "canceled": "cancelled",
    "surplus": "extra",
    "refuses": "refuse",
    "refused": "refuse",
    "refusing": "refuse",
    "blank": "empty",
    "slip": "payslip",
    "client": "customer",
    "doubled": "duplicate",
    "twice": "duplicate",
    "print": "copy",
    "printed": "copy",
}


def _key_terms(value: str) -> set[str]:
    normalized = value.lower()
    # Normalize common ERP wording variants before token overlap checks.
    normalized = re.sub(r"\buse[- ]by\b", "expiry", normalized)
    normalized = re.sub(r"\btime\s*sheet(s)?\b", "attendance", normalized)
    normalized = re.sub(r"\b(?:absent|absence)\b", "attendance", normalized)
    normalized = re.sub(r"\b(?:approved|approving|approve)\b", "approval", normalized)
    terms = set()
    for raw_word in re.findall(r"[a-z0-9]+", normalized):
        # Remove generic terms before stemming. Otherwise words such as
        # "misses" become the artificial token "misse" and falsely match
        # an unrelated module-note label.
        if raw_word in _NOTE_GENERIC_TERMS:
            continue
        word = _NOTE_SYNONYMS.get(raw_word, raw_word)
        if word in _NOTE_GENERIC_TERMS:
            continue
        if word.endswith("ies") and len(word) > 4:
            word = word[:-3] + "y"
        elif word.endswith("s") and len(word) > 4 and not word.endswith("ss"):
            word = word[:-1]
        if len(word) > 2 and word not in _NOTE_GENERIC_TERMS:
            terms.add(word)
    return terms


def _note_matches_issue(note: dict[str, Any], ticket_text: str) -> bool:
    """Match distinctive note labels, including a few unambiguous ERP concepts."""
    value = str(note.get("text") or "")
    if ":" not in value:
        return False
    label = value.split(":", 1)[0]

    # "Past/beyond the use-by day" and "past its use-by date" describe the
    # same inventory-control issue; the phrase itself is sufficiently specific.
    expiry_note = bool(re.search(r"\b(?:use[- ]by|expiry|expired)\b", label, re.I))
    expiry_ticket = bool(re.search(r"\b(?:use[- ]by|expiry|expired)\b", ticket_text, re.I))
    if expiry_note and expiry_ticket:
        return True

    overlap = _key_terms(label).intersection(_key_terms(ticket_text))
    return len(overlap) >= 2


def _issue_alignment(ticket_text: str, document: dict[str, Any]) -> int:
    """Count distinctive terms shared with the original historical issue, not its fix."""
    source_text = str(document.get("issue_text") or "").strip()
    if not source_text:
        source_text = " ".join(
            str(document.get(key) or "")
            for key in ("subject", "description", "attachments_text")
        ).strip()
    if not source_text:
        source_text = str(document.get("text") or "")
    return len(_key_terms(ticket_text).intersection(_key_terms(source_text)))


def _source_conflicts_with_ticket(ticket_text: str, document: dict[str, Any]) -> bool:
    """Reject a historical draft-based fix when the ticket explicitly rules out a draft."""
    says_no_draft = bool(re.search(
        r"\b(?:no|not|without|never|isn't|is not|doesn't have|do not have)\s+"
        r"(?:any\s+)?(?:old\s+)?draft\b",
        ticket_text,
        re.I,
    ))
    if not says_no_draft:
        return False
    source_text = " ".join([
        str(document.get("issue_text") or ""),
        str(document.get("root_cause") or ""),
        str(document.get("public_text") or ""),
        str(document.get("private_text") or ""),
        " ".join(str(step) for step in document.get("resolution_steps") or []),
        str(document.get("text") or ""),
    ])
    return bool(re.search(r"\bdraft\b", source_text, re.I))


def _select_evidence(
    ticket_text: str,
    module: str,
    retrieval: dict[str, list[dict[str, Any]]],
    is_clear: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tickets = []
    returning_surplus = bool(re.search(
        r"\b(?:return|send back|sent away|refus\w*|do not accept|won't accept)\b"
        r".{0,55}\b(?:extra|surplus|goods|quantity|units?)\b|"
        r"\bno change to (?:the )?(?:agreed )?order\b",
        ticket_text, re.I,
    ))
    for item in retrieval.get("tickets", []):
        document = item["document"]
        score = float(item.get("score", 0.0))
        exact_code = bool(item.get("exact_code_match"))
        query_part = str(item.get("matched_query") or ticket_text)

        # A strong score cannot make a ticket from another known module applicable.
        # Exact error-code matches are the only cross-module override.
        source_module = document.get("module")
        if source_module and source_module != module and not exact_code:
            continue

        alignment = _issue_alignment(query_part, document)
        semantic_score = float(item.get("semantic_score", 0.0))
        minimum_alignment = 3 if not source_module else 2
        semantic_threshold = 0.82 if not source_module else 0.76
        lexical_support = (
            alignment >= minimum_alignment
            and score >= (0.70 if is_clear else 0.60)
        )
        semantic_support = (
            source_module == module
            and semantic_score >= semantic_threshold
            and score >= 0.52
        )
        if not exact_code and not lexical_support and not semantic_support:
            continue
        if _source_conflicts_with_ticket(ticket_text, document):
            continue

        if returning_surplus:
            source_text = " ".join([
                str(document.get("text") or ""),
                str(document.get("public_text") or ""),
            ])
            supports_return = bool(re.search(
                r"\b(return|send back|sent away|refus\w*|record only the accepted)\b",
                source_text, re.I,
            ))
            if not supports_return:
                continue
        # The evidence has already passed one of the explicit support gates above.
        # Do not apply the lexical score threshold again to semantic-only matches.
        tickets.append(item)

    notes = []
    for item in retrieval.get("notes", []):
        document = item["document"]
        score = float(item.get("score", 0.0))
        query_part = str(item.get("matched_query") or ticket_text)
        if document.get("module") != module:
            continue
        if ":" not in str(document.get("text") or ""):
            continue
        semantic_score = float(item.get("semantic_score", 0.0))
        lexical_support = _note_matches_issue(document, query_part)
        semantic_support = semantic_score >= 0.75 and score >= 0.60
        if not lexical_support and not semantic_support:
            continue
        if score >= (0.60 if is_clear else 0.50):
            notes.append(item)

    tickets.sort(key=lambda item: (item["score"], item.get("exact_code_match", False)), reverse=True)
    notes.sort(key=lambda item: item["score"], reverse=True)

    # Keep the strongest source for each independently searched clause. This prevents
    # a single broad query from concatenating several merely similar historical fixes.
    def one_per_clause(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        selected: dict[str, dict[str, Any]] = {}
        for item in items:
            clause = str(item.get("matched_query") or "__whole_ticket__")
            selected.setdefault(clause, item)
        return list(selected.values())[:3]

    return one_per_clause(tickets), one_per_clause(notes)


def _note_action(note: dict[str, Any]) -> str:
    value = str(note.get("text") or "")
    return value.split(":", 1)[1].strip() if ":" in value else ""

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
        self.retriever.warmup()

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

        # Similarity can justify technical escalation, but it cannot prove that
        # a historical private patch applies to a different incident/version.
        # Reuse developer-only repair instructions only for an exact error-code match.
        if developer_source and not developer_source.get("exact_code_match"):
            developer_source = None

        ticket_evidence, note_evidence = _select_evidence(
            ticket_text, module, retrieval, is_clear
        )

        citations = []
        for item in ticket_evidence:
            document = item["document"]
            citations.append({
                "source_type": "ticket",
                "id": document["id"],
                "relevance": round(float(item["score"]), 4),
                "quote": None,
            })
        for item in note_evidence:
            document = item["document"]
            citations.append({
                "source_type": "module_note",
                "id": document["id"],
                "relevance": round(float(item["score"]), 4),
                "quote": None,
            })

        similar_ids = [item["document"]["id"] for item in ticket_evidence]

        if not in_scope:
            # Do not attach unrelated ERP retrieval results to out-of-scope requests.
            citations = []
            similar_ids = []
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
            elif not ticket_evidence and not note_evidence:
                summary = "The ticket describes an ERP support issue, but the available knowledge base does not contain a verified fix."
                steps = ["Ask the relevant functional team to investigate and confirm the correct next step; do not change records based on an unverified guess."]
            else:
                summary_parts = []
                step_parts = []
                for item in ticket_evidence:
                    document = item["document"]
                    if document.get("resolved_by_role") == "developer":
                        # A developer incident may contain an inferred root cause in its
                        # public_text. Keep the client handoff neutral; never reuse it.
                        continue
                    public = str(document.get("public_text") or "").strip()
                    if public:
                        summary_parts.append(public)
                    step_parts.extend(_safe_steps(
                        document.get("resolution_steps") or [],
                        "Ask the relevant functional team to verify the public guidance before applying it.",
                    ))
                note_steps = [_note_action(item["document"]) for item in note_evidence]
                note_steps = [value for value in note_steps if value]
                summary_parts.extend(note_steps)
                if requires_developer:
                    summary = "This issue has been referred to the technical team."
                    if summary_parts:
                        summary += " " + " ".join(summary_parts)
                    steps = [
                        "The technical team will investigate. Do not repeat transactions or make system-level changes until the review is complete."
                    ]
                    steps.extend(note_steps)
                else:
                    summary = " ".join(summary_parts) or (
                        "A related knowledge-base note was found; ask the functional team to verify it against the current record."
                    )
                    steps = step_parts + note_steps
                    if not steps:
                        steps = ["Ask the relevant functional team to verify the evidence against the current record before applying a change."]

                # Preserve order while removing duplicate and empty steps.
                deduplicated = []
                seen = set()
                for step in steps:
                    cleaned = str(step).strip()
                    key = cleaned.casefold()
                    if cleaned and key not in seen:
                        seen.add(key)
                        deduplicated.append(sanitize_public(
                            cleaned,
                            "Ask the functional team to verify this step before proceeding.",
                        ))
                steps = deduplicated[:6]
                summary = sanitize_public(
                    summary,
                    "This issue has been referred to the technical team for investigation."
                    if requires_developer else
                    "A similar issue was found; ask the functional team to verify the correct action.",
                )

            if not is_clear:
                reason = "The ticket appears to be a standard ERP issue, but essential diagnostic information is missing."
            elif not ticket_evidence and not note_evidence:
                reason = "The issue is in scope, but no sufficiently relevant documented source was found."
            else:
                reason = "Relevant historical or module-note evidence supports the proposed guidance."

            solution = {
                "summary": summary,
                "steps": steps,
                "audience": "client" if requires_developer else "functional",
            }

        max_score = max(
            [item["score"] for item in ticket_evidence + note_evidence],
            default=0.0,
        )
        confidence = 0.2 if not in_scope else min(
            0.95,
            0.35 + 0.45 * max_score + (0.1 if developer_source and developer_source.get("exact_code_match") else 0.0)
            - (0.15 if not is_clear else 0.0),
        )
        if in_scope and not ticket_evidence and not note_evidence:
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
                "model": getattr(self.retriever, "model_name", "custom-retriever"),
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
