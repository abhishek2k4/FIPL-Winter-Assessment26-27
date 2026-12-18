"""Deterministic decision signals used by the first working baseline."""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

from .knowledge_base import CODE_MODULES, ERROR_CODE_RE

OUT_OF_SCOPE_PATTERNS = [
    r"\b(training|workshop|course|staff training|coaching session|on[- ]site coaching|instructor)\b",
    r"\b(new feature|add (?:a )?feature|build (?:us )?a new|feature request)\b",
    r"\b(add|create|introduce|build)\b.{0,45}\b(birthday offers?|coupons?|new report|new feature|functionality)\b",
    r"\b(?:build|create|develop|design|add|introduce|want|need|request|estimate|quote)\b"
    r".{0,45}\b(?:a\s+)?(?:new|custom)\b.{0,30}\b(?:dashboard|screen|report)\b|"
    r"\b(?:new|custom)\s+(?:[a-z]+\s+){0,3}(?:dashboard|screen|report)\b"
    r".{0,35}\b(?:build|create|develop|request|estimate|quote|want|need)\b",
    r"\b(?:physical|hardware|handheld|barcode)\b.{0,55}\b(?:device|scanner|terminal)\b"
    r".{0,90}\b(?:repair|replace|inspection|inspect|swollen|damaged|powers off)\b|"
    r"\b(?:scanner|terminal|device)\b.{0,65}\b(?:swollen battery|battery defect|repair or replace)\b",
    r"\b(?:new|first)\b.{0,40}\b(?:integration|connection|connector)\b|"
    r"\b(?:integration|connection|connector)\b.{0,55}\b(?:not configured before|has not been configured|does not exist|doesn't exist)\b",
    r"\b(software licence|software license|licence renewal|license renewal|subscription pricing|pricing quote)\b",
    r"\b(hardware repair|damaged printer|replace (?:the )?printer|laptop repair|desktop repair)\b",
]
CLARITY_PATTERNS = [
    (r"\b(no sample|no example|without (?:a )?sample|don't have an example|do not have an example)\b",
     "a sample file, screenshot or rejected record"),
    (r"\b(don't have|do not have|no idea|not sure which|don't know which|do not know which)\b",
     "the missing identifier, file or relevant selection"),
    (r"\b(no error message|without (?:an )?error|can't share (?:the )?file)\b",
     "the exact error message or a safe example"),
    (r"\b(no .*status|don't have .*status|do not have .*status|statuses here)\b",
     "the relevant approval and processing statuses"),
    (r"\b(still deciding|not decided yet|yet to decide)\b",
     "the requested scope and required details"),
]
MODULE_TERMS = {
    "finance": {
        "bank", "payment", "cashbook", "cash", "statement", "petty", "voucher",
        "bill", "invoice", "expense", "reconciliation", "balance",
    },
    "inventory": {
        "stock", "inventory", "serial", "shelf", "count", "warehouse", "expiry",
        "expired", "batch", "valuation", "crate", "item", "store",
    },
    "sales": {
        "order", "customer", "quote", "delivery", "discount", "sales", "selling",
        "packing", "price", "einv", "invoice",
    },
    "procurement": {
        "supplier", "purchase", "procurement", "buyer", "goods", "receipt",
        "purchaseorder", "surplus", "pack", "vendor",
    },
    "hr_payroll": {
        "employee", "payroll", "payslip", "salary", "leave", "attendance",
        "pay", "clock", "hr", "wage", "staff",
    },
}


def is_out_of_scope(text: str) -> bool:
    return any(re.search(pattern, text, re.I) for pattern in OUT_OF_SCOPE_PATTERNS)


def clarity_signals(text: str) -> tuple[bool, list[str]]:
    missing: list[str] = []
    for pattern, label in CLARITY_PATTERNS:
        if re.search(pattern, text, re.I) and label not in missing:
            missing.append(label)
    meaningful = [x for x in re.findall(r"[A-Za-z]{2,}", ERROR_CODE_RE.sub("", text))]
    if len(meaningful) <= 3 and not missing:
        missing.append("a description of what happened and the steps to reproduce it")
    return not missing, missing


def classify_module(
    text: str,
    portal_module: str | None,
    retrieval: dict[str, list[dict[str, Any]]],
) -> str:
    codes = ERROR_CODE_RE.findall(text)
    for prefix in codes:
        module = CODE_MODULES.get(prefix.upper())
        if module:
            return module

    lowered = text.lower()
    # Physical device repair belongs outside the ERP business modules.
    if re.search(
        r"\b(?:physical|hardware|handheld|barcode)\b.{0,55}\b(?:device|scanner|terminal)\b"
        r".{0,90}\b(?:repair|replace|inspection|inspect|swollen|damaged|powers off)\b|"
        r"\b(?:scanner|terminal|device)\b.{0,65}\b(?:swollen battery|battery defect|repair or replace)\b",
        lowered,
    ):
        return "other"

    # Strong business-process phrases disambiguate tickets with mixed module terms.
    if re.search(r"\b(workshop|training|course)\b", lowered) and portal_module not in MODULE_TERMS:
        return "other"
    if re.search(r"\b(use[- ]by|expiry|expired|past their use-by)\b", lowered):
        return "inventory"
    if re.search(
        r"\b(?:reserved|reservation)\b.{0,45}\b(?:stock|inventory|item|sku|quantity)\b|"
        r"\b(?:stock|inventory|items?)\b.{0,45}\b(?:reserved|reservation)\b|\bsku\b",
        lowered,
    ):
        return "inventory"
    if re.search(r"\b(leave|attendance|payslip|payroll|clock records|pay plan)\b", lowered):
        return "hr_payroll"
    if re.search(
        r"\b(?:supplier|vendor)\b.{0,65}\b(?:payment terms?|terms?|master|invoice|catalogue|catalog|import|part)\b|"
        r"\b(?:supplier|vendor) master\b",
        lowered,
    ):
        return "procurement"
    if re.search(r"\b(supplier file|supplier catalogue|purchase order|goods receipt|buyer|buying team|surplus goods)\b", lowered):
        return "procurement"

    words = set(re.findall(r"[a-z0-9]+", lowered))
    scores: Counter[str] = Counter()
    for module, terms in MODULE_TERMS.items():
        scores[module] += len(words.intersection(terms))

    for item in retrieval.get("tickets", []):
        module = item["document"].get("module")
        if module:
            scores[module] += 2.0 * item["score"]
    for item in retrieval.get("notes", []):
        module = item["document"].get("module")
        if module:
            scores[module] += 1.5 * item["score"]

    best_module, best_score = scores.most_common(1)[0] if scores else ("other", 0)
    if best_score > 0:
        return best_module
    if portal_module in MODULE_TERMS:
        return str(portal_module)
    return "other"


def needs_developer(
    text: str,
    retrieval: dict[str, list[dict[str, Any]]],
) -> tuple[bool, dict[str, Any] | None]:
    """Route only explicit technical symptoms or an exact developer-owned error code.

    A high retrieval score by itself is not proof that a ticket needs a developer:
    support and functional fixes can be very similar to unrelated developer cases.
    """
    developer_sources = [
        item for item in retrieval.get("tickets", [])
        if item["document"].get("resolved_by_role") == "developer"
    ]
    exact_sources = [item for item in developer_sources if item.get("exact_code_match")]
    if exact_sources:
        return True, max(exact_sources, key=lambda item: item["score"])

    technical_cues = re.search(
        r"\b(?:two|duplicate|double|twice)\b.{0,55}\b(?:orders?|drafts?|saves?|requests?|numbers?|salary|payroll|postings?|ledger entries?|attendance summaries?)\b|"
        r"\b(?:orders?|drafts?|saves?|requests?|salary|payroll|postings?|ledger entries?)\b.{0,55}\b(?:duplicate|duplicated|twice|double|doubled)\b|"
        r"\b(?:pdf|report)\b.{0,35}\b(?:empty|blank|missing|drops?|lost)\b|"
        r"\b(?:empty|blank)\b.{0,35}\b(?:pdf|report)\b|"
        r"\b(?:lines?|pages?)\b.{0,35}\b(?:missing|dropped|lost)\b|"
        r"\b(?:started|began|first appeared)\b.{0,40}\b(?:after|following)\b.{0,30}\b(?:deployment|release|update)\b|"
        r"\b(?:after|following)\b.{0,30}\b(?:deployment|release|update)\b.{0,40}\b(?:started|began|regression|behavio?r changed)\b",
        text, re.I,
    )
    if not technical_cues:
        return False, None

    strong_sources = [item for item in developer_sources if item["score"] >= 0.40]
    source = max(strong_sources, key=lambda item: item["score"]) if strong_sources else None
    return True, source
