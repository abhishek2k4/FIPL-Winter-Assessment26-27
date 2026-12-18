"""Build a deterministic, local knowledge index from approved source data."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

MODULE_IDS = {
    "finance": "MOD-FINANCE",
    "inventory": "MOD-INVENTORY",
    "sales": "MOD-SALES",
    "procurement": "MOD-PROCUREMENT",
    "hr_payroll": "MOD-HR_PAYROLL",
}
CODE_MODULES = {
    "FIN": "finance",
    "INV": "inventory",
    "SAL": "sales",
    "SO": "sales",
    "PRC": "procurement",
    "HR": "hr_payroll",
    "ATT": "hr_payroll",
}
ERROR_CODE_RE = re.compile(r"\b([A-Z]{2,4})-[A-Z0-9]+(?:-[A-Z0-9]+)*\b", re.I)
PRIVATE_MARKER_RE = re.compile(
    r"\s*(?:Assigned developer only|Developer only)\s*:\s*", re.I
)


def module_from_codes(values: list[str] | str | None) -> str | None:
    if not values:
        return None
    if isinstance(values, str):
        values = [values]
    for value in values:
        match = ERROR_CODE_RE.search(str(value))
        if match:
            module = CODE_MODULES.get(match.group(1).upper())
            if module:
                return module
    return None


def split_private_solution(solution: str | None) -> tuple[str, str]:
    """Split a historical resolution at its explicit developer-only marker."""
    text = (solution or "").strip()
    match = PRIVATE_MARKER_RE.search(text)
    if not match:
        return re.sub(r"^\s*Public\s*:\s*", "", text, flags=re.I).strip(), ""
    public = text[: match.start()].strip()
    private = text[match.end() :].strip()
    public = re.sub(r"^\s*Public\s*:\s*", "", public, flags=re.I).strip()
    return public, private


def _module_chunks(path: Path, module: str) -> list[dict[str, Any]]:
    """Keep module notes as short paragraph/bullet-sized evidence chunks."""
    lines = path.read_text(encoding="utf-8").splitlines()
    chunks: list[dict[str, Any]] = []
    paragraph: list[str] = []

    def flush() -> None:
        value = " ".join(part.strip() for part in paragraph if part.strip()).strip()
        if value:
            chunks.append({
                "id": MODULE_IDS[module],
                "source_type": "module_note",
                "module": module,
                "text": value,
            })
        paragraph.clear()

    for line in lines:
        stripped = line.strip()
        if not stripped:
            flush()
        elif stripped.startswith(("-", "*")):
            flush()
            chunks.append({
                "id": MODULE_IDS[module],
                "source_type": "module_note",
                "module": module,
                "text": stripped.lstrip("-* ").strip(),
            })
        else:
            paragraph.append(stripped)
    flush()
    return chunks


def build_index(
    tickets_path: str | Path,
    modules_dir: str | Path,
) -> dict[str, Any]:
    """Create an index from past tickets and module notes only.

    Practice tickets are intentionally never read by this function.
    """
    tickets_path = Path(tickets_path)
    modules_dir = Path(modules_dir)
    tickets = json.loads(tickets_path.read_text(encoding="utf-8"))
    if not isinstance(tickets, list):
        raise ValueError("Past tickets file must contain a JSON list.")

    documents: list[dict[str, Any]] = []
    for ticket in tickets:
        public_text, private_text = split_private_solution(ticket.get("solution"))
        codes = list(ticket.get("error_codes") or [])
        codes.extend(match.group(0) for match in ERROR_CODE_RE.finditer(" ".join([
            str(ticket.get("subject") or ""),
            str(ticket.get("description") or ""),
            str(ticket.get("attachments_text") or ""),
        ])))
        # A reliable module prefix in an ERP error code overrides an inaccurate
        # portal selection stored on the historical ticket.
        module = module_from_codes(codes) or ticket.get("module")
        issue_parts = [
            ticket.get("subject"),
            ticket.get("description"),
            ticket.get("attachments_text"),
            ticket.get("root_cause"),
            " ".join(str(x) for x in codes),
        ]
        issue_text = " ".join(str(x) for x in issue_parts if x).strip()
        parts = [
            *issue_parts,
            ticket.get("root_cause"),
            public_text,
            " ".join(str(x) for x in ticket.get("config_keys") or []),
        ]
        documents.append({
            "id": str(ticket["ticket_id"]),
            "source_type": "ticket",
            "module": module,
            "issue_text": issue_text,
            "resolved_by_role": ticket.get("resolved_by_role"),
            "root_cause": str(ticket.get("root_cause") or ""),
            "public_text": public_text,
            "private_text": private_text,
            "resolution_steps": list(ticket.get("resolution_steps") or []),
            "error_codes": list(ticket.get("error_codes") or []),
            "text": " ".join(str(x) for x in parts if x).strip(),
        })

    note_documents: list[dict[str, Any]] = []
    for path in sorted(modules_dir.glob("*.txt")):
        module = path.stem.lower()
        if module not in MODULE_IDS:
            continue
        note_documents.extend(_module_chunks(path, module))

    # Stable ordering makes repeated indexing byte-for-byte reproducible.
    documents.extend(note_documents)
    documents.sort(key=lambda item: (item["source_type"], item["id"], item["text"]))
    return {
        "schema_version": "1.0",
        "ticket_count": len(tickets),
        "module_chunk_count": len(note_documents),
        "documents": documents,
    }


def save_index(index: dict[str, Any], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(index, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def load_index(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema_version") != "1.0" or not isinstance(data.get("documents"), list):
        raise ValueError("Unsupported or invalid knowledge index.")
    return data
