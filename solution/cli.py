"""Command-line interface required by the FIPL assessment."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from .knowledge_base import build_index, load_index, save_index
from .metrics import calculate_metrics
from .pipeline import TicketAssistant, fallback_prediction
from .privacy import render_view

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TICKETS = ROOT / "data" / "tickets" / "past_tickets.json"
DEFAULT_MODULES = ROOT / "data" / "modules"
DEFAULT_INDEX = ROOT / "index" / "knowledge_base.json"


def _load_assistant(index_path: Path) -> TicketAssistant:
    if not index_path.exists():
        index = build_index(DEFAULT_TICKETS, DEFAULT_MODULES)
        save_index(index, index_path)
    else:
        index = load_index(index_path)
    return TicketAssistant(index)


def _ticket_id(value: Any, line_number: int) -> str:
    if isinstance(value, dict) and isinstance(value.get("ticket_id"), str):
        return value["ticket_id"]
    return f"INVALID-LINE-{line_number:05d}"


def command_index(args: argparse.Namespace) -> int:
    index = build_index(args.tickets, args.modules)
    save_index(index, args.output)
    print(
        f"Indexed {index['ticket_count']} past tickets and "
        f"{index['module_chunk_count']} module-note chunks into {args.output}"
    )
    return 0


def command_predict(args: argparse.Namespace) -> int:
    assistant = _load_assistant(Path(args.index))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with Path(args.input).open("r", encoding="utf-8-sig") as source, output.open(
        "w", encoding="utf-8"
    ) as target:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                ticket = json.loads(line)
                prediction = assistant.predict(ticket)
            except Exception as error:
                try:
                    partial = json.loads(line)
                except Exception:
                    partial = None
                prediction = fallback_prediction(
                    _ticket_id(partial, line_number),
                    f"Ticket processing failed; manual review required ({type(error).__name__}).",
                )
            target.write(json.dumps(prediction, ensure_ascii=False) + "\n")
            written += 1
    print(f"Wrote {written} predictions to {output}")
    return 0


def command_evaluate(args: argparse.Namespace) -> int:
    gold_items = json.loads(Path(args.gold).read_text(encoding="utf-8-sig"))
    if not isinstance(gold_items, list):
        raise ValueError("Gold evaluation file must contain a JSON list.")
    assistant = _load_assistant(Path(args.index))
    predictions = []
    for position, item in enumerate(gold_items, start=1):
        try:
            predictions.append(assistant.predict(item["input"]))
        except Exception as error:
            predictions.append(fallback_prediction(
                _ticket_id(item.get("input"), position),
                f"Evaluation fallback ({type(error).__name__}).",
            ))
    metrics = calculate_metrics(
        predictions, gold_items, os.getenv("CANDIDATE_NAME", "Candidate")
    )
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


def command_view(args: argparse.Namespace) -> int:
    prediction = None
    with Path(args.predictions).open("r", encoding="utf-8-sig") as source:
        for line in source:
            if not line.strip():
                continue
            candidate = json.loads(line)
            if candidate.get("ticket_id") == args.ticket_id:
                prediction = candidate
                break
    if prediction is None:
        raise SystemExit(f"Ticket {args.ticket_id} was not found.")
    view = render_view(prediction, args.role, args.user, args.assigned_to)
    print(json.dumps(view, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m solution")
    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser("index", help="Build the local knowledge index.")
    index_parser.add_argument("--tickets", default=str(DEFAULT_TICKETS))
    index_parser.add_argument("--modules", default=str(DEFAULT_MODULES))
    index_parser.add_argument("--output", default=str(DEFAULT_INDEX))
    index_parser.set_defaults(func=command_index)

    predict_parser = subparsers.add_parser("predict", help="Predict tickets from JSONL.")
    predict_parser.add_argument("--input", required=True)
    predict_parser.add_argument("--output", required=True)
    predict_parser.add_argument("--index", default=str(DEFAULT_INDEX))
    predict_parser.set_defaults(func=command_predict)

    evaluate_parser = subparsers.add_parser("evaluate", help="Calculate official metrics.")
    evaluate_parser.add_argument("--gold", required=True)
    evaluate_parser.add_argument("--out", required=True)
    evaluate_parser.add_argument("--index", default=str(DEFAULT_INDEX))
    evaluate_parser.set_defaults(func=command_evaluate)

    view_parser = subparsers.add_parser("view", help="Render a role-specific ticket view.")
    view_parser.add_argument("--predictions", required=True)
    view_parser.add_argument("--ticket-id", required=True)
    view_parser.add_argument("--role", required=True,
                             choices=["client", "support", "functional", "developer"])
    view_parser.add_argument("--user")
    view_parser.add_argument("--assigned-to")
    view_parser.set_defaults(func=command_view)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        exit_code = args.func(args)
    except Exception as error:
        print(f"ERROR: {type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(1)
    raise SystemExit(exit_code)
