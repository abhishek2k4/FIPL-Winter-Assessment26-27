import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from solution.decisions import classify_module, is_out_of_scope, needs_developer
from solution.knowledge_base import module_from_codes, split_private_solution
from solution.retrieval import HybridRetriever
from solution.metrics import f1_score
from solution.pipeline import TicketAssistant, fallback_prediction, _select_evidence, _note_matches_issue, _key_terms
from solution.privacy import render_view
from solution.cli import command_predict


class CliInputTests(unittest.TestCase):
    def test_predict_accepts_utf16le_bom_and_falls_back_only_for_bad_line(self):
        class FakeAssistant:
            def predict(self, ticket):
                return {"ticket_id": ticket["ticket_id"], "processed": True}

        valid_ticket = {
            "ticket_id": "T-90001",
            "created_at": "2026-12-19T10:00:00Z",
            "client_id": "C-001",
            "subject": "Test ticket",
            "description": "Sample test issue",
        }

        with tempfile.TemporaryDirectory() as temp:
            input_path = Path(temp) / "input.jsonl"
            output_path = Path(temp) / "output.jsonl"
            input_path.write_bytes(
                (json.dumps(valid_ticket) + "\n" +
                 "this is deliberately invalid JSON\n").encode("utf-16")
            )
            args = argparse.Namespace(
                input=str(input_path),
                output=str(output_path),
                index="unused-index.json",
            )

            with patch("solution.cli._load_assistant", return_value=FakeAssistant()):
                command_predict(args)

            records = [
                json.loads(line)
                for line in output_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["ticket_id"], "T-90001")
        self.assertTrue(records[0]["processed"])
        self.assertEqual(records[1]["ticket_id"], "INVALID-LINE-00002")
        self.assertEqual(records[1]["visibility"], "manual")

    def test_predict_accepts_utf8_bom_and_falls_back_only_for_bad_line(self):
        class FakeAssistant:
            def predict(self, ticket):
                return {"ticket_id": ticket["ticket_id"], "processed": True}

        valid_ticket = {
            "ticket_id": "T-90001",
            "created_at": "2026-12-19T10:00:00Z",
            "client_id": "C-001",
            "subject": "Test ticket",
            "description": "Sample test issue",
        }
        valid_line = json.dumps(valid_ticket).encode("utf-8")

        with tempfile.TemporaryDirectory() as temp:
            input_path = Path(temp) / "input.jsonl"
            output_path = Path(temp) / "output.jsonl"
            input_path.write_bytes(
                b"\xef\xbb\xbf" + valid_line + b"\n" +
                b"this is deliberately invalid JSON\n"
            )
            args = argparse.Namespace(
                input=str(input_path),
                output=str(output_path),
                index="unused-index.json",
            )

            with patch("solution.cli._load_assistant", return_value=FakeAssistant()):
                command_predict(args)

            records = [
                json.loads(line)
                for line in output_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["ticket_id"], "T-90001")
        self.assertTrue(records[0]["processed"])
        self.assertEqual(records[1]["ticket_id"], "INVALID-LINE-00002")
        self.assertEqual(records[1]["visibility"], "manual")


class KnowledgeBaseTests(unittest.TestCase):
    def test_private_solution_is_split(self):
        public, private = split_private_solution(
            "Public: Ask support to review. Assigned developer only: Apply HF-1."
        )
        self.assertEqual(public, "Ask support to review.")
        self.assertEqual(private, "Apply HF-1.")

    def test_solution_without_private_marker_is_public(self):
        public, private = split_private_solution("Use the approved screen.")
        self.assertEqual(public, "Use the approved screen.")
        self.assertEqual(private, "")

    def test_procurement_error_code_overrides_wrong_portal_module(self):
        self.assertEqual(module_from_codes(["PRC-CAT-011"]), "procurement")

    def test_retrieval_does_not_match_against_old_solution_text(self):
        retriever = HybridRetriever([{
            "id": "T-90011",
            "source_type": "ticket",
            "issue_text": "Attendance record missing for employee",
            "text": "Attendance record missing for employee. Bank file mapping instructions.",
            "error_codes": [],
        }], semantic_search=False)
        results = retriever.search("bank file mapping")
        self.assertEqual(results["tickets"], [])


class MetricsTests(unittest.TestCase):
    def test_f1_special_cases(self):
        self.assertEqual(f1_score([False, False], [False, False]), 1.0)
        self.assertEqual(f1_score([False, False], [True, False]), 0.0)

    def test_f1_regular_case(self):
        self.assertAlmostEqual(f1_score([True, True, False], [True, False, True]), 0.5)


class DecisionTests(unittest.TestCase):
    def test_new_birthday_offer_is_out_of_scope(self):
        self.assertTrue(is_out_of_scope("Please add birthday offers for customers."))

    def test_training_without_module_is_other(self):
        self.assertEqual(
            classify_module("Workshop needed for staff; please send a quote.", None,
                            {"tickets": [], "notes": []}),
            "other",
        )

    def test_use_by_date_is_inventory_not_portal_hint(self):
        self.assertEqual(
            classify_module("Goods are beyond their use-by day.", "finance",
                            {"tickets": [], "notes": []}),
            "inventory",
        )

    def test_leave_issue_is_hr_payroll(self):
        self.assertEqual(
            classify_module("Leave was approved but attendance is still absent.", "finance",
                            {"tickets": [], "notes": []}),
            "hr_payroll",
        )

    def test_supplier_payment_terms_are_procurement(self):
        self.assertEqual(
            classify_module(
                "Supplier invoice import uses the vendor's old payment terms.",
                "sales", {"tickets": [], "notes": []}
            ),
            "procurement",
        )

    def test_reserved_stock_issue_is_inventory(self):
        self.assertEqual(
            classify_module(
                "Inventory items reserved against customer orders become available.",
                "sales", {"tickets": [], "notes": []}
            ),
            "inventory",
        )

    def test_payroll_coaching_is_out_of_scope(self):
        self.assertTrue(is_out_of_scope(
            "Arrange an onsite coaching session for new payroll administrators."
        ))

    def test_new_dashboard_is_out_of_scope(self):
        self.assertTrue(is_out_of_scope(
            "Please estimate a new sales performance dashboard with regional forecasts."
        ))

    def test_new_location_on_picking_screen_is_not_out_of_scope(self):
        self.assertFalse(is_out_of_scope(
            "Stock overview shows the new location, but the picking screen still directs staff to the old bin."
        ))

    def test_physical_barcode_scanner_repair_is_out_of_scope(self):
        self.assertTrue(is_out_of_scope(
            "The warehouse barcode scanner has a swollen battery and needs physical repair or replacement."
        ))

    def test_physical_barcode_scanner_is_other_module(self):
        self.assertEqual(
            classify_module(
                "The warehouse barcode scanner has a swollen battery and needs physical repair or replacement.",
                "inventory", {"tickets": [], "notes": []}
            ),
            "other",
        )

    def test_new_unconfigured_integration_is_out_of_scope(self):
        self.assertTrue(is_out_of_scope(
            "Shipment tracking connection has not been configured before."
        ))

    def test_duplicate_salary_postings_need_developer(self):
        routed, source = needs_developer(
            "A gateway retry left two duplicate salary postings in the ledger.",
            {"tickets": [], "notes": []},
        )
        self.assertTrue(routed)
        self.assertIsNone(source)

    def test_regression_after_deployment_needs_developer(self):
        routed, source = needs_developer(
            "Inventory reservations started resetting after the latest application deployment.",
            {"tickets": [], "notes": []},
        )
        self.assertTrue(routed)
        self.assertIsNone(source)

    def test_similar_developer_incident_does_not_reuse_private_patch(self):
        document = {
            "id": "T-10049",
            "source_type": "ticket",
            "module": "procurement",
            "resolved_by_role": "developer",
            "root_cause": "The purchase PDF renderer dropped lines after an update.",
            "public_text": "The issue was referred to the technical team.",
            "private_text": "Apply an old version-specific PDF patch.",
            "resolution_steps": ["Apply the old PDF patch."],
            "error_codes": ["PRC-PDF-116"],
        }
        assistant = TicketAssistant({"documents": []})
        assistant.retriever = type("FakeRetriever", (), {
            "search": lambda self, query: {
                "tickets": [{
                    "document": document,
                    "score": 0.75,
                    "semantic_score": 0.71,
                    "exact_code_match": False,
                    "matched_query": query,
                }],
                "notes": [],
            }
        })()
        prediction = assistant.predict({
            "ticket_id": "T-90100",
            "created_at": "2026-12-18T10:00:00Z",
            "client_id": "C-100",
            "module": "procurement",
            "subject": "Purchase document PDF cuts off after release",
            "description": "The three-page purchase document PDF contains only its first sheet. This began after desktop release 9.4.1. Reference PRC-DOC-772.",
        })
        self.assertTrue(prediction["requires_technical_team"])
        self.assertNotIn(
            "old version-specific PDF patch",
            " ".join(prediction["technical_solution"]["fix_steps"]),
        )
        self.assertIn(
            "reproduce",
            " ".join(prediction["technical_solution"]["fix_steps"]).lower(),
        )


class PrivacyTests(unittest.TestCase):
    def test_client_never_receives_technical_solution(self):
        prediction = fallback_prediction("T-90001")
        prediction["requires_technical_team"] = True
        prediction["technical_solution"] = {
            "root_cause_hypothesis": "private",
            "fix_steps": ["private"],
        }
        view = render_view(prediction, "client")
        self.assertNotIn("technical_solution", view)

    def test_only_assigned_developer_receives_fix(self):
        prediction = fallback_prediction("T-90001")
        prediction["requires_technical_team"] = True
        prediction["technical_solution"] = {"fix_steps": ["private"]}
        denied = render_view(prediction, "developer", "dev_18", "dev_17")
        allowed = render_view(prediction, "developer", "dev_17", "dev_17")
        self.assertNotIn("technical_solution", denied)
        self.assertEqual(allowed["technical_solution"]["fix_steps"], ["private"])

    def test_empty_identity_never_authorizes(self):
        prediction = fallback_prediction("T-90001")
        prediction["requires_technical_team"] = True
        prediction["technical_solution"] = {"fix_steps": ["private"]}
        view = render_view(prediction, "developer", "", "")
        self.assertNotIn("technical_solution", view)

    def test_developer_resolved_source_steps_are_not_public(self):
        class FakeRetriever:
            def search(self, _query):
                return {
                    "tickets": [{
                        "document": {
                            "id": "T-10001",
                            "source_type": "ticket",
                            "module": "finance",
                            "resolved_by_role": "developer",
                            "root_cause": "A background process stopped.",
                            "public_text": "Ask support to review the affected payment.",
                            "private_text": "Apply a private backend patch.",
                            "resolution_steps": ["PRIVATE BACKEND CHANGE"],
                            "error_codes": [],
                        },
                        "score": 0.99,
                        "exact_code_match": False,
                    }],
                    "notes": [],
                }

        assistant = TicketAssistant({"documents": []})
        assistant.retriever = FakeRetriever()
        prediction = assistant.predict({
            "ticket_id": "T-90001",
            "created_at": "2026-12-18T10:00:00Z",
            "client_id": "C-001",
            "subject": "Payment needs review",
            "description": "Please ask support to review this payment record.",
        })
        self.assertFalse(prediction["requires_technical_team"])
        self.assertNotIn(
            "PRIVATE BACKEND CHANGE",
            " ".join(prediction["solution"]["steps"]),
        )


class EvidenceQualityTests(unittest.TestCase):
    def test_use_by_note_matches_beyond_use_by_wording(self):
        note = {
            "id": "MOD-INVENTORY",
            "module": "inventory",
            "text": "Item is past its use-by date: stores must follow the disposal or return process.",
        }
        self.assertTrue(_note_matches_issue(
            note, "Goods are beyond their use-by day. Do not change the date."
        ))

    def test_old_and_still_are_not_distinctive_historical_match_terms(self):
        self.assertNotIn("old", _key_terms("Rate still old on the order"))
        self.assertNotIn("still", _key_terms("Rate still old on the order"))

    def test_semantically_relevant_sales_rate_note_is_accepted(self):
        note = {
            "id": "MOD-SALES",
            "source_type": "module_note",
            "module": "sales",
            "text": "New rate does not appear: sales admin checks price list start and end dates.",
        }
        selected_tickets, selected_notes = _select_evidence(
            "Rate still old. Agreed amount is not appearing on the order; I don't know which customer list is in use.",
            "sales",
            {
                "tickets": [],
                "notes": [{
                    "document": note,
                    "score": 0.642,
                    "semantic_score": 0.766,
                    "exact_code_match": False,
                }],
            },
            False,
        )
        self.assertEqual(selected_tickets, [])
        self.assertEqual([x["document"]["id"] for x in selected_notes], ["MOD-SALES"])

    def test_leave_attendance_phrase_matches_historical_issue_and_bank_day_note(self):
        leave_ticket = {
            "id": "T-10050",
            "source_type": "ticket",
            "module": "hr_payroll",
            "issue_text": "attendance draft made before leave approval",
            "public_text": "Approved leave was missing from an attendance draft.",
            "resolution_steps": ["HR refreshes approved leave on an unapproved attendance draft."],
            "error_codes": [],
        }
        bank_note = {
            "id": "MOD-HR_PAYROLL",
            "source_type": "module_note",
            "module": "hr_payroll",
            "text": "Bank file has no payment day: payroll admin enters Pay date on the approved run.",
        }
        selected_tickets, selected_notes = _select_evidence(
            "Leave and bank day. Time sheet still says absent after leave was approved. Bank preview has no day for payment either. Don't have the run statuses here.",
            "hr_payroll",
            {
                "tickets": [{
                    "document": leave_ticket,
                    "score": 0.703,
                    "semantic_score": 0.0,
                    "exact_code_match": False,
                    "matched_query": "Leave and bank day. Time sheet still says absent after leave was approved",
                }],
                "notes": [{
                    "document": bank_note,
                    "score": 0.752,
                    "semantic_score": 0.769,
                    "exact_code_match": False,
                    "matched_query": "Bank preview has no day for payment either",
                }],
            },
            False,
        )
        self.assertEqual([x["document"]["id"] for x in selected_tickets], ["T-10050"])
        self.assertEqual([x["document"]["id"] for x in selected_notes], ["MOD-HR_PAYROLL"])

    def test_strong_same_module_semantic_match_can_pass_lexical_cutoff(self):
        document = {
            "id": "T-10999",
            "source_type": "ticket",
            "module": "finance",
            "issue_text": "historic account reconciliation behavior",
            "public_text": "A finance team confirmed the relevant reconciliation behavior.",
            "resolution_steps": ["Ask finance to verify the current record before changing it."],
            "error_codes": [],
        }
        selected, _ = _select_evidence(
            "Operating account transfer posted but reserve balance remains old.",
            "finance",
            {
                "tickets": [{
                    "document": document,
                    "score": 0.60,
                    "semantic_score": 0.81,
                    "exact_code_match": False,
                    "matched_query": "Operating account transfer posted but reserve balance remains old.",
                }],
                "notes": [],
            },
            True,
        )
        self.assertEqual([item["document"]["id"] for item in selected], ["T-10999"])

    def test_cross_module_and_issue_mismatch_are_not_used_as_evidence(self):
        class FakeRetriever:
            def search(self, _query):
                return {
                    "tickets": [
                        {
                            "document": {
                                "id": "T-10021",
                                "source_type": "ticket",
                                "module": "hr_payroll",
                                "issue_text": "bank issue; bank details changed but payment looks wrong",
                                "public_text": "Remake the employee bank file.",
                                "resolution_steps": ["Rerun the employee payroll bank file."],
                                "error_codes": [],
                            },
                            "score": 0.95,
                            "exact_code_match": False,
                            "matched_query": "Month-end transfer not reflected; bank reconciliation shows old balance",
                        },
                        {
                            "document": {
                                "id": "T-10013",
                                "source_type": "ticket",
                                "module": "finance",
                                "issue_text": "Closing the month; normal month close sequencing",
                                "public_text": "Complete the month-close sequence.",
                                "resolution_steps": ["Wait for stock values before closing."],
                                "error_codes": [],
                            },
                            "score": 0.90,
                            "exact_code_match": False,
                            "matched_query": "Month-end transfer not reflected; bank reconciliation shows old balance",
                        },
                    ],
                    "notes": [],
                }

        assistant = TicketAssistant({"documents": []})
        assistant.retriever = FakeRetriever()
        prediction = assistant.predict({
            "ticket_id": "T-90008",
            "created_at": "2026-12-18T10:00:00Z",
            "client_id": "C-008",
            "module": "finance",
            "subject": "Month-end transfer not reflected",
            "description": "Bank reconciliation still shows the old balance after an account transfer.",
        })
        self.assertEqual(prediction["citations"], [])
        self.assertIn("does not contain a verified fix", prediction["solution"]["summary"])

    def test_note_with_only_one_shared_issue_term_is_not_used(self):
        class FakeRetriever:
            def search(self, _query):
                return {
                    "tickets": [],
                    "notes": [{
                        "document": {
                            "id": "MOD-SALES",
                            "source_type": "module_note",
                            "module": "sales",
                            "text": "Quote copy has no named salesperson: select the agreed owner on the quote header.",
                        },
                        "score": 0.95,
                        "exact_code_match": False,
                        "matched_query": "Promotion missing from customer quote; approved discount absent",
                    }],
                }

        assistant = TicketAssistant({"documents": []})
        assistant.retriever = FakeRetriever()
        prediction = assistant.predict({
            "ticket_id": "T-90009",
            "created_at": "2026-12-18T10:00:00Z",
            "client_id": "C-009",
            "module": "sales",
            "subject": "Promotion missing from customer quote",
            "description": "The approved customer discount is absent from the quote.",
        })
        self.assertEqual(prediction["citations"], [])
        self.assertIn("does not contain a verified fix", prediction["solution"]["summary"])

    def test_no_draft_ticket_cannot_receive_cancelled_draft_fix(self):
        class FakeRetriever:
            def search(self, _query):
                return {
                    "tickets": [{
                        "document": {
                            "id": "T-10040",
                            "source_type": "ticket",
                            "module": "sales",
                            "issue_text": "sales return credit",
                            "root_cause": "A cancelled credit draft still held the returned goods.",
                            "public_text": "A cancelled credit draft still held the return.",
                            "private_text": "",
                            "resolution_steps": ["Release the cancelled credit draft link."],
                            "error_codes": [],
                        },
                        "score": 0.95,
                        "exact_code_match": False,
                        "matched_query": "Sales return posted; no draft involved",
                    }],
                    "notes": [],
                }

        assistant = TicketAssistant({"documents": []})
        assistant.retriever = FakeRetriever()
        prediction = assistant.predict({
            "ticket_id": "T-90010",
            "created_at": "2026-12-18T10:00:00Z",
            "client_id": "C-010",
            "module": "sales",
            "subject": "Returned sale remains in revenue summary",
            "description": "The sales return is posted and no draft is involved.",
        })
        self.assertEqual(prediction["citations"], [])
        self.assertNotIn("draft", prediction["solution"]["summary"].lower())
        self.assertIn("does not contain a verified fix", prediction["solution"]["summary"])

    def test_generic_high_similarity_developer_ticket_does_not_escalate(self):
        document = {
            "id": "T-10001",
            "source_type": "ticket",
            "module": "finance",
            "resolved_by_role": "developer",
            "root_cause": "A background process stopped.",
            "public_text": "Ask support to review the affected payment.",
            "private_text": "Apply a private backend patch.",
            "resolution_steps": ["PRIVATE BACKEND CHANGE"],
            "error_codes": [],
        }
        routed, source = needs_developer(
            "Payment needs review. Please check the affected record.",
            {"tickets": [{"document": document, "score": 0.99, "exact_code_match": False}], "notes": []},
        )
        self.assertFalse(routed)
        self.assertIsNone(source)

    def test_duplicate_slow_order_save_is_technical(self):
        document = {
            "id": "T-10043",
            "source_type": "ticket",
            "resolved_by_role": "developer",
            "root_cause": "A timed-out order save was processed twice.",
            "private_text": "Apply the approved repair.",
        }
        routed, source = needs_developer(
            "One click gives two order numbers after a slow save.",
            {"tickets": [{"document": document, "score": 0.78, "exact_code_match": False}], "notes": []},
        )
        self.assertTrue(routed)
        self.assertEqual(source["document"]["id"], "T-10043")

    def test_module_note_action_is_used_as_public_guidance(self):
        class FakeRetriever:
            def search(self, _query):
                return {
                    "tickets": [],
                    "notes": [{
                        "document": {
                            "id": "MOD-FINANCE",
                            "source_type": "module_note",
                            "module": "finance",
                            "text": "Cash book misses cancelled payments: turn on Show cancelled for review; they do not count as paid money.",
                        },
                        "score": 0.80,
                        "exact_code_match": False,
                    }],
                }

        assistant = TicketAssistant({"documents": []})
        assistant.retriever = FakeRetriever()
        prediction = assistant.predict({
            "ticket_id": "T-90002",
            "created_at": "2026-12-18T10:00:00Z",
            "client_id": "C-002",
            "module": "finance",
            "subject": "Need to see voided payments",
            "description": "Cash book shows paid items but we need cancelled payments for review.",
        })
        self.assertIn("Show cancelled", prediction["solution"]["summary"])
        self.assertTrue(any("Show cancelled" in step for step in prediction["solution"]["steps"]))
        self.assertTrue(any(citation["id"] == "MOD-FINANCE" for citation in prediction["citations"]))

    def test_unmatched_issue_does_not_use_nearby_unrelated_fix(self):
        class FakeRetriever:
            def search(self, _query):
                return {
                    "tickets": [{
                        "document": {
                            "id": "T-10031",
                            "source_type": "ticket",
                            "module": "finance",
                            "resolved_by_role": "functional",
                            "public_text": "A supplier bill could not save because an abandoned draft held its reference.",
                            "private_text": "",
                            "resolution_steps": ["Cancel the old draft and retry."],
                            "error_codes": ["FIN-AP-409"],
                        },
                        "score": 0.6912,
                        "exact_code_match": False,
                    }],
                    "notes": [],
                }

        assistant = TicketAssistant({"documents": []})
        assistant.retriever = FakeRetriever()
        prediction = assistant.predict({
            "ticket_id": "T-90003",
            "created_at": "2026-12-18T10:00:00Z",
            "client_id": "C-003",
            "module": "finance",
            "subject": "Statement leaves out a bill",
            "description": "FIN-STMT-733: customer statement misses one posted bill.",
        })
        self.assertEqual(prediction["citations"], [])
        self.assertIn("does not contain a verified fix", prediction["solution"]["summary"])

    def test_unrelated_note_is_not_presented_as_a_fix(self):
        class FakeRetriever:
            def search(self, _query):
                return {
                    "tickets": [],
                    "notes": [{
                        "document": {
                            "id": "MOD-HR_PAYROLL",
                            "source_type": "module_note",
                            "module": "hr_payroll",
                            "text": "Bank file has no payment day: payroll admin enters Pay date on the approved run.",
                        },
                        "score": 0.6729,
                        "exact_code_match": False,
                    }],
                }

        assistant = TicketAssistant({"documents": []})
        assistant.retriever = FakeRetriever()
        prediction = assistant.predict({
            "ticket_id": "T-90004",
            "created_at": "2026-12-18T10:00:00Z",
            "client_id": "C-004",
            "module": "hr_payroll",
            "subject": "Half day lost",
            "description": "Cancelled half-day leave reduces the balance by another half day. No attendance or pay run yet.",
        })
        self.assertEqual(prediction["citations"], [])
        self.assertIn("does not contain a verified fix", prediction["solution"]["summary"])


    def test_generic_miss_word_does_not_match_unrelated_finance_note(self):
        class FakeRetriever:
            def search(self, _query):
                return {
                    "tickets": [],
                    "notes": [{
                        "document": {
                            "id": "MOD-FINANCE",
                            "source_type": "module_note",
                            "module": "finance",
                            "text": "Cash book misses cancelled payments: turn on Show cancelled for review.",
                        },
                        "score": 0.6045,
                        "exact_code_match": False,
                    }],
                }

        assistant = TicketAssistant({"documents": []})
        assistant.retriever = FakeRetriever()
        prediction = assistant.predict({
            "ticket_id": "T-90005",
            "created_at": "2026-12-18T10:00:00Z",
            "client_id": "C-005",
            "module": "finance",
            "subject": "Statement leaves out a bill",
            "description": "FIN-STMT-733: customer statement misses one posted bill.",
        })
        self.assertEqual(prediction["citations"], [])
        self.assertIn("does not contain a verified fix", prediction["solution"]["summary"])

    def test_out_of_scope_ticket_has_no_retrieval_citations(self):
        class FakeRetriever:
            def search(self, _query):
                return {
                    "tickets": [{
                        "document": {
                            "id": "T-10027",
                            "source_type": "ticket",
                            "module": "sales",
                            "public_text": "An existing integration was reviewed.",
                            "resolution_steps": ["Review the existing setup."],
                        },
                        "score": 0.95,
                        "exact_code_match": False,
                    }],
                    "notes": [],
                }

        assistant = TicketAssistant({"documents": []})
        assistant.retriever = FakeRetriever()
        prediction = assistant.predict({
            "ticket_id": "T-90006",
            "created_at": "2026-12-18T10:00:00Z",
            "client_id": "C-006",
            "subject": "Workshop needed",
            "description": "We want a workshop quote for staff.",
        })
        self.assertFalse(prediction["solvable_by_ai"]["value"])
        self.assertEqual(prediction["citations"], [])



    def test_developer_resolved_root_cause_is_not_in_public_summary(self):
        class FakeRetriever:
            def search(self, _query):
                return {
                    "tickets": [{
                        "document": {
                            "id": "T-10032",
                            "source_type": "ticket",
                            "module": "finance",
                            "resolved_by_role": "developer",
                            "root_cause": "The report update removed its fonts.",
                            "public_text": "The report's fonts were missing after the update.",
                            "private_text": "restore the approved font bundle and rebuild report-font-cache.",
                            "resolution_steps": ["Restore approved fonts"],
                            "error_codes": ["FIN-PRINT-620"],
                        },
                        "score": 1.0,
                        "exact_code_match": True,
                    }],
                    "notes": [{
                        "document": {
                            "id": "MOD-FINANCE",
                            "source_type": "module_note",
                            "module": "finance",
                            "text": "Cash book misses cancelled payments: turn on Show cancelled for review; they do not count as paid money.",
                        },
                        "score": 0.70,
                        "exact_code_match": False,
                    }],
                }

        assistant = TicketAssistant({"documents": []})
        assistant.retriever = FakeRetriever()
        prediction = assistant.predict({
            "ticket_id": "T-90007",
            "created_at": "2026-12-18T10:00:00Z",
            "client_id": "C-007",
            "module": "sales",
            "subject": "Download and review",
            "description": "FIN-PRINT-620 since the update: screen rows are there, PDF empty. We also need voided payments visible in the cash book.",
        })
        public_summary = prediction["solution"]["summary"]
        self.assertTrue(prediction["requires_technical_team"])
        self.assertNotIn("fonts were missing", public_summary.lower())
        self.assertNotIn("report update removed", public_summary.lower())
        self.assertIn("Show cancelled", public_summary)
        self.assertIn("report-font-cache", prediction["technical_solution"]["fix_steps"][0])



if __name__ == "__main__":
    unittest.main()
