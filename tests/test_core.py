import unittest

from solution.decisions import classify_module, is_out_of_scope
from solution.knowledge_base import split_private_solution
from solution.metrics import f1_score
from solution.pipeline import TicketAssistant, fallback_prediction
from solution.privacy import render_view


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
                        "score": 0.30,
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


if __name__ == "__main__":
    unittest.main()
