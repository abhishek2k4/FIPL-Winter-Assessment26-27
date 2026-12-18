import unittest

from solution.knowledge_base import split_private_solution
from solution.metrics import f1_score
from solution.privacy import render_view
from solution.pipeline import fallback_prediction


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


if __name__ == "__main__":
    unittest.main()
