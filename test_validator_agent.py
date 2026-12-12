import unittest

from agents.validator_agent import validate

class FakeResponse:
    def __init__(self, content):
        self.content = content

class FakeLLM:
    def __init__(self, output):
        self.output = output

    def invoke(self, prompt):
        return FakeResponse(self.output)

class TestValidatorAgent(unittest.TestCase):
    def test_supported_answer(self):

        llm = FakeLLM("""
        {
            "verdict": "supported",
            "supported_claims": ["Claim supported by evidence"],
            "unsupported_claims": [],
            "claim_classifications": [],
            "classification_errors": [],
            "explanation": "Evidence supports the answer."
        }
        """)

        result = validate(
            answer="Dehydration can cause thirst.",
            context="Dehydration can cause increased thirst.",
            llm=llm
        )

        self.assertTrue(result["is_valid"])
        self.assertEqual(result["verdict"], "supported")

    def test_unsupported_answer(self):

        llm = FakeLLM("""
        {
            "verdict": "unsupported",
            "supported_claims": [],
            "unsupported_claims": ["Claim not supported"],
            "claim_classifications": [],
            "classification_errors": [],
            "explanation": "No supporting evidence."
        }
        """)

        result = validate(
            answer="Dehydration always causes fever.",
            context="Dehydration can cause thirst.",
            llm=llm
        )

        self.assertFalse(result["is_valid"])
        self.assertEqual(result["verdict"], "unsupported")

    def test_empty_context(self):

        llm = FakeLLM("{}")

        result = validate(
            answer="Some medical answer",
            context="",
            llm=llm
        )

        self.assertEqual(
            result["verdict"],
            "insufficient_evidence"
        )

    def test_invalid_llm_output(self):

        llm = FakeLLM("This is not valid JSON")

        result = validate(
            answer="Some answer",
            context="Some evidence",
            llm=llm
        )

        self.assertFalse(result["is_valid"])
        self.assertEqual(
            result["verdict"],
            "review_required"
        )


if __name__ == "__main__":
    unittest.main()