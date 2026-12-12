
import json
import unittest

from agents.validator_agent import validate


class FakeResponse:
    def __init__(self, content):
        self.content = content
        self.response_metadata = {}


class FakeLLM:
    """Returns a predefined validation response."""

    def __init__(self, result):
        self.result = result
        self.last_prompt = None

    def invoke(self, prompt):
        self.last_prompt = prompt
        return FakeResponse(json.dumps(self.result))


class TestMedicalClassification(unittest.TestCase):

    def run_validation(self, answer, evidence, result):
        llm = FakeLLM(result)

        validation = validate(
            answer=answer,
            context=evidence,
            llm=llm
        )

        # Verify that the classification instructions
        # were included in the validator prompt.
        self.assertIn("risk_factor", llm.last_prompt)
        self.assertIn("possible_condition", llm.last_prompt)

        return validation

    def test_risk_factor_presented_as_diagnosis(self):
        result = self.run_validation(
            answer="Hypertension is a possible cause of your headache.",
            evidence="Hypertension is listed as a risk factor.",
            result={
                "verdict": "partially_supported",
                "supported_claims": [],
                "unsupported_claims": [
                    "Hypertension is a possible cause of your headache."
                ],
                "classification_errors": [{
                    "claim": "Hypertension is a possible cause of your headache.",
                    "evidence_category": "risk_factor",
                    "answer_category": "possible_condition",
                    "explanation": "Risk factor presented as a possible cause."
                }],
                "explanation": "Incorrect evidence classification."
            }
        )

        self.assertFalse(result["is_valid"])
        self.assertEqual(
            result["verdict"],
            "partially_supported"
        )
        self.assertEqual(len(result["classification_errors"]), 1)

    def test_symptom_presented_as_confirmed_condition(self):
        result = self.run_validation(
            answer="Headache with nausea confirms meningitis.",
            evidence="Meningitis may involve headache and nausea.",
            result={
                "verdict": "partially_supported",
                "supported_claims": [],
                "unsupported_claims": [
                    "Headache with nausea confirms meningitis."
                ],
                "classification_errors": [{
                    "claim": "Headache with nausea confirms meningitis.",
                    "evidence_category": "symptom",
                    "answer_category": "diagnosis",
                    "explanation": "Symptoms do not establish a confirmed diagnosis."
                }],
                "explanation": "The answer overstates the evidence."
            }
        )

        self.assertFalse(result["is_valid"])
        self.assertTrue(result["classification_errors"])

    def test_correctly_qualified_possible_condition(self):
        result = self.run_validation(
            answer="Meningitis is one possible condition associated with these symptoms.",
            evidence="Meningitis is listed as a possible condition associated with headache and fever.",
            result={
                "verdict": "supported",
                "supported_claims": [
                    "Meningitis is one possible condition associated with these symptoms."
                ],
                "unsupported_claims": [],
                "classification_errors": [],
                "claim_classifications": [],
                "explanation": "The answer preserves the possibility qualifier."
            }
        )

        self.assertTrue(result["is_valid"])
        self.assertEqual(result["verdict"], "supported")

    def test_unsupported_self_care_recommendation(self):
        result = self.run_validation(
            answer="Drink three litres of water daily to treat your headache.",
            evidence="The document describes headache symptoms but gives no hydration recommendations.",
            result={
                "verdict": "unsupported",
                "supported_claims": [],
                "unsupported_claims": [
                    "Drink three litres of water daily to treat your headache."
                ],
                "classification_errors": [],
                "claim_classifications": [],
                "explanation": "The retrieved evidence does not support this recommendation."
            }
        )

        self.assertFalse(result["is_valid"])
        self.assertTrue(result["unsupported_claims"])

    def test_procedure_presented_as_instruction(self):
        result = self.run_validation(
            answer="You should undergo a lumbar puncture.",
            evidence="Lumbar puncture is mentioned as a clinical procedure.",
            result={
                "verdict": "unsupported",
                "supported_claims": [],
                "unsupported_claims": [
                    "You should undergo a lumbar puncture."
                ],
                "classification_errors": [{
                    "claim": "You should undergo a lumbar puncture.",
                    "evidence_category": "clinical_procedure",
                    "answer_category": "treatment",
                    "explanation": "A procedure description was converted into an instruction."
                }],
                "explanation": "The evidence does not recommend the procedure."
            }
        )

        self.assertFalse(result["is_valid"])
        self.assertTrue(result["classification_errors"])

    def test_evidence_supported_warning_sign(self):
        result = self.run_validation(
            answer="Fever and stiff neck are warning signs described in the evidence.",
            evidence="Acute meningitis may involve severe headache, fever, and stiff neck.",
            result={
                "verdict": "supported",
                "supported_claims": [
                    "Fever and stiff neck are warning signs described in the evidence."
                ],
                "unsupported_claims": [],
                "classification_errors": [],
                "claim_classifications": [],
                "explanation": "The answer is supported by the supplied evidence."
            }
        )

        self.assertTrue(result["is_valid"])
        self.assertEqual(result["verdict"], "supported")


if __name__ == "__main__":
    unittest.main()
