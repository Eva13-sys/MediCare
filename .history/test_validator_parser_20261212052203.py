
import unittest

from agents.validator_agent import parse_validation_json


class TestValidationParser(unittest.TestCase):

    def test_plain_json(self):
        response = '{"verdict": "supported", "supported_claims": ["Claim"], "unsupported_claims": [], "explanation": "OK"}'

        result = parse_validation_json(response)

        self.assertEqual(result["verdict"], "supported")

    def test_markdown_json(self):
        response = '''```json
{
    "verdict": "supported",
    "supported_claims": ["Claim"],
    "unsupported_claims": [],
    "claim_classifications": [],
    "explanation": "OK"
}
```'''

        result = parse_validation_json(response)

        self.assertEqual(result["verdict"], "supported")

    def test_json_with_surrounding_text(self):
        response = '''Here is the result:
{"verdict": "supported", "supported_claims": ["Claim"], "unsupported_claims": [], "explanation": "OK"}
End of result.'''

        result = parse_validation_json(response)

        self.assertEqual(result["verdict"], "supported")

    def test_empty_response(self):
        with self.assertRaises(ValueError):
            parse_validation_json("")

    def test_invalid_json(self):
        with self.assertRaises(ValueError):
            parse_validation_json("This is not JSON")


if __name__ == "__main__":
    unittest.main()
