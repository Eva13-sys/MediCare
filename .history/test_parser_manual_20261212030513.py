
from agents.validator_agent import parse_validation_json

tests = [
    "",
    "I cannot evaluate this answer.",
    """```json
{
    "verdict": "supported",
    "supported_claims": [],
    "unsupported_claims": [],
    "explanation": "OK"
}
```"""
]

for i, response in enumerate(tests, start=1):
    print(f"\nTEST {i}")
    print("Input:", repr(response))

    try:
        result = parse_validation_json(response)
        print("Parsed:", result)
    except Exception as exc:
        print("Error:", type(exc).__name__, str(exc))
