
import json
import re


def _context_to_text(context):
    if isinstance(context, str):
        return context.strip()

    if not isinstance(context, (list, tuple)):
        context = [context]

    chunks = []

    for item in context:
        if hasattr(item, "page_content"):
            chunks.append(item.page_content)
        else:
            chunks.append(str(item))

    return "\n\n".join(chunks).strip()


def parse_validation_json(response_text):
    """Parse JSON returned by the validation LLM."""

    if not isinstance(response_text, str) or not response_text.strip():
        raise ValueError("Validator returned an empty response.")

    cleaned = response_text.strip()

    cleaned = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        cleaned,
        flags=re.IGNORECASE
    ).strip()

    try:
        parsed = json.loads(cleaned)

    except json.JSONDecodeError:
        match = re.search(
            r"\{.*\}",
            cleaned,
            re.DOTALL
        )

        if not match:
            raise ValueError(
                "No valid JSON object found in validator response."
            )

        parsed = json.loads(match.group(0))

    if not isinstance(parsed, dict):
        raise ValueError(
            "Validator response must be a JSON object."
        )

    return parsed


def validate(answer, context, llm):
    """
    Validate factual support and semantic relationships
    between generated claims and retrieved medical evidence.
    """

    if not isinstance(answer, str) or not answer.strip():
        return {
            "is_valid": False,
            "verdict": "invalid_input",
            "supported_claims": [],
            "unsupported_claims": [],
            "classification_errors": [],
            "explanation": "Answer is empty."
        }

    evidence = _context_to_text(context)

    if not evidence:
        return {
            "is_valid": False,
            "verdict": "insufficient_evidence",
            "supported_claims": [],
            "unsupported_claims": [],
            "classification_errors": [],
            "explanation": "No supporting context was provided."
        }

    prompt = f"""
You are a strict medical evidence-grounding evaluator.

Your task is to verify both:
1. Whether each factual claim is supported by retrieved evidence.
2. Whether the answer preserves the meaning and relationship
   described in that evidence.

Do not use outside medical knowledge to establish support.

IMPORTANT: EVIDENCE CLASSIFICATION

Classify medical information according to its actual role
in the retrieved evidence.

Use these categories:

- possible_condition: A condition explicitly described as a
  possible cause or differential diagnosis.
- risk_factor: A characteristic, history, exposure, or condition
  associated with increased risk.
- symptom: A symptom explicitly described in the evidence.
- warning_sign: A symptom or finding explicitly identified
  as a warning sign or concerning clinical feature.
- precaution: An explicitly documented preventive action
  or precaution.
- clinical_procedure: A diagnostic or clinical procedure.
- other: Information that does not fit the categories above.

STRICT RULES:

1. Evaluate every factual claim in the answer.

2. Do not mark a claim supported merely because similar words
   appear in the evidence.

3. Preserve the relationship between medical concepts.

4. A risk factor must not be presented as an established cause
   or possible diagnosis unless the evidence explicitly supports
   that relationship.

5. A symptom must not automatically be presented as a warning
   sign unless the evidence supports that classification.

6. A possible condition must not be presented as a confirmed
   diagnosis.

7. A clinical procedure must not be presented as a preventive
   recommendation or an instruction for the user to undergo it.

8. Do not convert an association into causation.

9. Do not convert descriptive information into a recommendation.

10. Do not infer precautions, lifestyle changes, or self-care
    instructions from general descriptive statements.

11. Preserve qualifiers such as possible, associated with,
    may indicate, and risk factor.

12. If a claim changes the meaning, category, or relationship
    of the source evidence, flag it as unsupported and identify
    the classification error.

13. Do not invent supporting evidence.

14. If the retrieved passages cannot establish a claim,
    classify it as unsupported or insufficiently supported.

15. Evaluate only the supplied answer and retrieved evidence.

OUTPUT REQUIREMENTS:

Return ONLY valid JSON using this structure:

{{
    "verdict": "supported",
    "supported_claims": [],
    "unsupported_claims": [],
    "classification_errors": [
        {{
            "claim": "Claim from the generated answer",
            "evidence_category": "risk_factor",
            "answer_category": "possible_condition",
            "explanation": "The evidence identifies this as a risk factor, not a possible cause."
        }}
    ],
    "explanation": "Brief explanation"
}}

Allowed verdicts:
- supported
- partially_supported
- unsupported
- insufficient_evidence

VERDICT RULES:

- supported: All factual claims are supported and correctly classified.
- partially_supported: Some claims are supported, but at least
  one claim is unsupported or incorrectly classified.
- unsupported: The central claims are not supported by evidence.
- insufficient_evidence: The retrieved passages cannot establish
  whether the central claims are supported.

ANSWER:
<answer>
{answer[:10000]}
</answer>

RETRIEVED EVIDENCE:
<evidence>
{evidence[:12000]}
</evidence>
"""

    try:
        response = llm.invoke(prompt)
        raw_output = response.content

        print("\n========== VALIDATOR RAW OUTPUT ==========")
        print("RAW OUTPUT:", repr(raw_output))
        print(
            "RESPONSE METADATA:",
            getattr(response, "response_metadata", {})
        )
        print("==========================================\n")

        result = parse_validation_json(raw_output)

        allowed_verdicts = {
            "supported",
            "partially_supported",
            "unsupported",
            "insufficient_evidence"
        }

        verdict = result.get("verdict")

        if verdict not in allowed_verdicts:
            raise ValueError("Invalid validation verdict.")

        supported = result.get("supported_claims", [])
        unsupported = result.get("unsupported_claims", [])
        classification_errors = result.get(
            "classification_errors", []
        )

        if not isinstance(supported, list):
            raise ValueError("Invalid supported_claims.")

        if not isinstance(unsupported, list):
            raise ValueError("Invalid unsupported_claims.")

        if not isinstance(classification_errors, list):
            raise ValueError("Invalid classification_errors.")

        if not all(isinstance(x, str) for x in supported):
            raise ValueError("Supported claims must contain strings.")

        if not all(isinstance(x, str) for x in unsupported):
            raise ValueError("Unsupported claims must contain strings.")

        if not all(isinstance(x, dict) for x in classification_errors):
            raise ValueError("Classification errors must contain objects.")

        # Classification errors are material validation failures.
        if classification_errors and verdict == "supported":
            verdict = "partially_supported"

        if unsupported and verdict == "supported":
            verdict = "partially_supported"

        if verdict == "supported" and not supported:
            verdict = "insufficient_evidence"

        if verdict == "unsupported" and not unsupported:
            verdict = "insufficient_evidence"

        return {
            "is_valid": verdict == "supported",
            "verdict": verdict,
            "supported_claims": supported,
            "unsupported_claims": unsupported,
            "classification_errors": classification_errors,
            "explanation": str(
                result.get("explanation", "")
            )
        }

    except Exception as exc:
        return {
            "is_valid": False,
            "verdict": "review_required",
            "supported_claims": [],
            "unsupported_claims": [],
            "classification_errors": [],
            "explanation": (
                f"Validation error: {type(exc).__name__}: {str(exc)}"
            )
        }
