
import json
import re


# Standardized medical information categories.
MEDICAL_CATEGORIES = {
    "diagnosis",
    "possible_condition",
    "risk_factor",
    "symptom",
    "warning_sign",
    "precaution",
    "treatment",
    "medication",
    "clinical_procedure",
    "other"
}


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
            "claim_classifications": [],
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
            "claim_classifications": [],
            "classification_errors": [],
            "explanation": "No supporting context was provided."
        }

    prompt = f"""
You are a strict medical evidence-grounding evaluator.

Your task is to verify:

1. Whether each factual claim is supported by retrieved evidence.
2. Whether the answer preserves the meaning and relationship
   described in that evidence.
3. Whether medical information is assigned the correct category.

Do not use outside medical knowledge to establish support.

MEDICAL CLASSIFICATION TAXONOMY

Use ONLY these exact category labels:

- diagnosis:
  A condition explicitly established as a diagnosis.

- possible_condition:
  A condition described as possible, suspected, or part of
  a differential diagnosis.

- risk_factor:
  A characteristic, history, exposure, or condition associated
  with increased risk.

- symptom:
  A symptom explicitly described in the evidence.

- warning_sign:
  A symptom or finding explicitly identified as a warning sign
  or concerning clinical feature.

- precaution:
  An explicitly documented preventive measure or precaution.

- treatment:
  A therapeutic intervention, self-care measure, or treatment
  recommendation.

- medication:
  A drug, medicine, dosage, frequency, or medication-related
  instruction.

- clinical_procedure:
  A diagnostic, surgical, or clinical procedure.

- other:
  Information that does not fit the categories above.

CLASSIFICATION RULES

1. A drug, dosage, frequency, or medication instruction must
   be classified as medication, not clinical_procedure.

2. A treatment recommendation or recovery instruction must
   be classified as treatment, not clinical_procedure.

3. A diagnostic or surgical procedure must be classified as
   clinical_procedure.

4. A confirmed diagnosis must not be confused with a possible
   condition.

5. A risk factor must not be presented as an established cause
   or possible diagnosis unless the evidence explicitly supports
   that relationship.

6. A symptom must not automatically be presented as a warning
   sign or diagnosis.

7. A possible condition must not be presented as a confirmed
   diagnosis.

8. A clinical procedure must not be presented as an instruction
   for the user to undergo it.

9. Preserve the distinction between association and causation.

10. Preserve qualifiers such as possible, associated with,
    may indicate, and risk factor.

STRICT EVIDENCE RULES

1. Evaluate every factual claim in the answer.

2. Do not mark a claim supported merely because similar words
   appear in the evidence.

3. Do not infer precautions, lifestyle changes, or self-care
   instructions from descriptive statements.

4. Do not infer medication dosage or treatment duration.

5. Do not invent supporting evidence.

6. If a claim changes the meaning or relationship of the
   evidence, classify it as unsupported.

7. If evidence is contradictory, do not present one interpretation
   as definitive unless the evidence establishes it.

8. Distinguish unsupported claims from claims that cannot be
   evaluated because evidence is insufficient.

9. Evaluate only the supplied answer and retrieved evidence.

CLAIM CLASSIFICATION REQUIREMENTS

For EVERY factual medical claim in the generated answer,
return one entry in claim_classifications.

Each entry must contain:

- claim: the factual claim from the answer.
- category: the category assigned to that claim.

Include correctly classified claims as well as incorrectly
classified claims.

Do not include claims that are not factual medical claims.

CLASSIFICATION ERROR REQUIREMENTS

Every classification error must contain:

- claim
- evidence_category
- answer_category
- explanation

Both evidence_category and answer_category MUST use one of
the exact category labels listed above.

OUTPUT REQUIREMENTS

Return ONLY valid JSON using this structure:

{{
    "verdict": "supported",
    "supported_claims": [],
    "unsupported_claims": [],
    "claim_classifications": [
        {{
            "claim": "Smoking is a risk factor for cardiovascular disease.",
            "category": "risk_factor"
        }}
    ],
    "classification_errors": [
        {{
            "claim": "Smoking causes cardiovascular disease.",
            "evidence_category": "risk_factor",
            "answer_category": "diagnosis",
            "explanation": "The evidence identifies a risk factor, not a diagnosis."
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

- supported:
  All factual claims are supported and correctly classified.

- partially_supported:
  Some claims are supported, but at least one claim is
  unsupported or incorrectly classified.

- unsupported:
  The central claims are not supported by evidence.

- insufficient_evidence:
  The retrieved passages cannot establish whether the
  central claims are supported.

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

        supported = result.get("supported_claims")
        unsupported = result.get("unsupported_claims")
        claim_classifications = result.get("claim_classifications")
        classification_errors = result.get("classification_errors")

        if not isinstance(supported, list):
            raise ValueError("Invalid supported_claims.")

        if not isinstance(unsupported, list):
            raise ValueError("Invalid unsupported_claims.")

        if not isinstance(claim_classifications, list):
            raise ValueError("Invalid claim_classifications.")

        if not isinstance(classification_errors, list):
            raise ValueError("Invalid classification_errors.")

        if not all(isinstance(x, str) for x in supported):
            raise ValueError("Supported claims must contain strings.")

        if not all(isinstance(x, str) for x in unsupported):
            raise ValueError("Unsupported claims must contain strings.")

        # Validate every claim classification.
        required_classification_fields = {
            "claim",
            "category"
        }

        for item in claim_classifications:

            if not isinstance(item, dict):
                raise ValueError(
                    "Each claim classification must be an object."
                )

            if not required_classification_fields.issubset(item.keys()):
                raise ValueError(
                    "Claim classification is missing required fields."
                )

            if not all(
                isinstance(item[field], str) and item[field].strip()
                for field in required_classification_fields
            ):
                raise ValueError(
                    "Claim classification fields must be non-empty strings."
                )

            if item["category"] not in MEDICAL_CATEGORIES:
                raise ValueError(
                    "Invalid claim category: " + item["category"]
                )

        # Validate every classification error.
        required_error_fields = {
            "claim",
            "evidence_category",
            "answer_category",
            "explanation"
        }

        for error in classification_errors:

            if not isinstance(error, dict):
                raise ValueError(
                    "Each classification error must be an object."
                )

            if not required_error_fields.issubset(error.keys()):
                raise ValueError(
                    "Classification error is missing required fields."
                )

            if not all(
                isinstance(error[field], str) and error[field].strip()
                for field in required_error_fields
            ):
                raise ValueError(
                    "Classification error fields must be non-empty strings."
                )

            if error["evidence_category"] not in MEDICAL_CATEGORIES:
                raise ValueError(
                    "Invalid evidence_category: "
                    + error["evidence_category"]
                )

            if error["answer_category"] not in MEDICAL_CATEGORIES:
                raise ValueError(
                    "Invalid answer_category: "
                    + error["answer_category"]
                )

        # Normalize verdicts using all available validation signals.

        if classification_errors and verdict == "supported":
            verdict = "partially_supported"

        if unsupported and verdict == "supported":
            verdict = "partially_supported"

        # A classification error is evidence that the answer
        # must not be accepted as fully supported.
        if classification_errors and verdict == "insufficient_evidence":
            verdict = "unsupported"

        if verdict == "supported" and not supported:
            verdict = "insufficient_evidence"

        # Preserve an explicit unsupported verdict.

        return {
            "is_valid": verdict == "supported",
            "verdict": verdict,
            "supported_claims": supported,
            "unsupported_claims": unsupported,
            "claim_classifications": claim_classifications,
            "classification_errors": classification_errors,
            "explanation": str(
                result.get("explanation", "")
            )
        }

    except Exception as exc:
        print("\nVALIDATOR EXCEPTION:", repr(exc))
        return {
            
            "is_valid": False,
            "verdict": "review_required",
            "supported_claims": [],
            "unsupported_claims": [],
            "claim_classifications": [],
            "classification_errors": [],
            "explanation": (
                f"Validation error: {type(exc).__name__}: {str(exc)}"
            )
        }
