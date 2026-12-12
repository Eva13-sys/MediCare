
def get_validation_confidence(validation_result: dict) -> tuple[int, str]:
    """
    Convert evidence-validation status into a reliability indicator.

    This is a validation indicator, not a calibrated probability
    that the medical answer is correct.
    """
    if not validation_result:
        return 0, "Not evaluated"

    verdict = validation_result.get("verdict", "").lower()

    confidence_mapping = {
        "supported": (100, "Evidence supported"),
        "partially_supported": (50, "Partially supported"),
        "unsupported": (0, "Unsupported"),
        "insufficient_evidence": (0, "Insufficient evidence"),
        "review_required": (0, "Review required"),
    }

    return confidence_mapping.get(
        verdict,
        (0, "Not evaluated")
    )
