
def get_advice(chatModel, symptoms, context):
    """
    Generate medical guidance using retrieved knowledge-base evidence.
    """

    context_text = "\n\n".join(
        document.page_content
        if hasattr(document, "page_content")
        else str(document)
        for document in context
    )

    prompt = f"""
You are a medical information assistant.

Your task is to provide general educational information,
not a diagnosis or personalized treatment.

User's symptoms or question:
{symptoms}

Retrieved medical evidence:
{context_text}

Instructions:
1. Explain possible causes only when supported by the evidence.
2. Provide general precautions and self-care measures supported by the evidence.
3. Explain when professional medical evaluation may be necessary.
4. Clearly identify emergency warning signs if supported by the evidence.
5. Do not invent medical facts, medication dosages, or treatment recommendations.
6. If the retrieved evidence is insufficient, explicitly state that.
7. Do not claim that a condition is diagnosed.

Structure your response using:
- Possible causes
- Precautions and self-care
- When to seek medical attention
- Important limitations

Answer:
"""

    return chatModel.invoke(prompt).content
