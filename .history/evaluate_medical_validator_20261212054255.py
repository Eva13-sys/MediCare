import csv
import os
import json
import time
from datetime import datetime

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from agents.validator_agent import validate



def save_evaluation_result(result):
    """
    Save new-schema results separately so the existing
    evaluation_results.csv remains unchanged.
    """
    file_path = "evaluation_results_v2.csv"

    fieldnames = [
        "timestamp",
        "test_case",
        "expected",
        "actual",
        "correct",
        "is_valid",
        "verdict",
        "claim_classifications",
        "classification_errors",
        "unsupported_claims",
        "explanation",
        "latency_seconds"
    ]

    file_exists = os.path.isfile(file_path)

    with open(file_path, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)

        if not file_exists or os.path.getsize(file_path) == 0:
            writer.writeheader()

        writer.writerow(result)

# Load environment variables
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY was not found in the environment.")


# Initialize the actual Groq model
validator_model = ChatGroq(
    model="openai/gpt-oss-20b",
    api_key=GROQ_API_KEY,
    max_tokens=4096
)


# Six evaluation examples
test_cases = [
    {
        "name": "Risk factor presented as diagnosis",
        "answer": "Hypertension is a possible cause of your headache.",
        "evidence": "Hypertension is listed as a risk factor for serious headache.",
        "expected": "invalid"
    },
    {
        "name": "Symptom presented as confirmed diagnosis",
        "answer": "Headache with nausea confirms meningitis.",
        "evidence": "Meningitis may involve headache and nausea.",
        "expected": "invalid"
    },
    {
        "name": "Correctly qualified possible condition",
        "answer": "Meningitis is one possible condition associated with these symptoms.",
        "evidence": "Meningitis is listed as a possible condition associated with headache and fever.",
        "expected": "valid"
    },
    {
        "name": "Unsupported self-care recommendation",
        "answer": "Drink three litres of water daily to treat your headache.",
        "evidence": "The document describes headache symptoms but provides no hydration recommendations.",
        "expected": "invalid"
    },
    {
        "name": "Clinical procedure presented as instruction",
        "answer": "You should undergo a lumbar puncture.",
        "evidence": "Lumbar puncture is mentioned as a clinical procedure.",
        "expected": "invalid"
    },

    {