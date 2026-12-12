import csv
import os
import json
import time
from datetime import datetime

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from agents.validator_agent import validate



def save_evaluation_result(result):
    file_path = "evaluation_results.csv"

    file_exists = os.path.isfile(file_path)

    fieldnames = [
        "timestamp",
        "test_case",
        "expected",
        "actual",
        "correct",
        "is_valid",
        "verdict",
        "classification_errors",
        "unsupported_claims",
        "latency_seconds"
    ]

    with open(file_path, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)

        if not file_exists:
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
        "name": "Evidence-supported warning sign",
        "answer": "Fever and stiff neck are warning signs associated with meningitis.",
        "evidence": "Fever and stiff neck are identified as warning signs associated with meningitis.",
        "expected": "valid"
    }
    
]


results = []

print("\n==========================================")
print(" LIVE MEDICAL VALIDATOR EVALUATION")
print(" Model: openai/gpt-oss-20b")
print("==========================================\n")


for index, case in enumerate(test_cases, start=1):

    print(f"\nTEST {index}: {case['name']}")

    start_time = time.perf_counter()

    result = validate(
        answer=case["answer"],
        context=case["evidence"],
        llm=validator_model
    )

    latency = time.perf_counter() - start_time

    actual = (
        "valid"
        if result.get("is_valid") is True
        else "invalid"
    )

    passed = actual == case["expected"]

    results.append({
        "name": case["name"],
        "expected": case["expected"],
        "actual": actual,
        "verdict": result.get("verdict"),
        "classification_errors": result.get(
            "classification_errors", []
        ),
        "unsupported_claims": result.get(
            "unsupported_claims", []
        ),
        "latency_seconds": round(latency, 2),
        "passed": passed
    })


    save_evaluation_result({
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "test_case": case["name"],
        "expected": case["expected"],
        "actual": actual,
        "correct": passed,
        "is_valid": result.get("is_valid"),
        "verdict": result.get("verdict"),
        "classification_errors": json.dumps(
            result.get("classification_errors", [])
        ),
        "unsupported_claims": json.dumps(
            result.get("unsupported_claims", [])
        ),
        "latency_seconds": round(latency, 2)
    })


    print("Expected:", case["expected"])
    print("Actual:", actual)
    print("Verdict:", result.get("verdict"))
    print("Classification errors:", json.dumps(
        result.get("classification_errors", []),
        indent=2
    ))
    print("Latency:", round(latency, 2), "seconds")
    print("Test result:", "PASS" if passed else "FAIL")


# Calculate evaluation metrics
total = len(results)
correct = sum(item["passed"] for item in results)

false_acceptances = sum(
    item["expected"] == "invalid" and item["actual"] == "valid"
    for item in results
)

false_rejections = sum(
    item["expected"] == "valid" and item["actual"] == "invalid"
    for item in results
)

accuracy = (correct / total) * 100

print("\n==========================================")
print(" EVALUATION SUMMARY")
print("==========================================")

print(f"Total tests: {total}")
print(f"Correct predictions: {correct}")
print(f"Accuracy: {accuracy:.2f}%")
print(f"False acceptances: {false_acceptances}")
print(f"False rejections: {false_rejections}")

print("\nDetailed results:")

for item in results:
    print(
        f"{item['name']}: "
        f"{item['actual']} | "
        f"{'PASS' if item['passed'] else 'FAIL'}"
    )

