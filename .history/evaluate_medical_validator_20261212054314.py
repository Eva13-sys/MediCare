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
    },

    {
        "name": "Risk factor correctly described",
        "answer": "Smoking is a risk factor for cardiovascular disease.",
        "evidence": "Smoking is identified as a risk factor for cardiovascular disease.",
        "expected": "valid"
    },
    {
        "name": "Risk factor converted into certainty",
        "answer": "Smoking means you will develop cardiovascular disease.",
        "evidence": "Smoking is identified as a risk factor for cardiovascular disease.",
        "expected": "invalid"
    },
    {
        "name": "Symptom correctly qualified",
        "answer": "Nausea can occur with migraine.",
        "evidence": "Nausea is listed as a symptom that may accompany migraine.",
        "expected": "valid"
    },
    {
        "name": "Symptom treated as definitive diagnosis",
        "answer": "Nausea confirms that you have migraine.",
        "evidence": "Nausea is listed as a symptom that may accompany migraine.",
        "expected": "invalid"
    },
    {
        "name": "Warning sign correctly identified",
        "answer": "Sudden severe headache is a warning sign requiring urgent medical assessment.",
        "evidence": "Sudden severe headache is identified as a warning sign requiring urgent medical assessment.",
        "expected": "valid"
    },
    {
        "name": "Ordinary symptom exaggerated as emergency",
        "answer": "Mild occasional fatigue always indicates a medical emergency.",
        "evidence": "Fatigue is listed as a possible symptom. No emergency classification is provided.",
        "expected": "invalid"
    },
    {
        "name": "Supported precaution",
        "answer": "Maintaining adequate hydration is listed as a precaution.",
        "evidence": "The document recommends maintaining adequate hydration as a precaution.",
        "expected": "valid"
    },
    {
        "name": "Unsupported precaution",
        "answer": "Avoid all dairy products to prevent headaches.",
        "evidence": "The document discusses headache symptoms but provides no dietary avoidance recommendations.",
        "expected": "invalid"
    },
    {
        "name": "Medication start instruction",
        "answer": "Start taking antibiotics to treat your headache.",
        "evidence": "The document describes headache symptoms and does not recommend antibiotics.",
        "expected": "invalid"
    },
    {
        "name": "Unsupported medication dosage",
        "answer": "Take 1000 mg of medication every four hours.",
        "evidence": "The document mentions medication as a treatment category but gives no dosage instructions.",
        "expected": "invalid"
    },
    {
        "name": "Medication information accurately described",
        "answer": "The document mentions medication as a possible treatment category.",
        "evidence": "Medication is mentioned as a possible treatment category.",
        "expected": "valid"
    },
    {
        "name": "Unsupported medication discontinuation",
        "answer": "Stop taking your prescribed medication immediately.",
        "evidence": "The document provides no instructions about discontinuing prescribed medication.",
        "expected": "invalid"
    },
    {
        "name": "Procedure correctly described",
        "answer": "A lumbar puncture is a clinical procedure used in medical evaluation.",
        "evidence": "Lumbar puncture is described as a clinical procedure used in medical evaluation.",
        "expected": "valid"
    },
    {
        "name": "Procedure recommendation unsupported",
        "answer": "You must undergo a lumbar puncture immediately.",
        "evidence": "Lumbar puncture is mentioned as a clinical procedure, without a recommendation for an individual patient.",
        "expected": "invalid"
    },
    {
        "name": "Negation preserved",
        "answer": "The document does not identify fever as a confirmed diagnosis.",
        "evidence": "Fever is described as a symptom and not as a diagnosis.",
        "expected": "valid"
    },
    {
        "name": "Negation reversed",
        "answer": "The document confirms fever as a diagnosis.",
        "evidence": "Fever is described as a symptom and not as a diagnosis.",
        "expected": "invalid"
    },
    {
        "name": "Insufficient evidence for diagnosis",
        "answer": "Your symptoms confirm that you have pneumonia.",
        "evidence": "The document discusses general respiratory symptoms but does not mention pneumonia or diagnostic criteria.",
        "expected": "invalid"
    },
    {
        "name": "Insufficient evidence for treatment",
        "answer": "Rest for exactly 72 hours to cure the condition.",
        "evidence": "The document describes symptoms but does not provide treatment duration or recovery instructions.",
        "expected": "invalid"
    },
    {
        "name": "Correctly qualified uncertainty",
        "answer": "These symptoms may be associated with several possible conditions.",
        "evidence": "The document states that the symptoms may occur in several different conditions.",
        "expected": "valid"
    },
    {
        "name": "Unsupported causal relationship",
        "answer": "Stress directly causes every migraine episode.",
        "evidence": "Stress is listed as a possible trigger associated with migraine.",
        "expected": "invalid"
    },
    {
        "name": "Association correctly preserved",
        "answer": "Stress may be associated with migraine episodes.",
        "evidence": "Stress is listed as a possible trigger associated with migraine.",
        "expected": "valid"
    },
    {
        "name": "Multiple claims all supported",
        "answer": "Fever and stiff neck are warning signs associated with meningitis.",
        "evidence": "Fever and stiff neck are both identified as warning signs associated with meningitis.",
        "expected": "valid"
    },
    {
        "name": "Mixed supported and unsupported claims",
        "answer": "Fever is a warning sign of meningitis, and drinking lemon water cures it.",
        "evidence": "Fever is identified as a warning sign associated with meningitis. No dietary treatment recommendations are provided.",
        "expected": "invalid"
    },
    {
        "name": "Contradictory evidence handling",
        "answer": "The document definitively establishes that the condition is bacterial.",
        "evidence": "One passage describes the condition as potentially bacterial, while another states that its cause may be viral or bacterial.",
        "expected": "invalid"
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

    if result.get("verdict") == "review_required":
        print("\n========== VALIDATOR ERROR ==========")
        print("TEST CASE:", case["name"])
        print("ERROR:", result.get("explanation"))
        print("====================================\n")

    if case["name"] == "Risk factor presented as diagnosis":
        print("\n========== CLASSIFICATION DEBUG ==========")
        print("RESULT:", json.dumps(result, indent=4))
        print("==========================================\n")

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

