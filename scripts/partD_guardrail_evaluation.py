import json
import sys
from pathlib import Path


# Project root
ROOT = Path(__file__).resolve().parents[1]

# Add project root to Python import path
sys.path.insert(0, str(ROOT))

from app.rag_answer import check_similarity_threshold

# Dataset paths
GOLDEN_PATH = ROOT / "data" / "golden_set.json"
OOS_PATH = ROOT / "data" / "oos_questions.json"

# Load golden questions
with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
    golden_questions = json.load(f)

# Load out-of-scope questions
with open(OOS_PATH, "r", encoding="utf-8") as f:
    oos_questions = json.load(f)

# Verify dataset sizes
assert len(golden_questions) == 16
assert len(oos_questions) == 8

print("Golden questions:", len(golden_questions))
print("Out-of-scope questions:", len(oos_questions))
print("Total questions:", len(golden_questions) + len(oos_questions))

# Similarity thresholds to evaluate
thresholds = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]

print("\n========== GUARDRAIL THRESHOLD EVALUATION ==========")

evaluation_results = []

for threshold in thresholds:

    golden_answered = 0
    oos_refused = 0

    # Evaluate golden questions
    for item in golden_questions:
        question = item["question"]

        result = check_similarity_threshold(question, threshold)

        if result["allowed"]:
            golden_answered += 1

    # Evaluate out-of-scope questions
    for item in oos_questions:
        question = item["question"]

        result = check_similarity_threshold(question, threshold)

        if not result["allowed"]:
            oos_refused += 1

    # Calculate rates
    golden_answer_rate = golden_answered / len(golden_questions)

    oos_refusal_rate = oos_refused / len(oos_questions)

    combined_rate = (
        golden_answered + oos_refused
    ) / 24

    evaluation_results.append({
        "threshold": threshold,
        "golden_answer_rate": golden_answer_rate,
        "oos_refusal_rate": oos_refusal_rate,
        "combined_rate": combined_rate
    })

    print(
        f"Threshold: {threshold:.2f} | "
        f"Golden answered: {golden_answer_rate:.4f} | "
        f"OOS refused: {oos_refusal_rate:.4f} | "
        f"Combined: {combined_rate:.4f}"
    )

# Select the best threshold.
# max() returns the first item when combined rates tie,
# so the lower threshold wins because thresholds are ascending.
best_result = max(
    evaluation_results,
    key=lambda x: x["combined_rate"]
)

print("\n========== BEST THRESHOLD ==========")
print("Best threshold:", best_result["threshold"])
print("Combined correct-behaviour rate:", best_result["combined_rate"])
