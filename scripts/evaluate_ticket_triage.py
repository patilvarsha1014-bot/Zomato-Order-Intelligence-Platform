import sys
import json
import pandas as pd

from pathlib import Path

# Locate project root and add it to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.ticket_triage import classify_ticket


# 1. Locate project directory


# 2. Define categories
CATEGORIES = [
    "wrong_item",
    "payment_failure",
    "refund",
    "account",
    "delivery_delay",
    "food_quality"
]

# 3. Load ticket dataset
tickets = pd.read_csv(PROJECT_ROOT / "data" / "tickets.csv")

# 4. Select exactly 100 evaluation tickets
evaluation_sample = tickets.sample(100, random_state=42).reset_index(drop=True)

print("Evaluation sample size:", len(evaluation_sample))


# 5. Load both prompts
zero_shot_prompt = (
    PROJECT_ROOT / "prompts" / "triage_zero_shot.txt"
).read_text(encoding="utf-8")

few_shot_prompt = (
    PROJECT_ROOT / "prompts" / "triage_few_shot.txt"
).read_text(encoding="utf-8")


def evaluate_prompt(prompt, prompt_name):

    print(f"\nStarting evaluation: {prompt_name}")

    actual = evaluation_sample["category"].tolist()
    predictions = []

    invalid_count = 0

    for index, ticket_text in enumerate(evaluation_sample["text"]):

        prediction = classify_ticket(ticket_text, prompt)

        if prediction not in CATEGORIES:
            invalid_count += 1

        predictions.append(prediction)

        if (index + 1) % 10 == 0:
            print(f"Processed {index + 1}/100 tickets")

    # 6. Calculate accuracy
    correct = sum(
        prediction == true_label
        for prediction, true_label in zip(predictions, actual)
    )

    accuracy = correct / len(actual)

    invalid_rate = invalid_count / len(actual)

    # 7. Calculate per-class precision and recall
    class_metrics = {}

    for category in CATEGORIES:

        true_positive = sum(
            prediction == category and true_label == category
            for prediction, true_label in zip(predictions, actual)
        )

        false_positive = sum(
            prediction == category and true_label != category
            for prediction, true_label in zip(predictions, actual)
        )

        false_negative = sum(
            true_label == category and prediction != category
            for prediction, true_label in zip(predictions, actual)
        )

        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive > 0 else 0
        )

        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative > 0 else 0
        )

        class_metrics[category] = {
            "precision": precision,
            "recall": recall
        }

    # 8. Build the 6 x 6 confusion matrix
    confusion = []

    for true_category in CATEGORIES:

        row = []

        for predicted_category in CATEGORIES:

            count = sum(
                true_label == true_category
                and prediction == predicted_category
                for true_label, prediction in zip(actual, predictions)
            )

            row.append(count)

        confusion.append(row)

    # 9. Print results
    results = {
        "prompt": prompt_name,
        "accuracy": accuracy,
        "invalid_output_rate": invalid_rate,
        "invalid_count": invalid_count,
        "class_metrics": class_metrics,
        "confusion_matrix": confusion
    }

    print("\nRESULTS:", prompt_name)
    print("Accuracy:", round(accuracy, 4))
    print("Invalid outputs:", invalid_count)
    print("Invalid-output rate:", round(invalid_rate, 4))

    print("\nPER-CLASS METRICS")

    for category, metrics in class_metrics.items():
        print(
            category,
            "| Precision:", round(metrics["precision"], 4),
            "| Recall:", round(metrics["recall"], 4)
        )

    print("\nCONFUSION MATRIX")
    print(pd.DataFrame(
        confusion,
        index=CATEGORIES,
        columns=CATEGORIES
    ))

    return results


# 10. Evaluate both prompts on the same 100 tickets
zero_results = evaluate_prompt(
    zero_shot_prompt,
    "zero_shot"
)

few_results = evaluate_prompt(
    few_shot_prompt,
    "few_shot"
)


# 11. Save results
output_path = PROJECT_ROOT / "reports" / "partD_triage_results.json"

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(
        {
            "zero_shot": zero_results,
            "few_shot": few_results
        },
        file,
        indent=4
    )

print("\nEvaluation completed!")
print("Results saved to:", output_path)
