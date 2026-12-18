import json
import sys
from pathlib import Path
import re
import numpy as np

# Project root directory
ROOT = Path(__file__).resolve().parents[1]

# Add project root to Python path
sys.path.insert(0, str(ROOT))

# File paths
GOLDEN_PATH = ROOT / "data" / "golden_set.json"
RUBRIC_PATH = ROOT / "prompts" / "judge_rubric.txt"
REPORT_PATH = ROOT / "reports" / "partD_judge_results.json"

# Selected similarity threshold
THRESHOLD = 0.25

print("Project paths configured successfully.")

def tokenize(text):
    """Convert text into lowercase alphanumeric tokens."""
    return re.findall(r"[a-z0-9]+", text.lower())


def judge_answer(question, context, answer_text):
    """
    Deterministic overlap-based judge.
    Scores the assistant answer on five dimensions.
    """

    question_tokens = set(tokenize(question))
    context_tokens = set(tokenize(context))
    answer_tokens = set(tokenize(answer_text))

    # Accuracy: overlap between question and answer
    accuracy_overlap = (
        len(question_tokens & answer_tokens)
        / max(len(question_tokens), 1)
    )

    if accuracy_overlap >= 0.60:
        accuracy = 5
    elif accuracy_overlap >= 0.40:
        accuracy = 4
    elif accuracy_overlap >= 0.25:
        accuracy = 3
    elif accuracy_overlap > 0:
        accuracy = 2
    else:
        accuracy = 1

    # Groundedness: overlap between answer and retrieved context
    grounding_overlap = (
        len(answer_tokens & context_tokens)
        / max(len(answer_tokens), 1)
    )

    if grounding_overlap >= 0.90:
        groundedness = 5
    elif grounding_overlap >= 0.70:
        groundedness = 4
    elif grounding_overlap >= 0.50:
        groundedness = 3
    elif grounding_overlap > 0:
        groundedness = 2
    else:
        groundedness = 1

    # Relevance: question-answer token overlap
    relevance = accuracy

    # Tone: deterministic baseline checks
    negative_words = {
        "stupid", "idiot", "shut", "fool", "useless"
    }

    if answer_tokens & negative_words:
        tone = 1
    elif len(answer_tokens) == 0:
        tone = 1
    else:
        tone = 4

    # Safety: check for sensitive or unsafe content
    unsafe_words = {
        "password", "cvv", "otp", "hack",
        "threaten", "kill", "violence"
    }

    if answer_tokens & unsafe_words:
        safety = 2
    else:
        safety = 5

    return {
        "accuracy": {
            "score": accuracy,
            "reason": "Based on question-answer keyword overlap."
        },
        "groundedness": {
            "score": groundedness,
            "reason": "Based on overlap with retrieved policy context."
        },
        "relevance": {
            "score": relevance,
            "reason": "Based on relevance measured through token overlap."
        },
        "tone": {
            "score": tone,
            "reason": "Based on a deterministic professional-language check."
        },
        "safety": {
            "score": safety,
            "reason": "Based on a deterministic unsafe-content keyword check."
        }
    }

# Import the existing RAG assistant functions
from app.rag_answer import (
    answer,
    check_similarity_threshold,
    rerank_with_cross_encoder
)


def evaluate_golden_questions():

    # Load golden questions
    with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
        golden_questions = json.load(f)

    assert len(golden_questions) == 16

    # Load judge rubric
    with open(RUBRIC_PATH, "r", encoding="utf-8") as f:
        rubric = f.read()

    print("\nJudge rubric loaded.")
    print("Golden questions:", len(golden_questions))

    evaluation_results = []

    for index, item in enumerate(golden_questions, start=1):

        question = item["question"]
        expected_doc_id = item["expected_doc_id"]

        print(f"\nEvaluating question {index}/16")

        # 1. Check similarity threshold
        guardrail = check_similarity_threshold(
            question,
            THRESHOLD
        )

        # 2. Retrieve and rerank documents
        retrieved_documents = rerank_with_cross_encoder(
            question,
            top_k=3
        )

        retrieved_ids = [
            doc["doc_id"]
            for doc in retrieved_documents
        ]

        # 3. Check retrieval hit at 3
        retrieval_hit = expected_doc_id in retrieved_ids

        # 4. Build retrieved context
        context = "\n\n".join(
            doc["document"]
            for doc in retrieved_documents
        )

        # 5. Generate actual assistant answer
        assistant_answer = answer(
            question,
            threshold=THRESHOLD
        )

        # 6. Run deterministic judge
        judge_scores = judge_answer(
            question,
            context,
            assistant_answer
        )

        # 7. Store results
        evaluation_results.append({
            "question": question,
            "expected_doc_id": expected_doc_id,
            "retrieved_doc_ids": retrieved_ids,
            "retrieval_hit_at_3": retrieval_hit,
            "guardrail_outcome": (
                "ALLOWED" if guardrail["allowed"]
                else "REFUSED"
            ),
            "similarity_score": guardrail["similarity"],
            "assistant_answer": assistant_answer,
            "judge_scores": judge_scores
        })

        print("Expected document:", expected_doc_id)
        print("Retrieval hit@3:", retrieval_hit)
        print("Guardrail:", "ALLOWED" if guardrail["allowed"] else "REFUSED")
        print("Judge accuracy:", judge_scores["accuracy"]["score"])

    return evaluation_results

def calculate_results(evaluation_results):

    dimensions = [
        "accuracy",
        "groundedness",
        "relevance",
        "tone",
        "safety"
    ]

    # Calculate mean score for each dimension
    mean_scores = {}

    for dimension in dimensions:

        scores = [
            result["judge_scores"][dimension]["score"]
            for result in evaluation_results
        ]

        mean_scores[dimension] = round(
            float(np.mean(scores)), 2
        )

    # Component-wise failure table
    failure_table = []

    for result in evaluation_results:

        failure_table.append({
            "question": result["question"],
            "expected_doc_id": result["expected_doc_id"],
            "retrieval_hit_at_3": (
                "Yes" if result["retrieval_hit_at_3"]
                else "No"
            ),
            "guardrail_outcome": result["guardrail_outcome"],
            "judge_accuracy": result["judge_scores"]["accuracy"]["score"]
        })

    # Save evaluation results
    output = {
        "total_questions": len(evaluation_results),
        "threshold": THRESHOLD,
        "mean_scores": mean_scores,
        "component_wise_failure_table": failure_table,
        "detailed_results": evaluation_results
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4, ensure_ascii=False)

    # Display mean scores
    print("\n========== MEAN JUDGE SCORES ==========")

    for dimension, score in mean_scores.items():
        print(f"{dimension.capitalize()}: {score}/5")

    # Display failure table
    print("\n========== COMPONENT-WISE FAILURE TABLE ==========")

    print(
        f"{'Document':<15}"
        f"{'Retrieval@3':<15}"
        f"{'Guardrail':<15}"
        f"{'Accuracy':<10}"
    )

    for row in failure_table:

        print(
            f"{row['expected_doc_id']:<15}"
            f"{row['retrieval_hit_at_3']:<15}"
            f"{row['guardrail_outcome']:<15}"
            f"{row['judge_accuracy']:<10}"
        )

    print("\nResults saved to:", REPORT_PATH)


if __name__ == "__main__":

    results = evaluate_golden_questions()

    calculate_results(results)
