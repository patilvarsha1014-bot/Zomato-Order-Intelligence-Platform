import pandas as pd
from pathlib import Path

# 1. Locate the project folder
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 2. Load the tickets dataset
tickets_path = PROJECT_ROOT / "data" / "tickets.csv"
tickets = pd.read_csv(tickets_path)

# 3. Define the six allowed categories
categories = [
    "wrong_item",
    "payment_failure",
    "refund",
    "account",
    "delivery_delay",
    "food_quality"
]

# 4. Create the exact evaluation sample
evaluation_sample = tickets.sample(100, random_state=42)

# 5. Store evaluation ticket texts
evaluation_texts = set(evaluation_sample["text"].astype(str))

# 6. Find unused examples for each category
print("\nFEW-SHOT EXAMPLE CANDIDATES\n")

selected_examples = []

for category in categories:

    category_tickets = tickets[tickets["category"] == category]

    unique_texts = category_tickets["text"].dropna().astype(str).unique()

    unused_texts = [
        text for text in unique_texts
        if text not in evaluation_texts
    ]

    assert len(unused_texts) >= 11, (
    f"Expected at least 11 unused texts for {category}, "
    f"but found {len(unused_texts)}"
    )

    print(f"Available unused texts: {len(unused_texts)}")

    example = unused_texts[0]

    selected_examples.append({
        "category": category,
        "text": example
    })

    print(f"Category: {category}")
    print(f"Example: {example}")
    print("-" * 60)

# 7. Final text-disjointness verification
for example in selected_examples:
    assert example["text"] not in evaluation_texts

print("\nSUCCESS: All six examples are absent from the evaluation sample.")
