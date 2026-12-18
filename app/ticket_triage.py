import json
import torch

from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM


# Project configuration
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

ALLOWED_CATEGORIES = {
    "wrong_item",
    "payment_failure",
    "refund",
    "account",
    "delivery_delay",
    "food_quality"
}

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Load the model only once
print("Loading ticket classification model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float32
)

model.eval()

print("Ticket classification model loaded!")


def classify_ticket(text, prompt):
    """
    Classifies one customer support ticket.

    Returns:
        category: Valid category string, or None if output is invalid.
    """

    # Insert the customer ticket into the prompt
    final_prompt = prompt.replace("{ticket_text}", str(text))

    messages = [
        {
            "role": "user",
            "content": final_prompt
        }
    ]

    # Prepare model input
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    )

    # Generate response using deterministic greedy decoding
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=50,
            do_sample=False
        )

    # Extract only newly generated tokens
    generated_tokens = outputs[0][inputs["input_ids"].shape[-1]:]

    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    ).strip()

    # Parse and validate JSON
    try:
        # Handle optional Markdown code fences
        if response.startswith("```"):
            response = response.replace("```json", "")
            response = response.replace("```", "").strip()

        # Extract JSON object
        start = response.find("{")
        end = response.rfind("}")

        if start == -1 or end == -1:
            return None

        result = json.loads(response[start:end + 1])

        # Ensure exactly one key is present
        if set(result.keys()) != {"category"}:
            return None

        category = result["category"]

        # Validate category
        if category not in ALLOWED_CATEGORIES:
            return None

        return category

    except (json.JSONDecodeError, TypeError, AttributeError):
        return None
