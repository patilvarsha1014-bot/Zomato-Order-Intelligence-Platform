from pathlib import Path
import sys

# Allow importing from the app folder
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.ticket_triage import classify_ticket

# Load zero-shot prompt
prompt_path = PROJECT_ROOT / "prompts" / "triage_few_shot.txt"
prompt = prompt_path.read_text(encoding="utf-8")

# Test ticket
ticket = "My order arrived very late."

# Classify the ticket
result = classify_ticket(ticket, prompt)

print("\nTEST RESULT")
print("Ticket:", ticket)
print("Predicted category:", result)

if result is None:
    print("Status: Invalid model output")
else:
    print("Status: Valid classification")
