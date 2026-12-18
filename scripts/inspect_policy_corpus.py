import json
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Project directory
ROOT = Path(__file__).resolve().parents[1]

# Load help centre policies
file_path = ROOT / "data" / "help_center.json"

with open(file_path, "r", encoding="utf-8") as f:
    documents = json.load(f)

# Basic document information
print("Total policy documents:", len(documents))

# Calculate document lengths
policy_lengths = []
indexed_lengths = []

categories = set()

for doc in documents:
    doc_id = doc["doc_id"]
    policy_text = doc["text"]

    # Extract category (two letters after ZPOL-)
    category = doc_id.split("-")[1]
    categories.add(category)

    # Required indexed format
    indexed_text = f"{doc_id}: {policy_text}"

    policy_lengths.append(len(policy_text))
    indexed_lengths.append(len(indexed_text))

# Display results
print("Categories:", sorted(categories))

print("Longest policy text:",
      max(policy_lengths), "characters")

print("Longest indexed text:",
      max(indexed_lengths), "characters")

print("\nFirst three indexed documents:")

for doc in documents[:3]:
   print(f'{doc["doc_id"]}: {doc["text"]}')

# Verify recursive character splitting
splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=0
)

policy_chunks = [
    splitter.split_text(doc["text"])
    for doc in documents
]

indexed_documents = [
    f'{doc["doc_id"]}: {doc["text"]}'
    for doc in documents
]

indexed_chunks = [
    splitter.split_text(text)
    for text in indexed_documents
]

print("\nChunking verification:")
print("Policy text chunks:", len(policy_chunks))
print("Indexed text chunks:", len(indexed_chunks))

assert len(policy_chunks) == 18
assert len(indexed_chunks) == 18

assert all(len(chunks) == 1 for chunks in policy_chunks)
assert all(len(chunks) == 1 for chunks in indexed_chunks)

print("Chunking assertions passed!")
