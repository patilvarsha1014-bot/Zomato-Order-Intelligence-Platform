import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
import chromadb

# Project directory
ROOT = Path(__file__).resolve().parents[1]

# Input and storage paths
HELP_CENTER_PATH = ROOT / "data" / "help_center.json"
CHROMA_PATH = ROOT / "models" / "partD_chroma"

# Embedding model
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Load policy documents
with open(HELP_CENTER_PATH, "r", encoding="utf-8") as f:
    documents = json.load(f)

print("Total policy documents:", len(documents))

# Load sentence embedding model
model = SentenceTransformer(EMBEDDING_MODEL)

print("Embedding model loaded:", EMBEDDING_MODEL)

# Build indexed documents
indexed_documents = [
    f'{doc["doc_id"]}: {doc["text"]}'
    for doc in documents
]

# Extract document IDs
document_ids = [
    doc["doc_id"]
    for doc in documents
]

# Extract policy categories (two letters after ZPOL-)
categories = [
    doc["doc_id"].split("-")[1]
    for doc in documents
]

print("\nIndexed document example:")
print(indexed_documents[0])

print("\nDocument IDs:", len(document_ids))
print("Category metadata:", sorted(set(categories)))

# Generate normalised document embeddings
embeddings = model.encode(
    indexed_documents,
    normalize_embeddings=True,
    convert_to_numpy=True
)

print("\nEmbedding verification:")
print("Embedding shape:", embeddings.shape)

# Verify embedding dimension
dimension = model.get_sentence_embedding_dimension()

assert dimension == 384
assert embeddings.shape == (len(documents), 384)

print("Embedding dimension:", dimension)

# Verify unit length of every embedding
norms = np.linalg.norm(embeddings, axis=1)

assert np.allclose(norms, 1.0, atol=1e-6)

print("All embeddings have unit length.")
print("Maximum norm deviation:", np.max(np.abs(norms - 1.0)))

# Create persistent ChromaDB client
client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

# Create or reset the collection using cosine distance
collection_name = "zomato_policy_index"

try:
    client.delete_collection(name=collection_name)
    print("\nExisting collection deleted.")
except Exception:
    pass

collection = client.create_collection(
    name=collection_name,
    configuration={
        "hnsw": {
            "space": "cosine"
        }
    }
)

print("ChromaDB collection created:", collection_name)
print("Distance metric: cosine")

# Store documents, embeddings and category metadata
collection.add(
    ids=document_ids,
    documents=indexed_documents,
    embeddings=embeddings.tolist(),
    metadatas=[
        {"category": category}
        for category in categories
    ]
)

print("\nDocuments added to ChromaDB.")
print("Collection document count:", collection.count())

# Verify collection count
assert collection.count() == 18

# Metadata-filtered query: refund policies only
query = "What is the refund policy for cancelled orders?"

query_embedding = model.encode(
    [query],
    normalize_embeddings=True,
    convert_to_numpy=True
)

results = collection.query(
    query_embeddings=query_embedding.tolist(),
    n_results=5,
    where={"category": "RF"}
)

print("\nRefund policy filtered query:")
print("Query:", query)

for doc_id, document, distance in zip(
    results["ids"][0],
    results["documents"][0],
    results["distances"][0]
):
    similarity = 1 - distance

    print("\nDocument ID:", doc_id)
    print("Document:", document)
    print("Cosine distance:", round(distance, 6))
    print("Cosine similarity:", round(similarity, 6))

print("\nAll indexing checks completed successfully!")
