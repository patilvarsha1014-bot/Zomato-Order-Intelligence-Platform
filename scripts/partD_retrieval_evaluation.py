import json
import re
import numpy as np
import chromadb

from pathlib import Path
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi

# Project paths
ROOT = Path(__file__).resolve().parents[1]

GOLDEN_PATH = ROOT / "data" / "golden_set.json"
CHROMA_PATH = ROOT / "models" / "partD_chroma"

# Load the 16 golden questions
with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
    golden_questions = json.load(f)

assert len(golden_questions) == 16

print("Golden questions loaded:", len(golden_questions))

# Connect to the persisted ChromaDB collection
client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

collection = client.get_collection(
    name="zomato_policy_index"
)

print("ChromaDB collection loaded:", collection.name)
print("Collection count:", collection.count())

assert collection.count() == 18

# Load the same embedding model used during indexing
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

model = SentenceTransformer(EMBEDDING_MODEL)

CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL)

print("Cross-encoder loaded successfully.")

print("Embedding model loaded:", EMBEDDING_MODEL)

# Dense retrieval using ChromaDB cosine distance
def dense_retrieval(question, top_k=10):

    query_embedding = model.encode(
        [question],
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=top_k
    )

    ranked_documents = []

    for doc_id, document, distance in zip(
        results["ids"][0],
        results["documents"][0],
        results["distances"][0]
    ):
        similarity = 1 - distance

        ranked_documents.append({
            "doc_id": doc_id,
            "document": document,
            "score": similarity
        })

    return ranked_documents

# Load policy documents for BM25
HELP_CENTER_PATH = ROOT / "data" / "help_center.json"

with open(HELP_CENTER_PATH, "r", encoding="utf-8") as f:
    policy_documents = json.load(f)

# Include policy IDs in every indexed document
indexed_documents = [
    f"{doc['doc_id']}: {doc['text']}"
    for doc in policy_documents
]

document_ids = [
    doc["doc_id"]
    for doc in policy_documents
]

# Tokenise using letters and digits only
def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


# Prepare BM25 corpus
tokenized_corpus = [
    tokenize(document)
    for document in indexed_documents
]

print("\nBM25 corpus prepared.")
print("Number of documents:", len(indexed_documents))
print("Example tokens:", tokenize(indexed_documents[15]))

# Initialise BM25 keyword retrieval
bm25 = BM25Okapi(tokenized_corpus)

print("BM25 model initialised successfully.")

# BM25 keyword retrieval
def bm25_retrieval(question, top_k=10):

    query_tokens = tokenize(question)

    scores = bm25.get_scores(query_tokens)

    # Keep only documents with positive BM25 scores
    positive_indices = [
        i for i, score in enumerate(scores)
        if score > 0
    ]

    # Sort by descending BM25 score
    ranked_indices = sorted(
        positive_indices,
        key=lambda i: scores[i],
        reverse=True
    )[:top_k]

    ranked_documents = []

    for i in ranked_indices:
        ranked_documents.append({
            "doc_id": document_ids[i],
            "document": indexed_documents[i],
            "score": float(scores[i])
        })

    return ranked_documents

# Test both retrieval methods
test_question = golden_questions[0]["question"]

print("\nTest question:")
print(test_question)

print("\nDense retrieval results:")
for result in dense_retrieval(test_question, top_k=5):
    print(result["doc_id"], round(result["score"], 4))

print("\nBM25 retrieval results:")
for result in bm25_retrieval(test_question, top_k=5):
    print(result["doc_id"], round(result["score"], 4))

    def hybrid_retrieval(question, top_k=10, rrf_k=60):

        dense_results = dense_retrieval(question, top_k=10)
        bm25_results = bm25_retrieval(question, top_k=10)

        rrf_scores = {}
        document_lookup = {}

        # Add Dense Retrieval rankings
        for rank, result in enumerate(dense_results, start=1):
            doc_id = result["doc_id"]

            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + (
                1 / (rrf_k + rank)
            )

            document_lookup[doc_id] = result["document"]

        # Add BM25 rankings
        for rank, result in enumerate(bm25_results, start=1):
            doc_id = result["doc_id"]

            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + (
                1 / (rrf_k + rank)
            )

            document_lookup[doc_id] = result["document"]

        # Sort documents by combined RRF score
        ranked_documents = sorted(
            rrf_scores.items(),
            key=lambda item: item[1],
            reverse=True
        )

        return [
            {
                "doc_id": doc_id,
                "document": document_lookup[doc_id],
                "score": score
            }
            for doc_id, score in ranked_documents[:top_k]
        ]

print("\nHybrid Retrieval (RRF) results:")

for result in hybrid_retrieval(test_question, top_k=10):
        print(
            result["doc_id"],
            round(result["score"], 6)
        )

def rerank_with_cross_encoder(question, top_k=10):

    # Get top 10 documents from hybrid retrieval
    hybrid_results = hybrid_retrieval(question, top_k=10)

    # Create question-document pairs
    pairs = [
        (question, result["document"])
        for result in hybrid_results
    ]

    # Calculate relevance scores
    scores = cross_encoder.predict(pairs)

    # Attach cross-encoder scores
    reranked_results = []

    for result, score in zip(hybrid_results, scores):
        reranked_results.append({
            "doc_id": result["doc_id"],
            "document": result["document"],
            "score": float(score)
        })

    # Sort by cross-encoder relevance score
    reranked_results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return reranked_results[:top_k]

print("\nCross-Encoder Reranking results:")

for result in rerank_with_cross_encoder(test_question, top_k=10):
    print(
        result["doc_id"],
        round(result["score"], 4)
    )

# Evaluate all 16 golden questions

print("\n========== RETRIEVAL EVALUATION ==========")

evaluation_results = []

for item in golden_questions:

    question = item["question"]
    expected_doc_id = item["expected_doc_id"]

    # Run all four retrieval methods
    dense_results = dense_retrieval(question, top_k=10)
    bm25_results = bm25_retrieval(question, top_k=10)
    hybrid_results = hybrid_retrieval(question, top_k=10)
    reranked_results = rerank_with_cross_encoder(question, top_k=10)

    # Find the rank of the expected document
    def find_rank(results, expected_id):
        for rank, result in enumerate(results, start=1):
            if result["doc_id"] == expected_id:
                return rank
        return "miss"

    dense_rank = find_rank(dense_results, expected_doc_id)
    bm25_rank = find_rank(bm25_results, expected_doc_id)
    hybrid_rank = find_rank(hybrid_results, expected_doc_id)
    reranked_rank = find_rank(reranked_results, expected_doc_id)

    evaluation_results.append({
        "question": question,
        "expected_doc_id": expected_doc_id,
        "dense": dense_rank,
        "bm25": bm25_rank,
        "hybrid": hybrid_rank,
        "reranked": reranked_rank
    })

    print(
        f"\nExpected: {expected_doc_id} | "
        f"Dense: {dense_rank} | "
        f"BM25: {bm25_rank} | "
        f"Hybrid: {hybrid_rank} | "
        f"Reranked: {reranked_rank}"
    )

print("\nEvaluation completed.")
print("Total questions evaluated:", len(evaluation_results))

# Calculate Hit Rate@3 and MRR

print("\n========== RETRIEVAL METRICS ==========")

retrievers = ["dense", "bm25", "hybrid", "reranked"]

for retriever in retrievers:

    ranks = [
        result[retriever]
        for result in evaluation_results
    ]

    hit_rate_at_3 = sum(
        1 for rank in ranks
        if isinstance(rank, int) and rank <= 3
    ) / len(ranks)

    mrr = sum(
        1 / rank if isinstance(rank, int) else 0
        for rank in ranks
    ) / len(ranks)

    print(
        f"{retriever.upper()} | "
        f"Hit Rate@3: {hit_rate_at_3:.4f} | "
        f"MRR: {mrr:.4f}"
    )
