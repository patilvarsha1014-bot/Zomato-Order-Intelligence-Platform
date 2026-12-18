import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder

from rank_bm25 import BM25Okapi
import re

# Project root directory
ROOT = Path(__file__).resolve().parents[1]

# Data paths
HELP_CENTER_PATH = ROOT / "data" / "help_center.json"
GOLDEN_PATH = ROOT / "data" / "golden_set.json"
OOS_PATH = ROOT / "data" / "oos_questions.json"

# Prompt path
PROMPT_PATH = ROOT / "prompts" / "rag_answer.txt"

# ChromaDB persistent storage
CHROMA_PATH = ROOT / "models" / "partD_chroma"

# Retrieval models
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Load policy documents
with open(HELP_CENTER_PATH, "r", encoding="utf-8") as f:
    policy_documents = json.load(f)

# Load ChromaDB collection
client = chromadb.PersistentClient(path=str(CHROMA_PATH))

collection = client.get_collection(
    name="zomato_policy_index"
)

assert collection.count() == 18

# Load embedding model
embedding_model = SentenceTransformer(EMBEDDING_MODEL)

# Load cross-encoder
cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL)

print("RAG models and policy index loaded successfully.")

# Build BM25 index using indexed policy strings

indexed_documents = [
    f"{doc['doc_id']}: {doc['text']}"
    for doc in policy_documents
]

document_ids = [
    doc["doc_id"]
    for doc in policy_documents
]

def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


tokenized_corpus = [
    tokenize(document)
    for document in indexed_documents
]

bm25 = BM25Okapi(tokenized_corpus)

print("BM25 index loaded successfully.")

def bm25_retrieval(question, top_k=10):

    query_tokens = tokenize(question)

    scores = bm25.get_scores(query_tokens)

    positive_indices = [
        i for i, score in enumerate(scores)
        if score > 0
    ]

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

def hybrid_retrieval(question, top_k=10, rrf_k=60):

    dense_results = dense_retrieval(question, top_k=10)
    bm25_results = bm25_retrieval(question, top_k=10)

    rrf_scores = {}
    document_lookup = {}

    # Dense rankings
    for rank, result in enumerate(dense_results, start=1):
        doc_id = result["doc_id"]

        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + (
            1 / (rrf_k + rank)
        )

        document_lookup[doc_id] = result["document"]

    # BM25 rankings
    for rank, result in enumerate(bm25_results, start=1):
        doc_id = result["doc_id"]

        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + (
            1 / (rrf_k + rank)
        )

        document_lookup[doc_id] = result["document"]

    # Sort by RRF score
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

def dense_retrieval(question, top_k=10):

    query_embedding = embedding_model.encode(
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
        ranked_documents.append({
            "doc_id": doc_id,
            "document": document,
            "score": 1 - distance
        })

    return ranked_documents

def rerank_with_cross_encoder(question, top_k=10):

    # Get top 10 documents from Hybrid RRF
    hybrid_candidates = hybrid_retrieval(question, top_k=10)

    # Create question-document pairs
    pairs = [
        (question, result["document"])
        for result in hybrid_candidates
    ]

    # Calculate Cross-Encoder relevance scores
    scores = cross_encoder.predict(pairs)

    reranked_results = []

    for result, score in zip(hybrid_candidates, scores):
        reranked_results.append({
            "doc_id": result["doc_id"],
            "document": result["document"],
            "score": float(score)
        })

    # Sort by Cross-Encoder score
    reranked_results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return reranked_results[:top_k]

def check_similarity_threshold(question, threshold):

    results = dense_retrieval(question, top_k=1)

    top_similarity = results[0]["score"]

    if top_similarity < threshold:
        return {
            "allowed": False,
            "similarity": top_similarity,
            "message": "I don't have information about that. Please contact support."
        }

    return {
        "allowed": True,
        "similarity": top_similarity,
        "message": None
    }

def answer(question, threshold=0.25):

    # 1. Similarity guardrail
    guardrail = check_similarity_threshold(question, threshold)

    if not guardrail["allowed"]:
        return guardrail["message"]

    # 2. Retrieve using Hybrid RRF + Cross-Encoder
    retrieved_documents = rerank_with_cross_encoder(
        question,
        top_k=3
    )

    if not retrieved_documents:
        return "I don't know."

    # 3. Load RAG prompt
    with open(PROMPT_PATH, "r", encoding="utf-8") as f:
        prompt_template = f.read()

    # 4. Build context
    context = "\n\n".join(
        result["document"]
        for result in retrieved_documents
    )

    prompt = prompt_template.format(
        context=context,
        question=question
    )

    # 5. Deterministic grounded stub
    question_tokens = set(tokenize(question))

    best_document = retrieved_documents[0]["document"]

    policy_text = best_document.split(": ", 1)[-1]

    policy_tokens = set(tokenize(policy_text))

    common_tokens = question_tokens.intersection(policy_tokens)

    if len(common_tokens) == 0:
        return "I don't know."

    return (
        "According to the retrieved policy: "
        + policy_text
    )

if __name__ == "__main__":

    test_questions = [
        "How long until my cancelled order's money comes back?",
        "Can I pay cash for a 4500 rupee party order?",
        "What is the capital of France?"
    ]

    for question in test_questions:
        print("\nQuestion:", question)
        print("Answer:", answer(question))
