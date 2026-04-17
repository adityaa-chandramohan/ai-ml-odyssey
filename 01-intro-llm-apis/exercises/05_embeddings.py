"""
Exercise 05 — Embeddings & Semantic Similarity
================================================
Roadmap step: Pre-trained Models > Embeddings

Run:
    python 05_embeddings.py
"""

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

QUERY = "I love playing with my dog in the park."

SENTENCES = [
    "My puppy enjoys fetch and outdoor activities.",
    "Dogs are loyal and affectionate companions.",
    "Cats are independent and enjoy lounging.",
    "The weather today is sunny and warm.",
    "I enjoy cooking pasta with fresh tomatoes.",
    "Animals need exercise and social interaction.",
    "Playing sports outside is great for your health.",
]


def get_embedding(text: str) -> list[float]:
    resp = client.embeddings.create(model="text-embedding-3-small", input=text)
    return resp.data[0].embedding


def cosine_similarity(a: list[float], b: list[float]) -> float:
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def inspect_embedding():
    vec = get_embedding("The cat sat on the mat.")
    print("=== Embedding ===")
    print(f"  Dimensions:     {len(vec)}")
    print(f"  First 5 values: {[round(v, 4) for v in vec[:5]]}")

    v1 = get_embedding("Hello world")
    v2 = get_embedding("Hello world")
    print(f"  Same text similarity: {cosine_similarity(v1, v2):.4f}  (should be 1.0)")


def rank_by_similarity():
    print(f"\n=== Similarity to: {QUERY!r} ===")
    q_vec = get_embedding(QUERY)
    scored = [(cosine_similarity(q_vec, get_embedding(s)), s) for s in SENTENCES]
    scored.sort(reverse=True)
    for rank, (score, sent) in enumerate(scored, 1):
        print(f"  {rank}. [{score:.4f}]  {sent}")


def semantic_search(query: str, documents: list[str], top_k: int = 3) -> list[tuple[str, float]]:
    q_vec = get_embedding(query)
    scored = [(cosine_similarity(q_vec, get_embedding(doc)), doc) for doc in documents]
    scored.sort(reverse=True)
    return [(doc, score) for score, doc in scored[:top_k]]


def demo_semantic_search():
    extra_docs = SENTENCES + [
        "Swimming laps is my favourite form of exercise.",
        "My golden retriever loves to run in open fields.",
    ]
    print(f"\n=== Semantic search — top 3 ===")
    for doc, score in semantic_search(QUERY, extra_docs):
        print(f"  [{score:.4f}]  {doc}")


if __name__ == "__main__":
    inspect_embedding()
    rank_by_similarity()
    demo_semantic_search()
