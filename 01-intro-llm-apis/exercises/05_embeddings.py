"""
Exercise 05 — Embeddings & Semantic Similarity
================================================
Roadmap step: Pre-trained Models > Embeddings

Goal: generate text embeddings, compute cosine similarity, and use
similarity to find the most semantically related sentence from a list.
This is the foundation of semantic search and RAG.

Run:
    python 05_embeddings.py
"""

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()


def get_embedding(text: str) -> list[float]:
    """Return the embedding vector for a string."""
    resp = client.embeddings.create(
        model="text-embedding-3-small",
        input=text,
    )
    return resp.data[0].embedding


# ------------------------------------------------------------------
# TODO 1: Get the embedding for "The cat sat on the mat."
#   Print:
#   - The length of the vector (dimensions)
#   - The first 5 values (to see what a vector looks like)
# ------------------------------------------------------------------


# ------------------------------------------------------------------
# TODO 2: Implement cosine_similarity(a, b).
#   Formula: dot(a, b) / (norm(a) * norm(b))
#   Returns a value between -1 and 1. Higher = more similar.
# ------------------------------------------------------------------
def cosine_similarity(a: list[float], b: list[float]) -> float:
    pass  # TODO


# ------------------------------------------------------------------
# TODO 3: Semantic similarity experiment.
#   Get embeddings for all sentences below.
#   Compute cosine similarity between the QUERY and every other sentence.
#   Print results sorted from most to least similar.
#
#   Expected: sentences about dogs/pets should score higher than
#             sentences about food or weather.
# ------------------------------------------------------------------
QUERY = "I love playing with my dog in the park."

SENTENCES = [
    "My puppy enjoys fetch and outdoor activities.",     # very similar
    "Dogs are loyal and affectionate companions.",       # similar
    "Cats are independent and enjoy lounging.",          # somewhat related (pets)
    "The weather today is sunny and warm.",              # unrelated
    "I enjoy cooking pasta with fresh tomatoes.",        # unrelated
    "Animals need exercise and social interaction.",     # moderately related
    "Playing sports outside is great for your health.", # some overlap
]


# ------------------------------------------------------------------
# TODO 4: Semantic search function.
#   Write find_most_similar(query, documents) that:
#   - Embeds the query and all documents
#   - Returns the top-3 most similar documents with their scores
# ------------------------------------------------------------------
def find_most_similar(query: str, documents: list[str], top_k: int = 3) -> list[tuple[str, float]]:
    pass  # TODO


# ==================================================================
# SOLUTION
# ==================================================================
def solution():
    # Part 1 — inspect an embedding
    vec = get_embedding("The cat sat on the mat.")
    print("=== Embedding ===")
    print(f"  Dimensions: {len(vec)}")
    print(f"  First 5 values: {[round(v, 4) for v in vec[:5]]}")

    # Part 2 — cosine similarity (inline for solution)
    def _cosine(a, b):
        a, b = np.array(a), np.array(b)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    # Quick sanity check — identical text should score 1.0
    v1 = get_embedding("Hello world")
    v2 = get_embedding("Hello world")
    print(f"\n  Same text similarity: {_cosine(v1, v2):.4f}  (should be 1.0)")

    # Part 3 — similarity ranking
    print(f"\n=== Similarity to query: {QUERY!r} ===")
    q_vec = get_embedding(QUERY)
    scored = []
    for sent in SENTENCES:
        s_vec = get_embedding(sent)
        score = _cosine(q_vec, s_vec)
        scored.append((score, sent))
    scored.sort(reverse=True)
    for rank, (score, sent) in enumerate(scored, 1):
        print(f"  {rank}. [{score:.4f}]  {sent}")

    # Part 4 — semantic search
    print(f"\n=== Semantic search: top 3 for query ===")
    all_docs = SENTENCES + [
        "Swimming laps is my favourite form of exercise.",
        "My golden retriever loves to run in open fields.",
    ]
    q_vec2 = get_embedding(QUERY)
    results = []
    for doc in all_docs:
        d_vec = get_embedding(doc)
        results.append((_cosine(q_vec2, d_vec), doc))
    results.sort(reverse=True)
    for score, doc in results[:3]:
        print(f"  [{score:.4f}]  {doc}")


# solution()  # uncomment to run
