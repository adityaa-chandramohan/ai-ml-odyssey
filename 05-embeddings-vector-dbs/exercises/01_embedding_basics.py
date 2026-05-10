"""
Exercise 01 — Embedding Basics
================================
Roadmap step: Embeddings & Vector DBs > Embeddings Basics

Explores the structure of embeddings and cosine similarity.

Run:
    python 01_embedding_basics.py
"""

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

MODEL = "text-embedding-3-small"


def embed(text: str) -> np.ndarray:
    resp = client.embeddings.create(model=MODEL, input=text)
    return np.array(resp.data[0].embedding)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def inspect_embedding():
    vec = embed("Hello world")
    print("=== Embedding Structure ===")
    print(f"  Model:         {MODEL}")
    print(f"  Dimensions:    {len(vec)}")
    print(f"  dtype:         {vec.dtype}")
    print(f"  Value range:   [{vec.min():.4f}, {vec.max():.4f}]")
    print(f"  L2 norm:       {np.linalg.norm(vec):.4f}")
    print(f"  First 5 vals:  {vec[:5].round(4).tolist()}")

    v2 = embed("Hello world")
    print(f"\n  Same text, same vector:  sim={cosine_similarity(vec, v2):.6f}  (should be 1.0)")


def similarity_spectrum():
    anchor = "I enjoy playing chess."
    comparisons = [
        ("I love chess and board games.",              "very similar"),
        ("Checkmate — the final move in chess.",       "related topic"),
        ("I prefer outdoor sports like football.",     "loosely related"),
        ("The economy grew by 3% last quarter.",       "unrelated"),
        ("I hate board games, they bore me.",          "opposite sentiment"),
    ]

    print(f"\n\n=== Similarity Spectrum ===")
    print(f"  Anchor: {anchor!r}\n")
    print(f"  {'Score':>7}  {'Category':<22}  Text")
    print("  " + "-" * 80)

    anchor_vec = embed(anchor)
    for text, category in comparisons:
        sim = cosine_similarity(anchor_vec, embed(text))
        bar = "█" * int(sim * 20)
        print(f"  {sim:>7.4f}  {category:<22}  {text}")


def analogy_demo():
    print("\n\n=== Embedding Arithmetic: Word Analogies ===")
    print("  king - man + woman ≈ queen?\n")

    king   = embed("king")
    man    = embed("man")
    woman  = embed("woman")
    queen  = embed("queen")
    result = king - man + woman

    candidates = {
        "queen":    queen,
        "princess": embed("princess"),
        "lady":     embed("lady"),
        "king":     king,
        "monarch":  embed("monarch"),
    }

    print("  Similarity of (king − man + woman) to:")
    for word, vec in sorted(candidates.items(), key=lambda x: cosine_similarity(result, x[1]), reverse=True):
        sim = cosine_similarity(result, vec)
        print(f"    {word:<12}  {sim:.4f}")


def batch_embed_demo():
    print("\n\n=== Batch Embedding (single API call) ===")
    texts = [
        "Python is a versatile programming language.",
        "Machine learning requires large datasets.",
        "Transformers revolutionised NLP in 2017.",
        "Docker containers isolate application environments.",
        "SQL is the standard language for relational databases.",
    ]

    resp = client.embeddings.create(model=MODEL, input=texts)
    vecs = [np.array(d.embedding) for d in resp.data]

    print(f"  Embedded {len(vecs)} texts in one API call.")
    print(f"  Usage: {resp.usage.total_tokens} tokens\n")

    print("  Pairwise similarity matrix:")
    header = "              " + "  ".join(f"  [{i+1}]" for i in range(len(texts)))
    print(f"  {header}")
    for i, (ti, vi) in enumerate(zip(texts, vecs)):
        row = f"  [{i+1}] {ti[:20]!r:<25}"
        for j, vj in enumerate(vecs):
            sim = cosine_similarity(vi, vj)
            row += f"  {sim:.2f}"
        print(row)


if __name__ == "__main__":
    inspect_embedding()
    similarity_spectrum()
    analogy_demo()
    batch_embed_demo()
