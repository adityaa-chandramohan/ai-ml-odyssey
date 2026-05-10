"""
Exercise 02 — In-Memory Semantic Search
=========================================
Roadmap step: Embeddings & Vector DBs > Semantic Search

Builds a simple semantic search index using numpy.
No external vector DB required.

Run:
    python 02_semantic_search.py
"""

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

MODEL = "text-embedding-3-small"

DOCUMENTS = [
    "Python is a high-level programming language known for its readability.",
    "JavaScript is the primary language for web front-end development.",
    "Rust is a systems programming language focused on safety and performance.",
    "Go was designed by Google for building scalable network services.",
    "SQL is used to manage and query relational databases.",
    "Docker containers package applications with their dependencies.",
    "Kubernetes orchestrates containerised applications at scale.",
    "Git is a distributed version control system for tracking code changes.",
    "Redis is an in-memory data store used for caching and message queuing.",
    "PostgreSQL is a powerful open-source relational database.",
    "Machine learning models learn patterns from training data.",
    "Neural networks are inspired by biological neurons in the brain.",
    "Transformers use self-attention mechanisms to process sequences.",
    "Fine-tuning adapts a pre-trained model to a specific downstream task.",
    "RAG combines retrieval and generation for knowledge-grounded responses.",
    "Embeddings represent text as dense numerical vectors.",
    "Cosine similarity measures the angle between two vectors.",
    "Vector databases index embeddings for fast approximate nearest-neighbour search.",
]


class InMemoryVectorStore:
    def __init__(self):
        self.documents: list[str] = []
        self.embeddings: np.ndarray | None = None

    def add(self, documents: list[str]):
        self.documents = documents
        resp = client.embeddings.create(model=MODEL, input=documents)
        self.embeddings = np.array([d.embedding for d in resp.data])
        print(f"  Indexed {len(documents)} documents  ({resp.usage.total_tokens} tokens)")

    def search(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        resp = client.embeddings.create(model=MODEL, input=query)
        q_vec = np.array(resp.data[0].embedding)

        norms = np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(q_vec)
        scores = self.embeddings @ q_vec / norms

        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(self.documents[i], float(scores[i])) for i in top_indices]

    def search_many(self, queries: list[str], top_k: int = 3) -> dict[str, list[tuple[str, float]]]:
        resp = client.embeddings.create(model=MODEL, input=queries)
        q_matrix = np.array([d.embedding for d in resp.data])

        norms_docs    = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        norms_queries = np.linalg.norm(q_matrix, axis=1, keepdims=True)
        scores_matrix = (q_matrix @ self.embeddings.T) / (norms_queries * norms_docs.T)

        results = {}
        for i, query in enumerate(queries):
            top_indices = np.argsort(scores_matrix[i])[::-1][:top_k]
            results[query] = [(self.documents[j], float(scores_matrix[i][j])) for j in top_indices]
        return results


def demo_basic_search(store: InMemoryVectorStore):
    queries = [
        "how do containers work?",
        "what language should I use for data science?",
        "explain how transformers work",
        "tools for managing databases",
    ]

    print("\n=== Basic Semantic Search ===\n")
    for query in queries:
        results = store.search(query, top_k=3)
        print(f"  Query: {query!r}")
        for doc, score in results:
            print(f"    [{score:.4f}]  {doc}")
        print()


def demo_batch_search(store: InMemoryVectorStore):
    queries = [
        "similarity between vectors",
        "container orchestration",
        "in-memory databases",
    ]

    print("=== Batch Search (one API call for all queries) ===\n")
    results = store.search_many(queries, top_k=2)
    for query, hits in results.items():
        print(f"  Query: {query!r}")
        for doc, score in hits:
            print(f"    [{score:.4f}]  {doc}")
        print()


def demo_keyword_vs_semantic():
    print("=== Keyword vs Semantic Search ===\n")
    query = "fast in-memory store"

    def keyword_search(query: str, docs: list[str], top_k: int = 3) -> list[tuple[str, int]]:
        terms = query.lower().split()
        scored = [(doc, sum(1 for t in terms if t in doc.lower())) for doc in docs]
        return sorted(scored, key=lambda x: x[1], reverse=True)[:top_k]

    store = InMemoryVectorStore()
    store.add(DOCUMENTS)

    kw_results  = keyword_search(query, DOCUMENTS)
    sem_results = store.search(query, top_k=3)

    print(f"  Query: {query!r}\n")
    print("  Keyword search (term overlap count):")
    for doc, count in kw_results:
        print(f"    [matches={count}]  {doc}")

    print("\n  Semantic search (cosine similarity):")
    for doc, score in sem_results:
        print(f"    [{score:.4f}]  {doc}")


if __name__ == "__main__":
    print("Building vector index...")
    store = InMemoryVectorStore()
    store.add(DOCUMENTS)

    demo_basic_search(store)
    demo_batch_search(store)
    demo_keyword_vs_semantic()
