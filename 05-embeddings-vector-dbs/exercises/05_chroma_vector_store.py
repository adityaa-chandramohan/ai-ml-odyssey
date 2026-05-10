"""
Exercise 05 — Chroma Vector Store
====================================
Roadmap step: Embeddings & Vector DBs > Vector Databases

Uses ChromaDB as a persistent vector store.
Demonstrates: add documents, query, filter by metadata, update, delete.

Setup:
    pip install chromadb openai python-dotenv

Run:
    python 05_chroma_vector_store.py
"""

import uuid
from dotenv import load_dotenv
from openai import OpenAI
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

load_dotenv()

oai = OpenAI()
chroma = chromadb.Client()

EMBED_FN = OpenAIEmbeddingFunction(
    model_name="text-embedding-3-small",
)

TECH_ARTICLES = [
    {"id": "tech-001", "text": "Python 3.12 introduced a faster CPython interpreter with optimised specialised bytecode.", "category": "python", "year": 2023},
    {"id": "tech-002", "text": "Rust's ownership model guarantees memory safety without a garbage collector.", "category": "systems", "year": 2021},
    {"id": "tech-003", "text": "Docker Compose simplifies multi-container application orchestration with a YAML file.", "category": "devops", "year": 2020},
    {"id": "tech-004", "text": "React 18 introduced concurrent rendering and the useTransition hook for smoother UI updates.", "category": "frontend", "year": 2022},
    {"id": "tech-005", "text": "PostgreSQL 16 improved parallel query execution and logical replication performance.", "category": "database", "year": 2023},
    {"id": "tech-006", "text": "Kubernetes 1.27 deprecated the in-tree cloud provider code in favour of external CCMs.", "category": "devops", "year": 2023},
    {"id": "tech-007", "text": "PyTorch 2.0 added torch.compile() which uses TorchDynamo to JIT-compile model graphs.", "category": "ml", "year": 2023},
    {"id": "tech-008", "text": "TypeScript 5.0 introduced decorators that align with the TC39 proposal.", "category": "frontend", "year": 2023},
    {"id": "tech-009", "text": "Pandas 2.0 moved to PyArrow-backed dtypes for better memory efficiency.", "category": "python", "year": 2023},
    {"id": "tech-010", "text": "Redis 7.2 added native JSON support and improved cluster scaling.", "category": "database", "year": 2023},
]


def build_collection(name: str = "tech_articles") -> chromadb.Collection:
    collection = chroma.get_or_create_collection(
        name=name,
        embedding_function=EMBED_FN,
        metadata={"hnsw:space": "cosine"},
    )

    if collection.count() == 0:
        collection.add(
            ids=[a["id"] for a in TECH_ARTICLES],
            documents=[a["text"] for a in TECH_ARTICLES],
            metadatas=[{"category": a["category"], "year": a["year"]} for a in TECH_ARTICLES],
        )
        print(f"  Added {len(TECH_ARTICLES)} documents to collection '{name}'")
    else:
        print(f"  Collection '{name}' already has {collection.count()} documents")

    return collection


def demo_basic_query(collection: chromadb.Collection):
    print("\n=== Basic Semantic Query ===\n")
    queries = [
        "memory management in programming languages",
        "container orchestration tools",
        "machine learning framework improvements",
    ]

    for query in queries:
        results = collection.query(query_texts=[query], n_results=2)
        print(f"  Query: {query!r}")
        for doc, dist, meta in zip(
            results["documents"][0],
            results["distances"][0],
            results["metadatas"][0],
        ):
            similarity = 1 - dist
            print(f"    [{similarity:.4f}] [{meta['category']}]  {doc[:70]}")
        print()


def demo_filtered_query(collection: chromadb.Collection):
    print("=== Filtered Query (metadata where clause) ===\n")

    result = collection.query(
        query_texts=["database performance improvements"],
        n_results=5,
        where={"category": {"$in": ["database", "devops"]}},
    )

    print("  Query: 'database performance improvements'")
    print("  Filter: category in [database, devops]\n")
    for doc, meta in zip(result["documents"][0], result["metadatas"][0]):
        print(f"  [{meta['category']:<10} {meta['year']}]  {doc[:70]}")


def demo_upsert_and_delete(collection: chromadb.Collection):
    print("\n\n=== Upsert & Delete ===\n")

    new_id = "tech-011"
    new_doc = "Go 1.22 improved loop variable scoping, fixing a common source of bugs with goroutines."
    collection.upsert(
        ids=[new_id],
        documents=[new_doc],
        metadatas=[{"category": "systems", "year": 2024}],
    )
    print(f"  Upserted: {new_id}")
    print(f"  Collection size: {collection.count()}")

    results = collection.query(query_texts=["Go language improvements"], n_results=1)
    print(f"  Query for new doc: {results['documents'][0][0][:70]}")

    collection.delete(ids=[new_id])
    print(f"  Deleted: {new_id}")
    print(f"  Collection size: {collection.count()}")


def demo_get_by_id(collection: chromadb.Collection):
    print("\n\n=== Get Documents by ID ===\n")
    ids = ["tech-001", "tech-007", "tech-009"]
    result = collection.get(ids=ids)
    for doc_id, doc, meta in zip(result["ids"], result["documents"], result["metadatas"]):
        print(f"  {doc_id}  [{meta['category']}]  {doc[:65]}")


if __name__ == "__main__":
    print("Setting up Chroma collection...")
    collection = build_collection()
    demo_basic_query(collection)
    demo_filtered_query(collection)
    demo_upsert_and_delete(collection)
    demo_get_by_id(collection)
