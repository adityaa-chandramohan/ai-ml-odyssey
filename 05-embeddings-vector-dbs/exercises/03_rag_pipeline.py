"""
Exercise 03 — RAG Pipeline (Retrieval-Augmented Generation)
=============================================================
Roadmap step: Embeddings & Vector DBs > RAG

Builds a complete RAG pipeline:
  1. Chunk and embed a document corpus
  2. Retrieve relevant chunks for a query
  3. Inject retrieved chunks into an LLM prompt
  4. Generate a grounded answer

Run:
    python 03_rag_pipeline.py
"""

import textwrap
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL  = "gpt-4o-mini"

CORPUS = [
    {
        "title": "Python History",
        "content": """Python was created by Guido van Rossum and first released in 1991.
It was designed with an emphasis on code readability. Van Rossum named it after Monty Python's
Flying Circus. Python 2.0 was released in 2000, introducing list comprehensions and garbage collection.
Python 3.0, released in 2008, broke backwards compatibility to fix fundamental design flaws.
Python 3 adoption became mainstream around 2015. In 2018, van Rossum stepped down as
Benevolent Dictator For Life (BDFL). The Python Software Foundation now governs the language.""",
    },
    {
        "title": "Python Performance",
        "content": """Python is an interpreted language and is generally slower than compiled languages
like C or Rust. However, performance-critical code can be accelerated using Cython, Numba, or
by calling C extensions. NumPy operations run at near-C speed because they delegate to optimised
BLAS/LAPACK routines. For CPU-bound tasks, multiprocessing bypasses the Global Interpreter Lock (GIL).
For I/O-bound tasks, asyncio provides high concurrency without threads. PyPy is an alternative
Python runtime with a JIT compiler that can be 10-100x faster than CPython for long-running loops.""",
    },
    {
        "title": "Python Ecosystem",
        "content": """The Python Package Index (PyPI) hosts over 400,000 packages. pip is the standard
package installer. Virtual environments (venv, conda) isolate project dependencies. Key libraries include:
NumPy and Pandas for data manipulation, Matplotlib and Seaborn for visualisation, Scikit-learn for
classical machine learning, PyTorch and TensorFlow for deep learning, FastAPI and Django for web
development, and Pytest for testing. The language is used extensively in data science, machine learning,
scripting, automation, and backend web development.""",
    },
    {
        "title": "Python Typing",
        "content": """Python is dynamically typed, but optional static type hints were introduced in
Python 3.5 (PEP 484). Type hints are not enforced at runtime — they are checked by tools like mypy,
pyright, and pytype. Common types include int, str, float, bool, list, dict, tuple, set, Optional,
Union, and Any. The typing module provides generics and protocol support. Dataclasses and Pydantic
use type hints to generate boilerplate and validate data at runtime. Type hints improve IDE support,
catch bugs early, and serve as inline documentation.""",
    },
    {
        "title": "Python Concurrency",
        "content": """Python has three concurrency models. Threading uses OS threads but is limited by
the Global Interpreter Lock (GIL), which prevents true parallel execution of Python bytecode. It works
well for I/O-bound tasks. Multiprocessing spawns separate processes with separate GILs — true parallelism
for CPU-bound tasks. Asyncio uses a cooperative event loop for high-concurrency I/O (thousands of
simultaneous connections). Python 3.13 is introducing a free-threaded mode that removes the GIL,
enabling true multi-core parallelism. The right choice depends on whether the bottleneck is CPU or I/O.""",
    },
]


def embed(texts: list[str]) -> np.ndarray:
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return np.array([d.embedding for d in resp.data])


def cosine_scores(query_vec: np.ndarray, doc_vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(doc_vecs, axis=1) * np.linalg.norm(query_vec)
    return doc_vecs @ query_vec / norms


class SimpleRAG:
    def __init__(self, docs: list[dict]):
        self.docs = docs
        texts = [d["content"] for d in docs]
        print(f"  Embedding {len(texts)} documents...")
        self.doc_vecs = embed(texts)
        print(f"  Index ready. ({sum(len(d['content']) for d in docs)} chars total)\n")

    def retrieve(self, query: str, top_k: int = 2) -> list[dict]:
        q_vec = embed([query])[0]
        scores = cosine_scores(q_vec, self.doc_vecs)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [
            {"title": self.docs[i]["title"], "content": self.docs[i]["content"], "score": float(scores[i])}
            for i in top_indices
        ]

    def generate(self, query: str, top_k: int = 2, show_retrieval: bool = True) -> str:
        chunks = self.retrieve(query, top_k)

        if show_retrieval:
            print(f"  Retrieved chunks for: {query!r}")
            for c in chunks:
                print(f"    [{c['score']:.4f}]  {c['title']}")
            print()

        context = "\n\n".join(
            f"[Source: {c['title']}]\n{c['content']}" for c in chunks
        )

        system = """You are a helpful assistant. Answer the question using ONLY the provided context.
If the context does not contain the answer, say "I don't have that information."
Do not use knowledge outside the provided context."""

        user = f"""Context:
{context}

Question: {query}"""

        resp = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            temperature=0,
            max_tokens=300,
        )
        return resp.choices[0].message.content.strip()


def demo_rag(rag: SimpleRAG):
    queries = [
        "Who created Python and when?",
        "How can I make Python faster for CPU-bound tasks?",
        "What is the GIL and how does asyncio help?",
        "What is the capital of France?",
    ]

    print("=== RAG Q&A ===\n")
    for query in queries:
        answer = rag.generate(query)
        print(f"  Q: {query}")
        print(f"  A: {textwrap.fill(answer, width=80, initial_indent='     ', subsequent_indent='     ')}")
        print()


def compare_rag_vs_direct(rag: SimpleRAG):
    query = "What Python version removed backwards compatibility and why?"

    direct_resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": query}],
        temperature=0,
        max_tokens=200,
    )
    direct_answer = direct_resp.choices[0].message.content.strip()

    rag_answer = rag.generate(query, show_retrieval=False)

    print("=== RAG vs Direct Generation ===\n")
    print(f"  Question: {query}\n")
    print(f"  Direct (model memory only):\n  {textwrap.fill(direct_answer, 76, subsequent_indent='  ')}\n")
    print(f"  RAG (grounded in corpus):\n  {textwrap.fill(rag_answer, 76, subsequent_indent='  ')}")


if __name__ == "__main__":
    print("Building RAG index...")
    rag = SimpleRAG(CORPUS)
    demo_rag(rag)
    compare_rag_vs_direct(rag)
